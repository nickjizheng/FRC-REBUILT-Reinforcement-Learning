"""One recurrent input stream and one PPO objective for an entire match.

Observation storage is per tick, not per action. A 10 Hz camera frame can have
several decisions (such as leave and return), or no decisions while shooting.
Replay every intervening observation, aligning memory by the recorded poses.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Bernoulli, Independent, Normal, Categorical

from .policy_v2 import apply_executed_action_policy
from .spatial_model import align_memory
from .score_ppo import _collection_targets, _departure_stats, _credit_stats, _motion_credit


@contextmanager
def _precision(device):
    """Match single-tick and block replay precision without changing control runs."""
    if device.type != "cuda":
        yield
        return
    old_conv = torch.backends.cudnn.allow_tf32
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = old_conv
        torch.backends.cuda.matmul.allow_tf32 = old_matmul


@dataclass(frozen=True)
class Decision:
    state: torch.Tensor
    kind: str
    raw: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    tick: int
    slot: int


class MatchActor:
    """A fresh instance owns one rollout. All fields share weights, never memory."""
    unified = True
    pile = None
    navigation = False
    piles = False

    def __init__(self, model, explore, *, unroll=8):
        if unroll < 1:
            raise ValueError("Invalid sequence length")
        self.model = model
        self.explore = explore
        self.unroll = unroll
        self.frames, self.poses, self.starts = [], [], []
        self.tick = -1
        self.memory = None
        self.used = False
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def observe(self, frames, pose, tick):
        if tick != self.tick + 1 or self.used:
            raise ValueError("One observation required per consecutive policy tick")
        if self.memory is None:
            self.slots = len(pose)
            self.reset = torch.zeros(self.slots, dtype=torch.bool, device=self.device)
            aligned = self.model.spatial.initial_memory(self.slots, self.device)
        else:
            aligned = align_memory(self.memory, self.pose, pose, self.reset)
        if self.explore:
            self.frames.append(frames.to("cpu", copy=True))
            self.poses.append(pose.to("cpu", copy=True))
            if tick % self.unroll == 0:
                self.starts.append(aligned.to("cpu", copy=True))
        with _precision(self.device):
            self.shared, self.memory, self.drive = self.model.features(frames, pose, aligned)
            logits = self.model.collector_logits(self.shared, self.drive)
        self.pose = pose.detach().clone()
        self.tick = tick
        if not torch.isfinite(logits).all() or not torch.isfinite(self.memory).all():
            raise FloatingPointError("Invalid recurrent rollout")
        return apply_executed_action_policy(logits.tanh().cpu().numpy(), pose.cpu().numpy())

    @torch.no_grad()
    def decide(self, vector, kind, slot, tick):
        if self.used or self.tick < 0 or tick != self.tick or not 0 <= slot < self.slots:
            raise ValueError("No current camera frame for decision")
        state = torch.tensor(vector, dtype=torch.float32, device="cpu")
        if state.shape != (32,) or not torch.isfinite(state).all():
            raise ValueError("Expected 32 finite match features")
        sel = slice(slot, slot+1)
        with _precision(self.device):
            dist, value = self.model.distribution(state[None].to(self.device), kind,
                                                  self.shared[sel], self.drive[sel])
        # All random draws come from the same checkpointed CPU RNG as V5.
        if isinstance(dist, Bernoulli):
            prob = dist.probs.cpu()
            raw = torch.bernoulli(prob) if self.explore else (prob >= .5).float()
        elif isinstance(dist, Categorical):
            prob = dist.probs.cpu()
            raw = torch.multinomial(prob, 1).squeeze(-1) if self.explore else prob.argmax(-1)
        elif isinstance(dist, (Normal, Independent)):
            raw = dist.mean.cpu()
            if self.explore:
                scale = dist.base_dist.scale if isinstance(dist, Independent) else dist.scale
                raw = raw + torch.randn_like(raw) * scale.cpu()
        else:
            raise TypeError("Unsupported match decision")
        logp = dist.log_prob(raw.to(self.device)).cpu()
        value = value.cpu()
        if not torch.isfinite(logp).all() or not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite unified sample")
        if isinstance(dist, (Categorical, Bernoulli)):
            command = int(raw.item())
        elif kind == "intent":
            command = float(raw.tanh().item())
        else:
            command = raw[0].tanh().numpy()
        return command, Decision(state,kind,raw[0],logp[0],value[0],tick,slot)


def _windows(actor, samples, batch_chunks):
    """Group contiguous unrolls. Keep trailing shorter sequences at true length."""
    blocks = defaultdict(list)
    stride = actor.unroll
    for index, sample in enumerate(samples):
        blocks[sample.tick // stride].append(index)
    lengths = defaultdict(list)
    for start in sorted(blocks):
        lengths[min(stride,len(actor.frames)-start*stride)].append(start)
    for length, starts in lengths.items():
        for i in range(0, len(starts), batch_chunks):
            keys = starts[i:i+batch_chunks]
            groups = defaultdict(list)
            for b,k in enumerate(keys):
                for idx in blocks[k]:
                    s = samples[idx]
                    location = ((s.tick % stride)*len(keys)+b)*actor.slots + s.slot
                    groups[s.kind].append((idx,location))
            yield length, keys, groups


def _replay(actor, length, keys):
    # Memory is detached at the boundary only. Compute gradients through the
    # camera, alignment and recurrent write at *every* step inside the chunk.
    model = actor.model
    def get(rows):
        stacked = torch.stack([rows[k*actor.unroll+t] for t in range(length) for k in keys])
        return stacked.flatten(0,1).unflatten(0,(length,-1)).to(actor.device)
    frames, poses = get(actor.frames), get(actor.poses)
    mem = torch.cat([actor.starts[k] for k in keys]).to(actor.device)
    reset = torch.zeros(len(mem),device=actor.device,dtype=torch.bool)
    shared, drive = [], []
    for t in range(length):
        if t:
            mem = align_memory(mem, poses[t-1], poses[t], reset)
        h, mem, base = model.features(frames[t], poses[t], mem)
        shared.append(h)
        drive.append(base)
    return torch.cat(shared),torch.cat(drive)


def _groups(model):
    spatial = model.spatial
    return dict(encoder=[spatial.encoder,spatial.to_map], recurrent=[spatial.recurrent],
                scene=[spatial.scene],density=[spatial.context,spatial.density],
                fusion=[spatial.fusion], drive=[spatial.actor],value=[spatial.value],
                legacy=[model.legacy],shared=[model.fusion,model.heads])


def _parameters(modules):
    return [p for module in modules for p in module.parameters()]


def update(actor, opt, trajectories, *, epochs=4, batch_chunks=6, progress=None):
    """Recurrent PPO with global sample weighting and a single Adam step per epoch."""
    with _precision(actor.device):
        return _update(actor,opt,trajectories,epochs,batch_chunks,progress)


def _update(actor, opt, trajectories, epochs, batch_chunks, progress):
    start = perf_counter()
    if (not actor.explore or actor.used or epochs < 1 or batch_chunks < 1 or
            not actor.frames or len(trajectories)!=actor.slots):
        raise ValueError("Expected a fresh on-policy recurrent rollout")
    rows=[]
    for slot, field in enumerate(trajectories):
        previous=-1
        for i,(s,r,dt) in enumerate(field):
            if (s.slot!=slot or not previous<=s.tick<len(actor.frames) or s.tick<0
                    or not isinstance(dt,(int,np.integer)) or dt<0):
                raise ValueError("Wrong slot, order or elapsed ticks in recurrent replay")
            rows.append((s,r,dt,i==len(field)-1))
            previous=s.tick
    if not rows:
        raise ValueError("No trained decisions")
    samples, rewards, ticks, terminal = zip(*rows)
    device,model = actor.device, actor.model
    kinds = [s.kind for s in samples]
    old = torch.stack([s.logp for s in samples])
    values = torch.stack([s.value for s in samples])
    rewards = torch.tensor(rewards,dtype=torch.float32)/100.
    if not all(torch.isfinite(x).all() for x in (old,values,rewards)):
        raise ValueError("Invalid match trajectory")
    raw,targets = _collection_targets(rewards,values,ticks,terminal,kinds)
    std=raw.std(unbiased=False)
    adv=(raw-raw.mean())/std if std>1.e-6 else raw/raw.abs().mean().clamp_min(1.)
    stats=dict(samples=len(rows),counts={k:kinds.count(k) for k in model.kinds},
               mean_return=targets.mean().item(),trace_unit="tick",
               motion_credit=_motion_credit(trajectories,raw,adv),
               departures=_departure_stats(samples,rewards,ticks,terminal,raw,adv),
               credit=_credit_stats(kinds,raw,adv))
    old,adv,targets=(x.to(device) for x in (old,adv,targets))
    states=torch.stack([s.state for s in samples]).to(device)
    groups=_groups(model)
    initial={p:p.detach().clone() for p in model.parameters()}
    windows=list(_windows(actor,samples,batch_chunks))
    first_error=None
    actor.used=True
    for epoch in range(epochs):
        opt.zero_grad(set_to_none=True)
        metrics=torch.zeros(4,device=device)
        ratios=[]
        for j,(length,keys,group) in enumerate(windows):
            shared,drive=_replay(actor,length,keys)
            estimates, logps, entropies, indices = [],[],[],[]
            for kind,pairs in group.items():
                batch,loc=zip(*pairs)
                idx=torch.tensor(batch,device=device)
                local=torch.tensor(loc,device=device)
                dist,estimate=model.distribution(states[idx],kind,shared[local],drive[local])
                action=torch.stack([samples[i].raw for i in batch]).to(device)
                estimates.append(estimate)
                logps.append(dist.log_prob(action))
                entropies.append(dist.entropy())
                indices.append(idx)
            ix=torch.cat(indices)
            ratio=(torch.cat(logps)-old[ix]).exp()
            a=adv[ix]
            pol=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).sum()/len(rows)
            val=F.smooth_l1_loss(torch.cat(estimates),targets[ix],reduction="sum")/len(rows)
            ent=torch.cat(entropies).sum()/len(rows)
            loss=pol+.5*val-.005*ent
            if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
                raise FloatingPointError("Nonfinite unified PPO objective")
            loss.backward()
            metrics+=torch.stack((pol,val,ent,loss)).detach()
            ratios.append(ratio.detach())
            if progress is not None and (j%8==7 or j==len(windows)-1):
                progress(epoch+1,j+1,len(windows))
        ratio=torch.cat(ratios)
        if len(ratio)!=len(rows):
            raise RuntimeError("Partial recurrent PPO replay")
        if not epoch:
            first_error=(ratio-1).abs().max().item()
            if first_error>.02:
                raise RuntimeError(f"Stale unified rollout, first PPO ratio error {first_error:g}")
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
            raise FloatingPointError("Invalid unified policy parameters")
    def delta(modules):
        return torch.stack([(p.detach()-initial[p]).square().sum()
                            for p in _parameters(modules)]).sum().sqrt().item()
    policy,value,entropy,loss=metrics.tolist()
    stats.update(policy=policy,value=value,entropy=entropy,loss=loss,
                 ratio=ratio.mean().item(),clipped=((ratio-1.).abs()>.2).float().mean().item(),
                 grad_norm=norm.item(),
                 actor_delta={k:delta([model.heads[k]]) for k in model.kinds},
                 unified=dict(frames=len(actor.frames)*actor.slots,unroll=actor.unroll,
                              first_ratio_max_error=first_error,epochs=epochs,
                              parameter_delta={k:delta(v) for k,v in groups.items()},
                              seconds=perf_counter()-start))
    actor.frames.clear()
    actor.poses.clear()
    actor.starts.clear()
    return stats
