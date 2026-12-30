"""On-policy sequence learning from the four simultaneous RGB-D cameras.

Rollouts have shape (time, field, ...). No labels or ground-truth ball positions
are used at inference. The previous memory lives in the previous chassis frame.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F

from .policy_v2 import PolicyPhase, apply_executed_action_policy, phase_from_proprio
from .surround_policy import pack_surround


def inputs(obs, device):
    """Only onboard observations are admitted. Reject dropouts before collecting."""
    p = np.asarray(obs["proprio"], dtype=np.float32)
    phase_from_proprio(p)
    frames = pack_surround(obs["surround"])
    if p.shape != (len(frames), 30) or not np.isfinite(p).all():
        raise ValueError(f"Invalid state batch {p.shape}, nonfinite indices {np.argwhere(~np.isfinite(p))}")
    norms = np.linalg.norm(p[:, 2:4], axis=1)
    if not np.allclose(norms, 1., atol=.01):
        raise ValueError(f"Invalid yaw norm by field {norms}")
    empty = np.flatnonzero(~frames[:, 4].any(axis=(1, 2)))
    if len(empty):
        raise ValueError(f"Empty surround observation in fields {empty}")
    return torch.as_tensor(frames, device=device), torch.tensor(p, device=device)


def policy_mask(state):
    """Ignore command dimensions replaced by the phase controller."""
    phase = state[..., 22:27].argmax(-1)
    free = torch.ones((*phase.shape, 7), dtype=torch.bool, device=state.device)
    free[..., 3:] = (phase == PolicyPhase.FIRST).unsqueeze(-1)
    free[..., 5] |= phase == PolicyPhase.SCORE
    return free


def log_prob(raw, mean, log_std, free):
    # Both policies score the identical pre-tanh sample. The change-of-variables
    # terms cancel in their ratio. Never invert a forced +/-1 actuator command.
    scale = log_std.clamp(-3., 0.)
    ll = -.5 * ((raw - mean) * (-scale).exp()).square() - scale - .5*math.log(2*math.pi)
    return ll.masked_fill(~free, 0.).sum(-1)


def gae(rewards, done, values, bootstrap, gamma=.995, lam=.95):
    """Generalized advantage estimation with per-slot auto-reset boundaries."""
    adv = torch.empty_like(values)
    tail = torch.zeros_like(bootstrap)
    for i in reversed(range(len(values))):
        discount = gamma * (~done[i]).float()
        delta = rewards[i] + discount * bootstrap - values[i]
        tail = delta + discount * lam * tail
        adv[i] = tail
        bootstrap = values[i]
    return adv, adv + values


def auxiliary_loss(mean, logits, state, density, known, drive, confidence, *, trench_collect=False):
    """Supervise visible fuel and temporarily imitate a camera-only collection direction."""
    bce = F.binary_cross_entropy_with_logits(logits, density, reduction="none")
    weights = known * (1 + 5 * density)
    visual = (bce * weights).sum() / weights.sum().clamp_min(1)
    phase = state[..., 22:27].argmax(-1)
    collect = phase == PolicyPhase.COLLECT
    if trench_collect:
        from frc_rebuilt.competition_robot import BLUE_TRENCH_START_TRANSLATION

        # Training-only guidance for straight clearance. Always execute the sampled
        # action. Once clear, only a visible fuel patch can supervise steering.
        leave = phase == PolicyPhase.LEAVE
        lateral = (BLUE_TRENCH_START_TRANSLATION[0] - state[:, 0] * 8).clamp(-.25, .25)
        turn = torch.atan2(state[:, 3], state[:, 2]).clamp(-.55, .55)
        exit_drive = torch.stack((lateral, torch.full_like(lateral, .8), turn), -1)
        drive = torch.where(leave[:, None], exit_drive, drive)
        confidence = torch.where(leave, torch.ones_like(confidence), confidence)
        collect = collect | leave
    error = (mean[..., :3].tanh() - drive).square().mean(-1)
    # Every policy tick carries equal weight across recurrent chunk boundaries.
    steering = (error * confidence * collect).mean()
    return visual, steering


@dataclass
class History:
    memory: torch.Tensor
    state: torch.Tensor
    reset: torch.Tensor


@dataclass
class Decision:
    aligned: torch.Tensor
    memory: torch.Tensor
    raw: torch.Tensor
    value: torch.Tensor
    logp: torch.Tensor


@torch.no_grad()
def choose(model, frames, state, history=None, *, explore):
    from .spatial_model import align_memory

    if history is None:
        aligned = model.initial_memory(len(state), state.device)
    else:
        aligned = align_memory(history.memory, history.state, state, history.reset)
    mean, value, _, memory = model(frames, state, aligned)
    raw = mean
    if explore:
        raw = mean + torch.randn_like(mean) * model.log_std.clamp(-3., 0.).exp()
    ll = log_prob(raw, mean, model.log_std, policy_mask(state))
    if not torch.isfinite(ll).all() or not torch.isfinite(value).all():
        raise FloatingPointError("Nonfinite action distribution or value")
    action = apply_executed_action_policy(raw.tanh().cpu().numpy(), state.cpu().numpy())
    return Decision(aligned, memory, raw, value, ll), action


@dataclass
class Transition:
    frames: torch.Tensor
    state: torch.Tensor
    decision: Decision
    reward: torch.Tensor
    done: torch.Tensor


def _replay(model, chunk):
    """Truncate gradients at the chunk start. Cut each field's state at its own terminal."""
    from .spatial_model import align_memory

    memory = chunk[0].decision.aligned.detach()
    outputs = []
    for j, item in enumerate(chunk):
        if j:
            prev = chunk[j-1]
            memory = align_memory(memory, prev.state, item.state, prev.done)
        mean, value, logits, memory = model(item.frames, item.state, memory)
        outputs.append((mean, value, logits))
    return tuple(torch.cat(xs) for xs in zip(*outputs))


def update(model, optimizer, rows, bootstrap, *, seq_len, epochs, imitation, trench_collect=False,
           rehearsal=None):
    """PPO with ordered recurrent unrolls and one accumulated gradient per epoch."""
    from .spatial_targets import collection_targets

    if not rows or seq_len < 1 or epochs < 1:
        raise ValueError("Need a rollout, sequence length and epoch count")
    rewards = torch.stack([r.reward for r in rows])
    done = torch.stack([r.done for r in rows])
    values = torch.stack([r.decision.value for r in rows])
    advantages, returns = gae(rewards, done, values, bootstrap)
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1.e-5)
    state = torch.cat([r.state for r in rows])
    raw = torch.cat([r.decision.raw for r in rows])
    old = torch.cat([r.decision.logp for r in rows])
    # Compute weak labels once. Keep the cameras exactly registered to the
    # metric grid and pose, including on subsequent optimization epochs.
    labels = collection_targets(torch.cat([r.frames for r in rows]).cpu().numpy(), state.cpu().numpy())
    target = [torch.as_tensor(x, device=state.device) for x in labels]
    batch = len(bootstrap)
    stats = {}
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        stats = {}
        for start in range(0, len(rows), seq_len):
            chunk = rows[start:start+seq_len]
            ids = slice(start * batch, (start + len(chunk)) * batch)
            mean, value, logits = _replay(model, chunk)
            free = policy_mask(state[ids])
            ll = log_prob(raw[ids], mean, model.log_std, free)
            ratio = (ll - old[ids]).exp()
            adv = advantages.flatten()[ids]
            actor = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
            critic = F.smooth_l1_loss(value, returns.flatten()[ids])
            visual, guide = auxiliary_loss(mean, logits, state[ids], *(x[ids] for x in target),
                                           trench_collect=trench_collect)
            entropy = (model.log_std.clamp(-3., 0.) * free).sum(-1).mean()
            loss = actor + .5*critic + .12*visual + imitation*guide - .002*entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO objective")
            weight = len(chunk) / len(rows)
            (loss * weight).backward()
            for key, x in dict(policy=actor, value=critic, density=visual, guide=guide,
                               ratio=ratio.mean(), clipped=((ratio-1.).abs()>.2).float().mean()).items():
                stats[key] = stats.get(key, 0.) + weight * float(x.detach())
        # One supervised batch per epoch, independent of rollout chunking.
        # Offline examples never contribute to returns or PPO ratios.
        if rehearsal is not None:
            practice = rehearsal.loss(model)
            if not torch.isfinite(practice):
                raise FloatingPointError("Nonfinite steering rehearsal loss")
            practice.backward()
            stats["rehearsal"] = float(practice.detach())
        stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), .8, error_if_nonfinite=True
        ))
        optimizer.step()
    return stats
