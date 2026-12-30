"""Shared residual actor and centralized value function for one physical alliance.

Caller provides measured features, drive priors and binary logits from frozen
controllers. Only teammate positions enter another robot's actor. The critic
can see the entire team's observations during training. No absolute slot IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal
from torch.nn import functional as F


HEADS = ("drive", "ferry", "leave", "receive")


@dataclass(frozen=True)
class Sample:
    drive: np.ndarray
    ferry: np.ndarray
    leave: np.ndarray
    receive: np.ndarray
    state: torch.Tensor
    prior: torch.Tensor
    prior_logits: torch.Tensor
    mask: torch.Tensor
    raw: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor
    explore: bool
    option_logits: torch.Tensor | None = None
    leave_scale: float = 1.


def _matrix(x, shape, name):
    t = torch.tensor(np.asarray(x), dtype=torch.float32, device="cpu")
    if t.shape != shape or not torch.isfinite(t).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return t


def _likelihood(drive, options, raw):
    # Store the latent Gaussian sample, including when an actuator saturates.
    # Each decision has its own validity mask and PPO ratio.
    return torch.cat((drive.log_prob(raw[..., :3]).sum(-1, keepdim=True),
                      options.log_prob(raw[..., 3:])), dim=-1)


class TeamPolicy(nn.Module):
    def __init__(self, obs_dim: int):
        super().__init__()
        if not isinstance(obs_dim, Integral) or obs_dim < 2:
            raise ValueError("Expected at least the two field position features")
        self.obs_dim = obs_dim
        # Schedule per rollout. Never inherit exploration settings in weights.
        self.leave_scale = 1.
        # Input order is always own sensors, prior motion, prior logits and
        # the four availability bits. Sum peers to preserve team size.
        own = obs_dim + 10
        self.peer = nn.Sequential(nn.Linear(3, 16), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(own + 16, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh())
        self.steer = nn.Linear(64, 3)
        self.options = nn.Linear(64, 3)
        self.log_std = nn.Parameter(torch.full((3,), -1.55))
        self.context = nn.Sequential(nn.Linear(own, 64), nn.Tanh())
        self.critic = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        for head in (self.steer, self.options):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    def own_input(state, prior, prior_logits, mask):
        return torch.cat((state, prior, prior_logits.clamp(-8, 8)/4, mask.float()), dim=-1)

    def value_from_own(self, own):
        encoded = self.context(own)
        others = encoded.sum(-2, keepdim=True) - encoded
        return self.critic(torch.cat((encoded, others), dim=-1)).squeeze(-1)

    def forward(self, state, prior, prior_logits, mask):
        """Accept [robots,D] or [ticks,robots,D]. Rows stay in caller order."""
        own = self.own_input(state, prior, prior_logits, mask)
        xy = state[..., :2]
        delta = xy.unsqueeze(-3) - xy.unsqueeze(-2)
        peer = self.peer(torch.cat((delta, delta.square().sum(-1, keepdim=True)), dim=-1))
        diagonal = torch.eye(xy.size(-2), dtype=torch.bool, device=state.device)
        nearby = peer.masked_fill(diagonal.unsqueeze(-1), 0.).sum(-2)
        features = self.actor(torch.cat((own, nearby), dim=-1))
        drive = Normal(self.steer(features), self.log_std.clamp(-3., -.3).exp())
        logits = prior_logits + self.options(features)
        if self.leave_scale != 1.:
            # Sharpen both choices symmetrically on the repeated leave offer.
            # Use the same distribution for sampling and likelihood recomputation.
            logits = logits * logits.new_tensor([1., self.leave_scale, 1.])
        options = Bernoulli(logits=logits)
        return drive, options, self.value_from_own(own)

    @torch.no_grad()
    def act(self, state, prior=None, *, explore=True, mask=None, prior_logits=None):
        """One simultaneous decision for two or three robots.

        state starts with field x/8, y/8. prior is [N,3] normalized motion,
        prior_logits is [N,3] for ferry, leave and receive. mask [N,4] must
        reflect actual control authority over drive, ferry, leave and receive.
        Disabled decisions pass through the drive prior or return False.
        """
        shape = np.shape(state)
        if len(shape) != 2 or shape[0] not in (2, 3):
            raise ValueError("Expected two or three robot rows")
        n = shape[0]
        state = _matrix(state, (n, self.obs_dim), "state")
        prior = (state.new_zeros(n, 3) if prior is None else _matrix(prior, (n, 3), "prior"))
        logits = (state.new_zeros(n, 3) if prior_logits is None else
                  _matrix(prior_logits, (n, 3), "prior logits"))
        mask = state.new_ones(n, 4) if mask is None else _matrix(mask, (n, 4), "mask")
        if (prior.abs() > 1.).any() or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected normalized drive and binary masks")
        mask = mask.bool()
        drive, options, value = self(state, prior, logits, mask)
        steer = drive.sample() if explore else drive.mean
        flags = options.sample() if explore else (options.logits > 0).float()
        raw = torch.cat((steer, flags), dim=-1)
        logp = _likelihood(drive, options, raw).masked_fill(~mask, 0.)
        if not all(torch.isfinite(t).all() for t in (raw, logp, value)):
            raise FloatingPointError("Nonfinite team action or critic")
        command = (prior + .45 * steer.tanh() * mask[:, :1]).clamp(-1, 1)
        ferry, leave, receive = (flags.bool() & mask[:, 1:]).unbind(-1)
        return Sample(command.numpy(), ferry.numpy(), leave.numpy(), receive.numpy(),
                      state, prior, logits, mask, raw, logp, value, explore, options.logits,
                      self.leave_scale)


def _targets(rewards, values, elapsed, gamma, lam):
    """Tick-discounted GAE for driving and full returns for delayed options."""
    future = tail = after = torch.zeros_like(values[0])
    gae, returns = torch.empty_like(values), torch.empty_like(values)
    for t in reversed(range(len(elapsed))):
        ticks = int(elapsed[t])
        discount = gamma ** ticks
        future = rewards[t] + discount * future
        delta = rewards[t] + discount * after - values[t]
        tail = delta + discount * lam ** ticks * tail
        gae[t], returns[t], after = tail, future, values[t]
    return gae, returns


VALUE_SCALE = 32.
VALUE_PASSES = 24


def _value_parameters(model):
    return [*model.context.parameters(), *model.critic.parameters()]


def enable_value_fit(model, opt):
    """Keep raw model outputs and actor history. Tag Adam's new moment units."""
    group, = opt.param_groups
    if "team_value_scale" in group:
        if group["team_value_scale"] != VALUE_SCALE:
            raise ValueError("Incompatible team critic scale")
        return
    for param in _value_parameters(model):
        opt.state.pop(param, None)
    group["team_value_scale"] = VALUE_SCALE


def _explained(returns, estimate):
    var = returns.var(unbiased=False)
    if var <= 1e-8:
        return None
    return float(1 - (returns-estimate).var(unbiased=False)/var)


@torch.no_grad()
def _critic_bounds(model):
    """Outer bounds in raw return units since the final hidden layer uses tanh."""
    head = model.critic[-1]
    radius = head.weight.abs().sum().item()
    bias = head.bias.item()
    return bias - radius, bias + radius


def _fit_value(model, opt, own, returns, before):
    """Fit only the critic to this episode. Restore raw units before inference.

    The output layer and targets use the same power-of-two divisor during
    these passes. Its Adam moments stay in those units between updates.
    No actor passes, network RNG or bootstrap targets are replayed here.
    """
    group, = opt.param_groups
    scale, lr = group["team_value_scale"], group["lr"]
    if scale != VALUE_SCALE:
        raise ValueError("Incompatible team critic scale")
    params = _value_parameters(model)
    layer = model.critic[-1]
    target = returns / scale
    with torch.no_grad():
        for p in layer.parameters():
            p.div_(scale)
    try:
        group["lr"] = .001
        for _ in range(VALUE_PASSES):
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model.value_from_own(own), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite team critic loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(params, .8, error_if_nonfinite=True)
            opt.step()
    finally:
        group["lr"] = lr
        with torch.no_grad():
            for p in layer.parameters():
                p.mul_(scale)
    with torch.no_grad():
        after = model.value_from_own(own)
        if not torch.isfinite(after).all() or not all(torch.isfinite(p).all() for p in params):
            raise FloatingPointError("Nonfinite fitted team critic")
        return dict(passes=VALUE_PASSES, scale=scale, grad_norm=float(norm),
                    target_mean=float(returns.mean()), value_before=float(before.mean()),
                    value_after=float(after.mean()), mae_before=float((returns-before).abs().mean()),
                    mae_after=float((returns-after).abs().mean()),
                    explained_before=_explained(returns,before), explained_after=_explained(returns,after))


def _check_schedule(epochs, gamma, lam):
    if (not isinstance(epochs, Integral) or epochs < 1 or not 0 <= gamma <= 1
            or not 0 <= lam <= 1):
        raise ValueError("Invalid PPO schedule")


def _episode(model, rows, gamma, lam, *, joint=False):
    samples, rewards, ticks = zip(*rows, strict=True)
    n = samples[0].state.size(0)
    if any(not s.explore or s.state.shape != (n, model.obs_dim) for s in samples):
        raise ValueError("Use one exploratory episode with a fixed alliance")
    if any(s.leave_scale != model.leave_scale for s in samples):
        raise ValueError("Mismatched leave exploration during PPO update")
    if any(not isinstance(t, Integral) or t < 0 for t in ticks):
        raise ValueError("Expected nonnegative integer tick counts")
    if joint:
        if not any(ticks) or any(isinstance(t, bool) for t in ticks):
            raise ValueError("Each field needs positive elapsed time")
        if n not in (2, 3):
            raise ValueError("Invalid alliance size")
        for s in samples:
            if (s.prior.shape != (n, 3) or s.prior_logits.shape != (n, 3)
                    or s.mask.shape != (n, 4) or s.mask.dtype != torch.bool
                    or s.raw.shape != (n, 6) or s.logp.shape != (n, 4)
                    or s.value.shape != (n,)):
                raise ValueError("Inconsistent team sample dimensions or mask")
    rewards = _matrix(rewards, (len(rows), n), "rewards")
    state, prior, logits, mask, raw, old, value = (
        torch.stack([getattr(s, k) for s in samples])
        for k in ("state", "prior", "prior_logits", "mask", "raw", "logp", "value"))
    if not all(torch.isfinite(x).all() for x in (state, prior, logits, raw, old, value)):
        raise FloatingPointError("Nonfinite team data")

    gae, returns = _targets(rewards, value, ticks, gamma, lam)
    if joint and not (torch.isfinite(gae).all() and torch.isfinite(returns).all()):
        raise FloatingPointError("Nonfinite field targets")
    return state, prior, logits, mask, raw, old, value, gae, returns


def update(model, opt, rows, epochs=4, gamma=.995, lam=.97):
    """One full shared-field episode of (Sample, reward[N], elapsed_ticks).

    Include inactive ticks. Each reward contains that robot's local reward
    and its assigned team credit. If holding an action, discount intermediate
    rewards to the start of the interval. Never concatenate unrelated fields.
    """
    _check_schedule(epochs, gamma, lam)
    rows = list(rows)
    if not rows:
        return {"samples": 0}
    return _optimize(model, opt, epochs, *_episode(model, rows, gamma, lam))


def update_fields(model, opt, episodes, epochs=4, gamma=.995, lam=.97):
    """Pool complete matches sampled from one policy for a single PPO update.

    Each field has its own terminal value and discount clock. Field lengths
    count rows, including simultaneous options with zero elapsed ticks.
    """
    _check_schedule(epochs, gamma, lam)
    fields = [list(rows) for rows in episodes]
    if len(fields) < 2 or not all(fields):
        raise ValueError("Expected at least two nonempty field episodes")
    if not np.isfinite(model.leave_scale) or model.leave_scale <= 0:
        raise ValueError("Invalid leave exploration scale")
    # Finish both backwards recurrences before joining the time axes. Do not
    # standardize here: sparse heads need examples from across all fields.
    batches = [_episode(model, rows, gamma, lam, joint=True) for rows in fields]
    if any(batch[0].shape[1] != batches[0][0].shape[1] for batch in batches):
        raise ValueError("Use the same alliance size for all fields")
    merged = (torch.cat(parts, dim=0) for parts in zip(*batches, strict=True))
    stats = _optimize(model, opt, epochs, *merged)
    return dict(stats, fields=len(fields), field_lengths=[len(rows) for rows in fields])


def _optimize(model, opt, epochs, state, prior, logits, mask, raw, old, value, gae, returns):
    # Only rollout predictions measure how the critic did on unseen returns.
    # Once optimized, the same episode is an in-sample fit.
    lower, upper = _critic_bounds(model)
    outside = (returns < lower) | (returns > upper)
    capacity = dict(lower_before=lower, upper_before=upper,
                    outside_fraction_before=outside.float().mean().item(),
                    mae_before=(returns-value).abs().mean().item(),
                    explained_before=_explained(returns, value))
    # A pass may pay off hundreds of ticks later. Short GAE traces through
    # steering would erase the evidence for that single strategic decision.
    options = returns - value
    adv = torch.stack((gae, options, options, options), dim=-1)
    counts = mask.sum((0, 1))
    for i in range(len(HEADS)):
        active = mask[..., i]
        if active.any():
            a = adv[..., i][active]
            scale = a.std(unbiased=False)
            if scale > 1e-6:
                adv[..., i][active] = (a - a.mean()) / scale
            else:
                adv[..., i][active] = a / a.abs().mean().clamp_min(1.)
    # Average separately so a single pass isn't buried by 1,600 drive rows.
    weights = mask.float() / counts.clamp_min(1) / (counts > 0).sum().clamp_min(1)
    independent = "team_value_scale" in opt.param_groups[0]
    if independent:
        enable_value_fit(model, opt)  # Validate inherited units before stepping Adam.
    for _ in range(epochs):
        drive, flags, estimate = model(state, prior, logits, mask)
        logp = _likelihood(drive, flags, raw)
        ratio = (logp - old).masked_fill(~mask, 0.).exp()
        policy = -(weights * torch.minimum(adv * ratio, adv * ratio.clamp(.8, 1.2))).sum()
        ent = torch.cat((drive.entropy().sum(-1, keepdim=True), flags.entropy()), dim=-1)
        entropy = (ent * weights).sum()
        critic = F.smooth_l1_loss(estimate, returns)
        loss = policy - .003 * entropy if independent else policy + .5 * critic - .003 * entropy
        if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
            raise FloatingPointError("Nonfinite team PPO loss")
        opt.zero_grad(set_to_none=True)
        if independent and not mask.any():
            # Do not apply Adam momentum to an episode with no actor decisions.
            norm = loss.new_zeros(())
            break
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite team PPO parameters")
    stats = dict(samples=int(counts.sum()), counts=dict(zip(HEADS, counts.tolist())),
                loss=loss.item(), policy=policy.item(), value=critic.item(),
                entropy=entropy.item(), grad_norm=norm.item(), mean_return=returns.mean().item(),
                ratio=(weights*ratio).sum().item(),
                clipped=(weights*((ratio-1.).abs() > .2)).sum().item())
    if independent:
        own = model.own_input(state, prior, logits, mask)
        stats["value_fit"] = _fit_value(model, opt, own, returns, value)
    capacity["lower_after"], capacity["upper_after"] = _critic_bounds(model)
    stats["critic_capacity"] = capacity
    return stats
