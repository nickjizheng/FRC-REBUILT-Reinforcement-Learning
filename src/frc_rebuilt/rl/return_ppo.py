"""CPU PPO residuals for loaded navigation, isolated from the frozen collector."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .spatial_ppo import gae, log_prob


class ReturnPolicy(nn.Module):
    """Start with the original driver's exact mean command, then learn corrections."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 3)
        self.critic = nn.Linear(64, 1)
        for head in (self.actor, self.critic):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.log_std = nn.Parameter(torch.full((3,), -1.5))

    def forward(self, state):
        features = self.encoder(state)
        return self.actor(features), self.critic(features).squeeze(-1)


@dataclass(frozen=True)
class Sample:
    state: torch.Tensor
    raw: torch.Tensor
    logp: torch.Tensor
    value: torch.Tensor


def _logp(raw, mean, log_std):
    # The random action is the latent command before tanh and driver clipping.
    # All three residual axes are free. No intake, storage or shooter commands
    # enter this likelihood, nor do forced parking or auto-aim steps.
    return log_prob(raw, mean, log_std, torch.ones_like(raw, dtype=torch.bool))


@torch.no_grad()
def decide(model, vector, explore=True):
    state = torch.tensor(np.asarray(vector), dtype=torch.float32)
    if state.shape != (16,) or not torch.isfinite(state).all():
        raise ValueError("Expected 16 finite navigation features")
    mean, value = model(state)
    raw = mean + torch.randn_like(mean) * model.log_std.clamp(-3., 0.).exp() if explore else mean
    logp = _logp(raw, mean, model.log_std)
    if not torch.isfinite(logp) or not torch.isfinite(value):
        raise FloatingPointError("Invalid return action or value")
    return (.15 * raw.tanh()).numpy(), Sample(state, raw, logp, value)


def update(model, opt, trajectories, epochs=3):
    """One complete unpadded trajectory per slot, with any later score on its last row."""
    if epochs < 1:
        raise ValueError("Expected a positive epoch count")
    rows = [(sample, reward, i == len(trip) - 1)
            for trip in trajectories for i, (sample, reward) in enumerate(trip)]
    if not rows:
        return {"samples": 0}

    samples, rewards, ends = zip(*rows)
    state = torch.stack([s.state for s in samples])
    raw = torch.stack([s.raw for s in samples])
    old = torch.stack([s.logp for s in samples])
    values = torch.stack([s.value for s in samples])
    rewards = torch.tensor(rewards, dtype=torch.float32)
    if not all(torch.isfinite(x).all() for x in (state, raw, old, values, rewards)):
        raise FloatingPointError("Nonfinite return rollout")

    # Mark the end of every trip to reset both value bootstrapping and GAE.
    adv, returns = gae(rewards, torch.tensor(ends), values, values.new_zeros(()),
                       gamma=.995, lam=.98)
    if len(rows) > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1.e-5)

    for _ in range(epochs):
        mean, value = model(state)
        ratio = (_logp(raw, mean, model.log_std) - old).exp()
        actor = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        critic = F.smooth_l1_loss(value, returns)
        loss = actor + .5 * critic - .002 * model.log_std.clamp(-3., 0.).sum()
        if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
            raise FloatingPointError("Nonfinite return PPO objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite return PPO parameters")

    return dict(samples=len(rows), loss=loss.item(), policy=actor.item(), value=critic.item(),
                grad_norm=norm.item(), mean_return=returns.mean().item(), ratio=ratio.mean().item(),
                clipped=((ratio - 1.).abs() > .2).float().mean().item())
