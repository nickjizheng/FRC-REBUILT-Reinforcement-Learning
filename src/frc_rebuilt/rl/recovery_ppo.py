"""CPU PPO over discrete maneuvers chosen only when a stall is detected."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


class RecoveryPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(24, 64), nn.Tanh(),
                                     nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, 5)
        self.critic = nn.Linear(64, 1)
        for head in (self.actor, self.critic):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, state):
        encoded = self.encoder(state)
        return self.actor(encoded), self.critic(encoded).squeeze(-1)


@dataclass(frozen=True)
class Sample:
    state: torch.Tensor
    action: int
    logp: torch.Tensor
    value: torch.Tensor


@torch.no_grad()
def decide(model, vector, explore=True):
    state = torch.as_tensor(vector, dtype=torch.float32, device="cpu").detach().clone()
    if state.shape != (24,) or not torch.isfinite(state).all():
        raise ValueError("Expected 24 finite recovery features")
    logits, value = model(state)
    if not torch.isfinite(logits).all() or not torch.isfinite(value):
        raise FloatingPointError("Nonfinite recovery policy")
    dist = Categorical(logits=logits)
    choice = dist.sample() if explore else logits.argmax()
    action = int(choice.item())
    return action, Sample(state, action, dist.log_prob(choice), value)


def _targets(rewards, values, ticks, terminal):
    """Discount across decision gaps in ticks and apply lambda once per option."""
    advantages = torch.empty_like(values)
    tail = next_value = 0.
    for i in reversed(range(len(values))):
        discount = 0. if terminal[i] else .995 ** int(ticks[i])
        delta = rewards[i] + discount * next_value - values[i]
        tail = delta + discount * .95 * tail
        advantages[i] = tail
        next_value = values[i]
    return advantages, advantages + values


def update(model, opt, trajectories, epochs=4):
    """One trajectory per field and stage, with (sample, reward, ticks) rows.

    Reward is the option's accumulated payoff. Ticks span the interval until
    the next decision or the end of this stage, including ordinary driving.
    """
    if epochs < 1:
        raise ValueError("Expected at least one recovery PPO epoch")
    rows = [(sample, reward, ticks, i == len(stage) - 1)
            for stage in trajectories for i, (sample, reward, ticks) in enumerate(stage)]
    if not rows:
        return {"samples": 0}

    samples, rewards, ticks, terminal = zip(*rows)
    if any(not isinstance(n, Integral) or n < 1 for n in ticks):
        raise ValueError("Expected positive integer option durations")
    if any(not isinstance(s.action, Integral) or not 0 <= s.action < 5 for s in samples):
        raise ValueError("Invalid recovery option")
    state = torch.stack([s.state for s in samples])
    action = torch.tensor([s.action for s in samples], dtype=torch.long)
    old = torch.stack([s.logp for s in samples])
    values = torch.stack([s.value for s in samples])
    rewards = torch.tensor(rewards, dtype=torch.float32)
    if not all(torch.isfinite(x).all() for x in (state, old, values, rewards)):
        raise FloatingPointError("Nonfinite recovery rollout")
    adv, returns = _targets(rewards, values, ticks, terminal)
    # Centering one or several identical advantages would erase their signal.
    adv = adv / adv.square().mean().sqrt().clamp_min(1.)
    for _ in range(epochs):
        logits, value = model(state)
        dist = Categorical(logits=logits)
        ratio = (dist.log_prob(action) - old).exp()
        actor = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        critic = F.smooth_l1_loss(value, returns)
        entropy = dist.entropy().mean()
        loss = actor + .5 * critic - .01 * entropy
        if not torch.isfinite(loss) or not torch.isfinite(ratio).all():
            raise FloatingPointError("Nonfinite recovery PPO objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite recovery parameters")

    return dict(samples=len(rows), loss=loss.item(), policy=actor.item(), value=critic.item(),
                entropy=entropy.item(), grad_norm=norm.item(), mean_return=returns.mean().item(),
                ratio=ratio.mean().item(), clipped=((ratio - 1.).abs() > .2).float().mean().item())
