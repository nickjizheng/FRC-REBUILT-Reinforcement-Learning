"""Shared recurrent four-camera policy for physical match decisions.

The caller aligns the previous memory before each frame and keeps this
frame's features for every decision made at that instant, also during PPO.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Bernoulli, Categorical, Independent, Normal

from .score_ppo import CollectionScorePolicy, DRIVE, RETRY
from .spatial_model import SpatialPolicy, _field_mean


class UnifiedPolicy(nn.Module):
    """Warm-start one trainable spatial backbone and the V5 decision heads."""

    def __init__(self, spatial: SpatialPolicy, legacy: CollectionScorePolicy):
        super().__init__()
        if any(module is not None for module in (legacy.pile, legacy.fullness, legacy.navigation)):
            raise ValueError("Expected the original 32-input V5 controller")
        self.spatial = spatial
        self.legacy = legacy
        self.kinds = legacy.kinds
        self.fusion = nn.Sequential(
            nn.Linear(512 + 32, 128), nn.LayerNorm(128), nn.SiLU(),
        )
        self.heads = nn.ModuleDict()
        for kind in self.kinds:
            width = 5 if kind in RETRY else 3 if kind in (*DRIVE, "opening", "escape") else 1
            head = nn.Linear(128, width + 1)
            # Small nonzero weights let both actor and critic train the shared
            # recurrent map from the first update without erasing the prior.
            nn.init.normal_(head.weight, std=.001)
            nn.init.zeros_(head.bias)
            self.heads[kind] = head
        # Preserve the original parameter objects and optimizer associations.
        self.requires_grad_(True)
        self.train()

    def features(self, frames: Tensor, proprio: Tensor, aligned_memory: Tensor
                 ) -> tuple[Tensor, Tensor, Tensor]:
        """One spatial update. Return shared features, memory and field drive logits."""
        shared, _, memory = self.spatial.features(frames, proprio, aligned_memory)
        drive = _field_mean(self.spatial.actor(shared)[:, :3], proprio)
        return shared, memory, drive

    def collector_logits(self, shared: Tensor, drive: Tensor) -> Tensor:
        """Reassemble all seven original field logits before the actuator mask."""
        return torch.cat((drive, self.spatial.actor(shared)[:, 3:]), dim=-1)

    def distribution(self, state: Tensor, kind: str, shared: Tensor, drive: Tensor):
        """Combine the decision prior and current recurrent features for a batch."""
        if kind not in self.heads:
            raise ValueError(f"Unknown decision kind {kind}")
        if (state.ndim != 2 or state.shape[1] != 32
                or shared.shape != (len(state), 512) or drive.shape != (len(state), 3)):
            raise ValueError("Expected aligned batches of state (N,32), features (N,512) and drive (N,3)")
        prior, estimate = self.legacy.distribution(state, kind)
        hidden = self.fusion(torch.cat((shared, state), dim=-1))
        output = self.heads[kind](hidden)
        shift = output[:, :-1]
        value = estimate + output[:, -1] + .03 * self.spatial.value(shared).squeeze(-1)

        if kind in RETRY:
            return Categorical(logits=prior.logits + shift), value
        if kind == "intent":
            return Normal(prior.mean + shift[:, 0], prior.scale), value
        if isinstance(prior, Bernoulli):
            return Bernoulli(logits=prior.logits + shift[:, 0]), value

        # The score vector prepends a flag to the pose. Rotate only the new
        # local correction. Both previous actors already produce field axes.
        delta = _field_mean(shift, state[:, 1:])
        std = prior.base_dist.scale
        if kind in ("collect", "outbound"):
            # Drive the full joystick. Keep the former short residual as a
            # bounded adjustment to the spatial controller during warm-start.
            amount, noise = (.23, .25) if kind == "collect" else (.20, .18)
            mean = drive + amount * prior.mean.tanh() + delta
            spatial_log_std = self.spatial.log_std[:3].clamp(-3., 0.)
            std = noise * torch.lerp(std.log(), spatial_log_std, .10).exp()
        else:
            # Preserve the scale of existing low-noise direct control heads.
            mean = prior.mean + {"opening": .10, "return": .19}.get(kind, 1.) * delta
        return Independent(Normal(mean, std), 1), value
