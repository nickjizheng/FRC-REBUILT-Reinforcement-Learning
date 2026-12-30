"""A four-camera policy with pose-aligned, robot-relative spatial memory.

State belongs to the caller. Align the previous state immediately before each
forward pass, including when replaying a sequence for gradient updates.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from frc_rebuilt.rl.surround_policy import SURROUND_SHAPE


def _heading(proprio: Tensor) -> Tensor:
    # Normalize potentially jittered sine/cosine. The zero-filled initial
    # state also maps to a valid heading.
    return torch.atan2(proprio[:, 2], proprio[:, 3])


def _field_mean(local: Tensor, proprio: Tensor) -> Tensor:
    """Rotate the two chassis-relative translation logits into drive() axes."""
    yaw = _heading(proprio)
    c, s = yaw.cos(), yaw.sin()
    x, y = local[:, 0], local[:, 1]
    field = torch.stack((c * x - s * y, s * x + c * y), dim=1)
    return torch.cat((field, local[:, 2:]), dim=1)


def align_memory(memory: Tensor, prev_proprio: Tensor, proprio: Tensor,
                 reset: Tensor) -> Tensor:
    """Sample the previous map at each current cell's physical field point.

    The 8 m square uses grid_sample coordinates (column, row) = (-left,
    -forward) / 4 m. Pose deltas use field coordinates already divided by 8.
    Rotating into the *previous* chassis frame gives the inverse sampling
    transform. Out-of-view content disappears at the map edges.
    """
    batch = memory.shape[0]
    if (memory.ndim != 4 or memory.shape[-1] != memory.shape[-2]
            or prev_proprio.shape != proprio.shape or proprio.ndim != 2
            or proprio.shape[0] != batch or proprio.shape[1] < 4
            or reset.shape != (batch,) or reset.dtype != torch.bool):
        raise ValueError("Expected a square memory, paired pose batches and one reset bit per slot")

    old = _heading(prev_proprio)
    delta = _heading(proprio) - old
    c, s = delta.cos(), delta.sin()
    dx, dy = ((proprio[:, :2] - prev_proprio[:, :2]) * 2.).unbind(1)
    forward = old.cos() * dx + old.sin() * dy
    left = -old.sin() * dx + old.cos() * dy
    theta = torch.stack((c, s, -left, -s, c, -forward), dim=1).reshape(batch, 2, 3)
    # A reset can follow an invalid observation. Clear both data and pose
    # before sampling, preserving gradients only for the continuing slots.
    theta = theta.masked_fill(reset[:, None, None], 0.)
    memory = memory.masked_fill(reset[:, None, None, None], 0.)
    grid = F.affine_grid(theta, memory.shape, align_corners=False)
    return F.grid_sample(memory, grid, padding_mode="zeros", align_corners=False)


def _downsample(in_channels: int, out_channels: int) -> nn.Sequential:
    # Even kernel keeps the output centred on the corresponding 2x2 cells.
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
        nn.GroupNorm(8, out_channels), nn.SiLU(),
    )


class _Residual(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x + self.layers(x))


class _MapGRU(nn.Module):
    """Update observed tiles and retain occluded tiles with a 2 s half-life."""

    def __init__(self, width: int):
        super().__init__()
        self.gates = nn.Conv2d(2 * width, 2 * width, 3, padding=1)
        self.candidate = nn.Conv2d(2 * width, width, 3, padding=1)

    def forward(self, image: Tensor, memory: Tensor, observed: Tensor) -> Tensor:
        gates = self.gates(torch.cat((image, memory), dim=1)).sigmoid()
        reset, write = gates.chunk(2, dim=1)
        candidate = self.candidate(torch.cat((image, reset * memory), dim=1)).tanh()
        # 10 Hz policy clock. A visible empty tile can overwrite stale FUEL,
        # whereas a fully occluded tile receives no new visual evidence.
        return torch.where(observed, memory + write * (candidate - memory),
                           memory * (0.5 ** (1 / 20)))


class SpatialPolicy(nn.Module):
    """Recurrent actor, state value and auxiliary floor-FUEL density logits.

    The actor sees only packed RGB, metric height, visibility, its own
    pose/state and spatial history. The critic shares these visual features.
    """

    memory_shape = (128, 20, 20)

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _downsample(5, 32), _downsample(32, 64), _Residual(64),
        )
        self.to_map = nn.Sequential(_downsample(64, 128), _Residual(128), _Residual(128))
        self.recurrent = _MapGRU(128)
        # A fine skip keeps the 20 cm density head sensitive to individual
        # pickups even though the persistent state is stored on a 40 cm grid.
        self.context = nn.Conv2d(128, 32, 1)
        self.density = nn.Sequential(
            nn.Conv2d(64 + 32, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv2d(64, 1, 1),
        )
        self.scene = nn.Sequential(
            _downsample(128, 192), _Residual(192),
            _downsample(192, 320), _Residual(320), _Residual(320),
            nn.Conv2d(320, 64, 1), nn.SiLU(),
        )
        # Preserve where each cluster is. Pooling the entire scene into
        # a single vector per channel loses the distinction between sides.
        self.fusion = nn.Sequential(
            nn.Linear(65 * 5 * 5 + 30, 512), nn.LayerNorm(512), nn.SiLU(),
        )
        self.actor = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 7))
        self.value = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 1))
        self.log_std = nn.Parameter(torch.full((7,), -.6))

    def initial_memory(self, batch_size: int, device: torch.device | str) -> Tensor:
        return torch.zeros((batch_size, *self.memory_shape), device=device)

    def features(self, frames: Tensor, proprio: Tensor, memory: Tensor
                 ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode once. Return the shared visual state, density logits and next memory."""
        if (frames.dtype != torch.uint8 or frames.ndim != 4
                or frames.shape[1:] != SURROUND_SHAPE):
            raise ValueError("Expected pack_surround uint8 frames shaped (N, 5, 160, 160)")
        batch = frames.shape[0]
        if proprio.shape != (batch, 30) or memory.shape != (batch, *self.memory_shape):
            raise ValueError("Expected 30 state features and one aligned memory per frame")
        image = frames.float()
        seen = image[:, 4:5] / 255.
        rgb = (image[:, :3] / 255. - .5) * seen
        # Decode centimetres around the carpet, keeping low FUEL distinct.
        height = (image[:, 3:4] - 32.) * .01 * seen
        fine = self.encoder(torch.cat((rgb, height, seen), dim=1))
        state = self.recurrent(self.to_map(fine), memory, F.max_pool2d(seen, 8) > 0)
        context = F.interpolate(self.context(state), scale_factor=2, mode="bilinear",
                                align_corners=False)
        density = self.density(torch.cat((fine, context), dim=1))
        local_counts = F.avg_pool2d(density.sigmoid(), 8)
        visual = torch.cat((self.scene(state), local_counts), dim=1).flatten(1)
        shared = self.fusion(torch.cat((visual, proprio), dim=1))
        return shared, density, state

    def forward(self, frames: Tensor, proprio: Tensor, memory: Tensor
                ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return pre-tanh field action means, value, density and next state."""
        shared, density, state = self.features(frames, proprio, memory)
        return (_field_mean(self.actor(shared), proprio), self.value(shared).squeeze(-1),
                density, state)
