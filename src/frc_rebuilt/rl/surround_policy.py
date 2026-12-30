"""Opt-in DrQ-v2 input for VecEnvCfg(surround_observation=True).

Use a fresh agent and separate replay with obs_shape=SURROUND_SHAPE.
The saved RGB agents have a different encoder and feature width.

    agent = DrQV2Agent(surround_config(device="cpu"))
    frames = pack_surround(obs["surround"])
    action = agent.act(frames, obs["proprio"], explore=False)

Pass the same frames to replay. With this configuration, each privileged
vector supplied to replay is an empty float32 array.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .drqv2 import DrQConfig


SURROUND_SHAPE = (5, 160, 160)


def surround_config(*, device: str = "cpu", proprio_dim: int = 22) -> DrQConfig:
    """Configure the standard actor and critic to use only the map and proprioception."""
    from .drqv2 import DrQConfig

    channels, height, width = SURROUND_SHAPE
    return DrQConfig(
        frame_channels=channels,
        frame_h=height,
        frame_w=width,
        proprio_dim=proprio_dim,
        privileged_dim=0,
        device=device,
    )


def pack_surround(features: np.ndarray) -> np.ndarray:
    """Convert a batch of BirdsEye.features() to contiguous DrQ/replay uint8.

    Channels are RGB, height in centimetres plus 32, and visibility (0 or 255).
    Saturate below -0.32 m and above 2.23 m. Unknown cells have every byte zero.
    A visible black floor pixel is [0, 0, 0, 32, 255].
    """
    x = np.asarray(features)
    if x.ndim != 4 or x.shape[1:] != SURROUND_SHAPE or x.dtype.kind != "f":
        raise ValueError(
            "Expected floating-point surround features shaped (N, 5, 160, 160)"
        )
    if not np.isfinite(x).all():
        raise ValueError("Non-finite surround features")
    rgb, height, seen = x[:, :3], x[:, 3], x[:, 4]
    if np.any((rgb < 0) | (rgb > 1)):
        raise ValueError("Expected normalized RGB in [0, 1]")
    if np.any((seen != 0) & (seen != 1)):
        raise ValueError("Expected a binary visibility mask")

    frames = np.empty(x.shape, dtype=np.uint8)
    frames[:, :3] = np.rint(rgb * 255)
    frames[:, 3] = np.rint(np.clip(height, -0.32, 2.23) * 100 + 32)
    frames[:, 4] = seen * 255
    frames *= seen[:, None].astype(np.uint8)
    return frames
