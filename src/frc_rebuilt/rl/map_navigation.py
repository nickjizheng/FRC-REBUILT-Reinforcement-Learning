"""A camera-only spatial correction to the existing V5 navigation decisions."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .surround_policy import SURROUND_SHAPE, pack_surround


NAVIGATION_KINDS = ("opening", "outbound", "collect", "return", "escape",
                    "pickup_retry", "return_retry")
RETRIES = ("pickup_retry", "return_retry")
# Keep activation memory bounded when both slots drive for the whole match.
MAP_BATCH = 64


def snapshot(surround):
    """Use the same full-resolution camera encoding as the frozen collector.

    pack_surround allocates fresh storage. The simulator can now safely reuse
    its float observation buffers before the corresponding PPO update.
    """
    if surround is None:
        raise ValueError("Navigation requires the current fused camera map")
    return torch.from_numpy(pack_surround(np.asarray(surround)[None])[0])


class MapNavigation(nn.Module):
    """Keep position through the convolutional encoder and flatten a 10x10 grid.

    Maps are egocentric. The output is a learned adjustment in local axes for
    driving and in the existing action order for discrete retry decisions.
    The last scalar predicts a correction to the corresponding critic.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(5, 12, 4, stride=4), nn.GroupNorm(3, 12), nn.SiLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(),
        )
        self.fusion = nn.Sequential(nn.Linear(16*10*10 + 32, 64), nn.LayerNorm(64), nn.Tanh())
        self.heads = nn.ModuleDict()
        for k in NAVIGATION_KINDS:
            layer = nn.Linear(64, 6 if k in RETRIES else 4)
            # Preserve the parent until an on-policy update. The encoder and
            # fusion layer retain nonzero weights for the next gradient step.
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.heads[k] = layer

    @staticmethod
    def decode(frame):
        # uint8 RGB, cm above the carpet with offset 32, observed mask.
        # Unknown cells stay zero. Observed black carpet still has seen=1.
        seen = frame[:, 4:5].float().div_(255.)
        rgb = frame[:, :3].float().div_(255.).sub_(.5).mul_(seen)
        height = frame[:, 3:4].float().sub_(32.).mul_(.01).mul_(seen)
        return torch.cat((rgb, height, seen), dim=1)

    def forward(self, frame, state, kind):
        shape = (*state.shape[:-1], *SURROUND_SHAPE)
        if (frame is None or frame.dtype != torch.uint8 or frame.shape != shape
                or state.ndim not in (1,2)):
            raise ValueError(f"Expected a packed camera map with shape {shape}")
        x = self.decode(frame.reshape(-1, *SURROUND_SHAPE))
        visual = self.encoder(x)
        h = self.fusion(torch.cat((visual, state[..., :32].reshape(-1,32)), dim=1))
        output = self.heads[kind](h)
        if state.ndim == 1:
            output = output.squeeze(0)
        shift, value = output[..., :-1], output[..., -1]
        if kind not in RETRIES:
            # Score state has a flag before proprioception. Its sine and
            # cosine live at indices 3 and 4, one later than the raw pose.
            sine, cosine = state[..., 3], state[..., 4]
            front, left, yaw = shift.unbind(-1)
            shift = torch.stack((cosine*front - sine*left, sine*front + cosine*left, yaw), -1)
            # The 10 Hz drive heads explore with much lower variance than
            # the residual or escape actions. Scale their initial updates too.
            shift = shift * {"opening": .10, "return": .19}.get(kind, 1.)
        return shift, value


@torch.no_grad()
def map_stats(model, samples, groups):
    """Measure sensitivity to left/right reversal, holding all other inputs fixed.

    These probes never change the rollout. Compare deterministic actions after
    the update, using at most 16 evenly spaced, real camera frames per head.
    """
    heads = {}
    for kind in NAVIGATION_KINDS:
        if kind not in groups:
            continue
        idx = groups[kind][0].tolist()
        subset = [samples[idx[i]] for i in np.linspace(0, len(idx)-1, min(16,len(idx)), dtype=int)]
        state = torch.stack([s.state for s in subset])
        frames = torch.stack([s.frame for s in subset])
        def prediction(frame):
            dist, _ = model.distribution(state, kind, frame=frame)
            return dist.probs if kind in RETRIES else dist.mean.tanh()
        delta = (prediction(frames) - prediction(frames.flip(-1))).abs()
        heads[kind] = dict(samples=len(idx), probes=len(subset),
                           observed_fraction=frames[:,4].float().mean().item()/255.,
                           mirror_mean_abs=delta.mean().item(),
                           mirror_max_abs=delta.max().item())
    return dict(frames=sum(h["samples"] for h in heads.values()),
                shape=list(SURROUND_SHAPE), heads=heads)
