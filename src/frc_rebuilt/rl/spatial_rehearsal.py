"""Supervised steering practice using saved collection reset camera captures."""
import json
from pathlib import Path

import numpy as np
import torch

from .policy_v2 import PolicyPhase, phase_from_proprio
from .spatial_ppo import auxiliary_loss
from .spatial_targets import collection_targets
from .surround_policy import SURROUND_SHAPE


class Rehearsal:
    """Only training maps contribute gradients. Paired maps are diagnostic."""

    def __init__(self, data_dir: Path, identity: dict, device: str):
        def read(split):
            with np.load(data_dir / (split + ".npz"), allow_pickle=False) as d:
                if json.loads(str(d["contract"])) != identity:
                    raise ValueError(f"{split} capture contract mismatch")
                frames, state = d["frames"], d["state"]
            if (not len(frames) or frames.shape != (len(frames), *SURROUND_SHAPE)
                    or frames.dtype != np.uint8 or state.shape != (len(frames), 30)
                    or not (phase_from_proprio(state) == PolicyPhase.COLLECT).all()):
                raise ValueError(f"Invalid {split} collection captures")
            return frames, state

        samples, pose = read("train")
        frames, state = read("probe")
        if len(state) % 2 or not np.allclose(state[::2, :4], state[1::2, :4], atol=.001):
            raise ValueError("Need paired captures at matching poses")
        self._probe_frames = torch.as_tensor(frames, device=device)
        self._probe_state = torch.as_tensor(state[::2], device=device).repeat_interleave(2, 0)

        # Mirror the spatial evidence and derive field actions again at the
        # actual heading. Every batch includes both halves of each sample.
        self._n = len(samples)
        samples = np.concatenate((samples, samples[..., ::-1]))
        pose = np.concatenate((pose, pose))
        targets = collection_targets(samples, pose)
        if not (targets[-1] > 0).any():
            raise ValueError("No visible training patches for steering")
        self._train = tuple(torch.as_tensor(x, device=device) for x in (samples, pose, *targets))

    def loss(self, model):
        device = self._train[0].device
        ids = torch.randint(self._n, (8,), device=device)
        ids = torch.cat((ids, ids + self._n))
        frames, state, *labels = (x[ids] for x in self._train)
        mean, _, logits, _ = model(frames, state, model.initial_memory(len(ids), device))
        visual, guide = auxiliary_loss(mean, logits, state, *labels)
        return .5 * guide + .05 * visual

    @torch.no_grad()
    def probe(self, model):
        """Same field X thresholds and fixed paired state as train_spatial.probe."""
        frames, state = self._probe_frames, self._probe_state
        mean, _, _, _ = model(frames, state, model.initial_memory(len(state), state.device))
        x = mean[:, 0].tanh()
        if not torch.isfinite(x).all():
            raise FloatingPointError("Invalid paired steering probe")
        left, right = x[::2], x[1::2]
        a, b = left < -.05, right > .05
        return dict(pairs=len(left), correct=int(a.sum() + b.sum()),
                    both_correct=int((a & b).sum()), mean_right_minus_left=float((right-left).mean()))
