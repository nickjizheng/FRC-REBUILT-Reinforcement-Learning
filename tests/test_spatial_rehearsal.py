"""Offline steering practice stays separate from PPO returns and held-out frames."""
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import spatial_ppo as ppo


def captures(tmp_path, *, pairs=2, identity=None):
    for split, n in (("train", 3), ("probe", pairs)):
        frames = np.zeros((n, 5, 160, 160), np.uint8)
        frames[:, 4], frames[:, 3] = 255, 32
        frames[:, :4, 44:47, 48:51] = np.array([240, 210, 20, 45])[:, None, None]
        state = np.zeros((n, 30), np.float32)
        state[:, [2, 24]] = 1
        if split == "probe":
            frames[1::2] = frames[1::2, :, :, ::-1]
            state[1::2, 8] = 4
            state[:, 9] = 1  # identify held-out examples
        np.savez(tmp_path / (split + ".npz"), frames=frames, state=state,
                 contract=json.dumps(identity or {"version": 1}))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.slope = torch.nn.Parameter(torch.tensor(.1))
        self.rgb = torch.nn.Parameter(torch.tensor(.2))
        self.log_std = torch.nn.Parameter(torch.full((7,), -.6))

    def initial_memory(self, n, device):
        return torch.zeros(n, 1, 1, 1, device=device)

    def forward(self, frames, state, memory):
        self.last = frames, state, memory
        sign = 1 - 2 * (frames[:, 0, 44, 48] > 0).float()
        return (torch.stack([self.slope * sign] + [sign * 0] * 6, 1),
                sign * 0, self.rgb.expand(len(sign), 1, 40, 40), memory)


def test_practice_mirrors_training_only_and_probe_clamps_state(tmp_path):
    from frc_rebuilt.rl.spatial_rehearsal import Rehearsal
    captures(tmp_path)
    r = Rehearsal(tmp_path, {"version": 1}, "cpu")
    model = Tiny()
    r.loss(model).backward()
    frames, state, memory = model.last
    assert len(state) == 16 and not state[:, 9].any() and not memory.any()
    assert torch.equal(frames[:8], frames[8:].flip(-1))
    assert model.slope.grad < 0 and model.rgb.grad > 0 and model.log_std.grad is None
    summary = r.probe(model)
    assert (summary["pairs"], summary["correct"], summary["both_correct"]) == (1, 2, 1)
    assert summary["mean_right_minus_left"] == pytest.approx(2 * np.tanh(.1))
    _, state, _ = model.last
    assert state[:, 9].all() and torch.equal(state[0], state[1])


def test_incompatible_maps_or_unpaired_probe_rejected(tmp_path):
    from frc_rebuilt.rl.spatial_rehearsal import Rehearsal
    captures(tmp_path, pairs=3)
    with pytest.raises(ValueError, match="contract"):
        Rehearsal(tmp_path, {"version": 2}, "cpu")
    with pytest.raises(ValueError, match="pair"):
        Rehearsal(tmp_path, {"version": 1}, "cpu")


def test_rehearsal_contributes_once_per_epoch_before_clipping(tmp_path):
    from frc_rebuilt.rl.spatial_rehearsal import Rehearsal
    from unittest.mock import Mock
    captures(tmp_path)
    teacher = Mock(wraps=Rehearsal(tmp_path, {"version": 1}, "cpu"))
    model = Tiny()
    frames = torch.zeros((1, 5, 160, 160), dtype=torch.uint8)
    state = torch.zeros((1, 30))
    state[:, [2, 24]] = 1
    decision, _ = ppo.choose(model, frames, state, None, explore=False)
    row = ppo.Transition(frames, state, decision, torch.zeros(1), torch.tensor([True]))
    stats = ppo.update(model, torch.optim.SGD(model.parameters(), lr=1.e-3),
                       [row] * 3, torch.zeros(1), seq_len=1, epochs=2, imitation=0.,
                       rehearsal=teacher)
    assert teacher.loss.call_count == 2 and stats["rehearsal"] > 0
    assert model.slope > .1 and model.rgb < .2
