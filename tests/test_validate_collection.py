"""Validate the complete batch and preserve episode boundaries without Isaac."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import spatial_ppo


class FakeEnv:
    def __init__(self, fault=None):
        self.rng = np.random.default_rng(47)
        self.cfg = SimpleNamespace(num_envs=2, balanced_collection_layouts=False)
        self.fault = fault

    def observation(self):
        state = np.zeros((2, 30), np.float32)
        state[:, 0] = self.tick / 8
        state[:, 1] = [0, 1]
        state[self.ends <= self.tick, 0] = -999
        return dict(proprio=state)

    def reset_slots(self, indices):
        assert list(indices) == [0, 1] and self.cfg.balanced_collection_layouts
        assert self.rng.random() == np.random.default_rng([89, 2]).random()
        self.tick = 0
        self.ends = np.array([200, 201])
        if self.fault == "early":
            self.ends[1] = 199
        if self.fault == "late":
            self.ends[1] = 202
        return self.observation()

    def step(self, actions):
        self.tick += 1
        done = self.ends == self.tick
        events = {}
        for i in np.flatnonzero(done):
            events[int(i)] = dict(
                terminal_reason="skill_success" if self.fault == "reason" else "horizon",
                new_held=17 if i == 0 else 7,
                fuel_layout="official" if i == 0 or self.fault == "layouts" else "random",
            )
        if self.fault == "missing":
            events.clear()
        return self.observation(), np.zeros(2), done, dict(
            unhealthy=[0] if self.fault == "unhealthy" else [], episode_stats=events,
        )


@pytest.fixture
def policy(monkeypatch):
    def choose(model, frames, state, history, *, explore):
        assert not model.training and not explore and not torch.is_grad_enabled()
        if state[1, 0] == 0:
            assert history is None
        else:
            assert history.memory == int(state[1, 0]*8)
            assert history.reset.tolist() == [history.memory == 200, False]
        return (SimpleNamespace(memory=int(state[1, 0]*8)+1),
                np.arange(14, dtype=float).reshape(2, 7))

    monkeypatch.setattr(spatial_ppo, "choose", choose)
    monkeypatch.setattr(spatial_ppo, "inputs", lambda obs, device: (
        None, torch.as_tensor(obs["proprio"], device=device)))
    return torch.nn.Linear(1, 1)


def test_synchronized_sweep_tracks_pre_reset_paths_and_restores_controls(policy):
    from scripts.rl.validate_collection import validate_collection

    env = FakeEnv()
    original = env.rng
    result = validate_collection(env, policy, "cpu", 89)
    json.dumps(result, allow_nan=False)
    assert env.tick == 201 and env.rng is original
    assert env.rng.random() == np.random.default_rng(47).random()
    assert policy.training and not env.cfg.balanced_collection_layouts
    assert result["summary"]["trials"] == 2 and result["summary"]["mean_new_held"] == 12
    first, second = result["episodes"]
    assert (first["ticks"], second["ticks"]) == (200, 201)
    assert first["first_drive"] == [0, 1, 2] and second["first_drive"] == [7, 8, 9]
    assert first["path"] == [[i, 0] for i in range(0, 200, 5)]
    assert second["path"] == [[i, 8] for i in range(0, 201, 5)]
    assert second["terminal"]["fuel_layout"] == "random"


@pytest.mark.parametrize("fault", ["early", "late", "missing", "unhealthy", "reason",
                                   "layouts", "weights"])
def test_incomplete_or_unhealthy_batches_never_produce_results(policy, fault):
    from scripts.rl.validate_collection import validate_collection

    env = FakeEnv(fault)
    original = env.rng
    policy.eval()
    if fault == "weights":
        with torch.no_grad():
            policy.weight.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        validate_collection(env, policy, "cpu", 89)
    assert not policy.training and env.rng is original and not env.cfg.balanced_collection_layouts
