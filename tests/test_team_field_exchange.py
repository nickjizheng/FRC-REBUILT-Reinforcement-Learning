"""Physical rollout workers contribute separate episodes, then share one update."""
from concurrent.futures import ThreadPoolExecutor
import copy

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_ppo
from scripts.rl import team_field_exchange as exchange


@pytest.fixture
def data():
    model = team_ppo.TeamPolicy(5)
    model.leave_scale = 1.35
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    episode = []
    for t in (1, 0, 3):
        state = np.full((3, 5), .1 * t)
        sample = model.act(state, explore=True)
        episode.append((sample, np.arange(3, dtype=np.float32) + t, t))
    return model, opt, episode


def _run(path, data, rank, *, gamma=.995, seed=None, timeout=4):
    model, opt, episode = data
    return exchange.shared_update(model, opt, episode[:rank+1],
        directory=path, index=228, rank=rank, size=3, seed=100+rank if seed is None else seed,
        gamma=gamma, timeout=timeout)


def test_leader_updates_once_and_recovers_same_inputs(tmp_path, data, monkeypatch):
    calls = []

    def step(model, opt, episodes, *, gamma):
        calls.append(gamma)
        assert [len(e) for e in episodes] == [1, 2, 3]
        for row, original in zip(episodes[2], data[2], strict=True):
            sample, reward, tick = row
            assert sample.leave_scale == 1.35 and sample.explore
            for name, a in vars(sample).items():
                b = getattr(original[0], name)
                if isinstance(a, np.ndarray):
                    np.testing.assert_array_equal(a, b)
                elif torch.is_tensor(a):
                    assert torch.equal(a, b)
                else:
                    assert a == b
            np.testing.assert_array_equal(reward, original[1])
            assert tick == original[2]
        model.steer.bias.sum().backward()
        opt.step()
        return dict(fields=3, samples=6)

    monkeypatch.setattr(team_ppo, "update_fields", step, raising=False)
    ranks = [copy.deepcopy(data) for _ in range(3)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(_run, tmp_path, ranks[i], i) for i in (1, 0, 2)]
        stats = [job.result() for job in jobs]
    assert stats == [dict(fields=3, samples=6)] * 3
    retry = copy.deepcopy(data)
    assert _run(tmp_path, retry, 0) == stats[0]
    assert calls == [.995]
    assert not torch.equal(data[0].steer.bias, retry[0].steer.bias)
    for model, opt, _ in ranks + [retry]:
        assert exchange._digest(model.state_dict()) == exchange._digest(retry[0].state_dict())
        assert exchange._digest(opt.state_dict()) == exchange._digest(retry[1].state_dict())
        assert opt.state[model.steer.bias]["step"].item() == 1

    data[2][0][1][0] = 99
    with pytest.raises(ValueError, match="Stale"):
        _run(tmp_path, data, 0)


@pytest.mark.parametrize("mismatch", ["seed", "gamma", "optimizer", "policy"])
def test_disagreed_input_never_publishes(tmp_path, data, mismatch):
    with pytest.raises(TimeoutError):
        _run(tmp_path, data, 0, timeout=0)
    if mismatch == "policy":
        with torch.no_grad():
            data[0].steer.bias[0] += .1
    if mismatch == "optimizer":
        data[1].param_groups[0]["lr"] += .002
    with pytest.raises(ValueError, match="Duplicate|Incompatible"):
        _run(tmp_path, data, 1, gamma=.99 if mismatch == "gamma" else .995,
             seed=100 if mismatch == "seed" else 101, timeout=0)
    assert not (tmp_path / "0228" / "result.pt").exists()


@pytest.mark.parametrize("elapsed", [False, True, 0, -1])
def test_invalid_elapsed_rejected_before_serialization(tmp_path, data, elapsed):
    sample, reward, _ = data[2][0]
    data[2][0] = (sample, reward, elapsed)
    with pytest.raises(ValueError, match="elapsed"):
        _run(tmp_path, data, 0, timeout=0)
    assert not (tmp_path / "0228" / "rank-0.pt").exists()


def test_actual_update_and_recovery_match_direct_fields(tmp_path, data):
    model, opt, episode = copy.deepcopy(data)
    expected = team_ppo.update_fields(model, opt, [episode[:n] for n in (1, 2, 3)])
    for i in (1, 2):
        with pytest.raises(TimeoutError):
            _run(tmp_path, copy.deepcopy(data), i, timeout=0)
    actual = _run(tmp_path, data, 0)
    assert actual["field_lengths"] == expected["field_lengths"] == [1, 2, 3]
    assert exchange._digest(model.state_dict()) == exchange._digest(data[0].state_dict())
    assert exchange._digest(opt.state_dict()) == exchange._digest(data[1].state_dict())
