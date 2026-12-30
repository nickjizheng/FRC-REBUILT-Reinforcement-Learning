import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import return_ppo as rp


def test_correction_is_zero_at_start_and_bounded_in_exploration():
    policy = rp.ReturnPolicy()
    state = np.linspace(-1, 1, 16, dtype=np.float32)
    correction, _ = rp.decide(policy, state, explore=False)
    np.testing.assert_array_equal(correction, np.zeros(3))
    torch.manual_seed(4)
    correction, sample = rp.decide(policy, state, explore=True)
    state.fill(0)
    assert sample.state[0] == -1
    assert correction.shape == (3,) and correction.dtype == np.float32
    assert np.any(correction) and np.all(np.abs(correction) <= .15)
    np.testing.assert_allclose(correction, .15 * sample.raw.tanh().numpy())
    assert not sample.logp.requires_grad


def test_terminal_scores_propagate_only_inside_their_own_navigation_steps():
    policy = rp.ReturnPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    torch.manual_seed(11)
    samples = [rp.decide(policy, np.full(16, i, np.float32), explore=True)[1]
               for i in range(3)]
    trajectories = [[(samples[0], 0.), (samples[1], 2.)], [], [(samples[2], 8.)]]
    stats = rp.update(policy, optimizer, trajectories, epochs=1)
    assert stats["samples"] == 3
    assert stats["mean_return"] == pytest.approx((.995 * .98 * 2 + 2 + 8) / 3)
    assert stats["ratio"] == pytest.approx(1., abs=1e-5)
    assert stats["grad_norm"] > 0.
    assert torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in policy.parameters()])) <= .801
    assert np.any(rp.decide(policy, np.ones(16, np.float32), explore=False)[0])
    json.dumps(stats, allow_nan=False)


def test_empty_slots_are_not_ppo_samples_and_single_sample_is_finite():
    policy = rp.ReturnPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    assert rp.update(policy, optimizer, [[], []])["samples"] == 0
    assert not optimizer.state
    _, sample = rp.decide(policy, np.zeros(16, np.float32), explore=True)
    result = rp.update(policy, optimizer, [[], [(sample, 1.)]])
    assert result["samples"] == 1 and np.isfinite(result["loss"])


@pytest.mark.parametrize("ratio,reward,expected", [(2., 1., -1.2), (.5, -1., .8)])
def test_clip_uses_the_probability_of_the_original_raw_sample(ratio, reward, expected):
    policy = rp.ReturnPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    _, sample = rp.decide(policy, np.zeros(16, np.float32), explore=True)
    original = torch.distributions.Normal(torch.zeros(3), policy.log_std.detach().exp())
    logp = original.log_prob(sample.raw).sum()
    torch.testing.assert_close(sample.logp, logp)
    previous = replace(sample, logp=logp - math.log(ratio))
    result = rp.update(policy, optimizer, [[(previous, reward)]], epochs=1)
    assert result["ratio"] == pytest.approx(ratio)
    assert result["clipped"] == 1.
    assert result["policy"] == pytest.approx(expected)


def test_invalid_observations_and_rewards_fail_closed():
    policy = rp.ReturnPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    for state in (np.zeros((1, 16)), np.zeros(15), np.full(16, np.inf)):
        with pytest.raises(ValueError):
            rp.decide(policy, state, explore=True)
    _, sample = rp.decide(policy, np.zeros(16, np.float32), explore=True)
    with pytest.raises((FloatingPointError, ValueError)):
        rp.update(policy, optimizer, [[(sample, np.nan)]])
    assert not optimizer.state
