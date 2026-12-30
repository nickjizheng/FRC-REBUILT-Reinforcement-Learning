import json
import math
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch


@pytest.fixture
def learner():
    from frc_rebuilt.rl import recovery_ppo as rp

    policy = rp.RecoveryPolicy()
    return rp, policy, torch.optim.Adam(policy.parameters(), lr=3e-4)


def test_option_and_likelihood_are_stable_across_sensor_updates(learner):
    rp, model, _ = learner
    vector = np.ones(24, np.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        draws = [rp.decide(model, vector) for _ in range(50)]
    assert {i for i, _ in draws} == set(range(5))
    vector.fill(0)
    for i, sample in draws:
        assert isinstance(i, int) and i == sample.action
        assert sample.logp.item() == pytest.approx(-math.log(5))
        assert sample.value.item() == 0
        assert not sample.logp.requires_grad and not sample.value.requires_grad
        assert sample.state.dtype == torch.float32 and sample.state[0] == 1
    with pytest.raises(FrozenInstanceError):
        sample.action = 1


@pytest.mark.parametrize("size", [1, 3])
def test_single_and_tied_rewards_still_train_the_selected_maneuver(learner, size):
    rp, model, optimizer = learner
    vector = np.ones(24, np.float32)
    _, sample = rp.decide(model, vector, explore=False)
    sample = replace(sample, action=3)  # Initially all five choices have equal likelihood.
    stats = rp.update(model, optimizer, [[(sample, 2., 12)]] * size)
    greedy, new = rp.decide(model, vector, explore=False)
    assert greedy == 3 and new.logp > sample.logp
    assert stats["samples"] == size and stats["grad_norm"] > 0
    assert torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in model.parameters()])) <= .801
    json.dumps(stats, allow_nan=False)


def test_variable_tick_gae_resets_at_each_field_and_stage(learner):
    rp, model, optimizer = learner
    _, sample = rp.decide(model, np.zeros(24))
    second = replace(sample, value=torch.tensor(2.))
    data = [[(sample, 1., 10), (second, 6., 7)], [], [(sample, -3., 1)]]
    stats = rp.update(model, optimizer, data, epochs=1)
    # The second option has advantage 4 and the next field starts independently.
    first_return = 1 + .995**10 * (2 + .95 * 4)
    assert stats["mean_return"] == pytest.approx((first_return + 6 - 3) / 3)
    assert stats["entropy"] == pytest.approx(math.log(5))
    assert stats["ratio"] == pytest.approx(1.)


@pytest.mark.parametrize("ratio,reward,loss", [(2., 1., -1.2), (.5, -1., .8)])
def test_clipping_follows_reward_sign_and_saved_option_likelihood(learner, ratio, reward, loss):
    rp, model, optimizer = learner
    _, sample = rp.decide(model, np.zeros(24))
    previous = replace(sample, logp=sample.logp - math.log(ratio))
    stats = rp.update(model, optimizer, [[(previous, reward, 5)]], epochs=1)
    assert stats["policy"] == pytest.approx(loss)
    assert stats["clipped"] == 1


def test_empty_invalid_or_nonfinite_data_never_updates_policy(learner):
    rp, model, optimizer = learner
    assert rp.update(model, optimizer, [[], []])["samples"] == 0
    for vector in (np.ones(23), np.ones((1, 24)), np.full(24, np.inf)):
        with pytest.raises(ValueError):
            rp.decide(model, vector)
    _, sample = rp.decide(model, np.ones(24))
    for row in [(sample, 1., 0), (sample, 1., 1.4), (sample, np.nan, 4),
                (replace(sample, action=5), 1., 4),
                (replace(sample, logp=torch.tensor(float("inf"))), 1., 4)]:
        with pytest.raises((ValueError, FloatingPointError)):
            rp.update(model, optimizer, [[row]])
    assert not optimizer.state
