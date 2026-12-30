"""Shared-field learner checks without Isaac or external checkpoints."""
from dataclasses import replace
import io
import json

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import team_ppo as team


def _scene(n):
    rng = np.random.default_rng(123)
    state = rng.uniform(-1., 1., (n, 9)).astype("f")
    prior = rng.uniform(-1., 1., (n, 3)).astype("f")
    logits = rng.normal(size=(n, 3)).astype("f")
    return state, prior, logits


@pytest.mark.parametrize("n", [2, 3])
def test_exact_initial_baseline_and_action_authority(n):
    torch.manual_seed(123)
    state, prior, logits = _scene(n)
    model = team.TeamPolicy(9)
    rng = torch.get_rng_state()
    fixed = model.act(state, prior, prior_logits=logits, explore=False)
    assert torch.equal(rng, torch.get_rng_state())
    np.testing.assert_array_equal(fixed.drive, prior)
    np.testing.assert_array_equal(fixed.ferry, logits[:, 0] > 0)
    np.testing.assert_array_equal(fixed.leave, logits[:, 1] > 0)
    np.testing.assert_array_equal(fixed.receive, logits[:, 2] > 0)
    mask = np.ones((n, 4), bool)
    mask[0] = False
    step = model.act(state, prior, prior_logits=logits, mask=mask)
    assert not step.logp.requires_grad and not step.value.requires_grad
    assert not step.ferry[0] and not step.leave[0] and not step.receive[0]
    assert not step.logp[0].any()
    np.testing.assert_array_equal(step.drive[0], prior[0])
    assert np.any(step.drive[1] != prior[1])
    assert np.max(abs(step.drive-prior)) <= .450001 and np.max(abs(step.drive)) <= 1
    state.fill(0.)
    prior.fill(0.)
    logits.fill(0.)
    mask.fill(False)
    assert step.state.any() and step.prior.any() and step.prior_logits.any() and step.mask[1].all()


def test_leave_trial_reduces_repeat_sampling_without_forcing_a_departure():
    torch.manual_seed(222)
    model = team.TeamPolicy(9)
    state, prior, logits = _scene(3)
    logits[:,1] = [-3.5, .5, -.5]
    with torch.no_grad():
        model.options.bias[1] = .5
    ref = model.act(state, prior, prior_logits=logits, explore=False)
    model.leave_scale = 1.35
    stepped = model.act(state, prior, prior_logits=logits)
    torch.testing.assert_close(stepped.option_logits[:,1], torch.tensor([-4.05, 1.35, 0.]))
    torch.testing.assert_close(stepped.option_logits[:,[0,2]], ref.option_logits[:,[0,2]])
    torch.testing.assert_close(stepped.value, ref.value)
    greedy = model.act(state, prior, prior_logits=logits, explore=False)
    torch.testing.assert_close(greedy.raw, ref.raw)
    torch.testing.assert_close(stepped.prior_logits, torch.from_numpy(logits))
    expected = torch.distributions.Bernoulli(logits=torch.tensor([-4.05,1.35,0.]))
    torch.testing.assert_close(stepped.logp[:,2], expected.log_prob(stepped.raw[:,4]))
    opt = torch.optim.Adam(model.parameters(), lr=.0003)
    rows = [(stepped, [3., 2., 1.], 1)]
    stats = team.update(model, opt, rows, epochs=1)
    assert stats["ratio"] == pytest.approx(1.) and stats["clipped"] == 0
    restart = team.TeamPolicy(9)
    restart.load_state_dict(model.state_dict(),strict=True)
    with pytest.raises(ValueError, match="leave"):
        team.update(restart, torch.optim.Adam(restart.parameters()), rows)


def test_actor_only_sees_relative_peer_positions_critic_uses_joint_observation():
    torch.manual_seed(12)
    state, prior, logits = _scene(3)
    model = team.TeamPolicy(9)
    # Activate the initially zero residual to make the equivariance test meaningful.
    torch.nn.init.normal_(model.steer.weight, std=.05)
    torch.nn.init.normal_(model.options.weight, std=.05)
    def act(order):
        return model.act(state[order], prior[order], prior_logits=logits[order], explore=False)
    a = act([0, 1, 2])
    perm = [2, 0, 1]
    b = act(perm)
    torch.testing.assert_close(a.value[perm], b.value)
    torch.testing.assert_close(a.raw[perm], b.raw)
    torch.testing.assert_close(a.logp[perm], b.logp)
    state[2, 2:] += 4
    c = act([0, 1, 2])
    torch.testing.assert_close(a.raw[0], c.raw[0])
    assert a.value[0] != c.value[0]
    state[2, 0] += .3
    d = act([0, 1, 2])
    assert not torch.equal(a.raw[0], d.raw[0])


def test_gae_discount_and_inactive_rows_keep_separate_credit():
    rewards = torch.tensor([[0., 1.], [0., 2.], [3., 4.]])
    values = torch.tensor([[1., 2.], [3., 4.], [0., 1.]])
    gae, returns = team._targets(rewards, values, [2, 0, 5], .5, .5)
    torch.testing.assert_close(returns, torch.tensor([[.75, 2.5], [3., 6.], [3., 4.]]))
    torch.testing.assert_close(gae, torch.tensor([[-.25, .125], [0., 2.], [3., 3.]]))


def test_delayed_ferry_credit_uses_original_prior_and_ignores_inactive_head():
    torch.manual_seed(17)
    model = team.TeamPolicy(9)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    state, prior, logits = _scene(2)
    active = np.array([[0, 1, 0, 0], [0, 0, 0, 0]])
    sample = model.act(state, prior, prior_logits=logits, mask=active)
    end = model.act(state, mask=np.zeros((2, 4)))
    with torch.no_grad():
        initial = torch.distributions.Bernoulli(logits=sample.prior_logits)
        assert sample.logp[0, 1] == pytest.approx(initial.log_prob(sample.raw[:, 3:])[0, 0])
    # No GAE bootstrap here can see a score arriving 200 ticks later.
    stats = team.update(model, opt, [(sample, [0., 0.], 200), (end, [10., -1.], 1)],
                        epochs=1, gamma=.9985, lam=0)
    assert stats["counts"] == dict(drive=0, ferry=1, leave=0, receive=0)
    assert stats["ratio"] == pytest.approx(1.)
    assert stats["policy"] < 0 and model.options.bias[0].sign() == (1 if sample.ferry[0] else -1)
    assert not model.steer.weight.detach().any() and not model.options.bias[1:].any()


def test_receive_choice_has_its_own_mask_prior_and_gradient():
    torch.manual_seed(48)
    model = team.TeamPolicy(9)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    state, prior, logits = _scene(3)
    mask = np.zeros((3,4), bool)
    mask[2,3] = True
    sample = model.act(state, prior, prior_logits=logits, mask=mask)
    np.testing.assert_array_equal(sample.drive, prior)
    assert not sample.receive[:2].any() and sample.logp[2,3] < 0
    stats = team.update(model, opt, [(sample, [0., 0., 3.], 1)], epochs=1)
    assert stats["counts"] == dict(drive=0, ferry=0, leave=0, receive=1)
    assert not model.options.bias[:2].any()
    assert model.options.bias[2].sign() == (1 if sample.receive[2] else -1)


@pytest.mark.parametrize("n", [2, 3])
def test_full_episode_and_resume(n):
    torch.manual_seed(13)
    state, prior, logits = _scene(n)
    model = team.TeamPolicy(9)
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    rows = [(model.act(state+t/50, prior, prior_logits=logits),
             np.arange(n)+t/10, 1) for t in range(15)]
    stats = team.update(model, opt, rows)
    assert stats["samples"] == 4*n*len(rows)
    assert stats["grad_norm"] > 0 and model.steer.weight.any() and model.options.weight.any()
    json.dumps(stats, allow_nan=False)
    stream = io.BytesIO()
    torch.save(dict(policy=model.state_dict(), optimizer=opt.state_dict()), stream)
    stream.seek(0)
    ck = torch.load(stream, map_location="cpu", weights_only=True)
    other = team.TeamPolicy(9)
    other_opt = torch.optim.Adam(other.parameters())
    other.load_state_dict(ck["policy"], strict=True)
    other_opt.load_state_dict(ck["optimizer"])
    more = [(model.act(state, prior, prior_logits=logits), np.arange(n), 2) for _ in range(4)]
    team.update(model, opt, more)
    team.update(other, other_opt, more)
    for a, b in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(a, b)


def test_bad_input_or_deterministic_rollout_rejected_before_step():
    state, prior, _ = _scene(2)
    model = team.TeamPolicy(9)
    opt = torch.optim.Adam(model.parameters())
    assert team.update(model, opt, []) == {"samples": 0}
    for x in (np.zeros((1, 9)), np.zeros((4, 9)), np.zeros((2, 4)), np.full_like(state,np.nan)):
        with pytest.raises(ValueError):
            model.act(x)
    with pytest.raises(ValueError):
        model.act(state, mask=prior)
    with pytest.raises(ValueError):
        model.act(state, prior*100)
    sample = model.act(state)
    bad = replace(sample, logp=sample.logp*torch.nan)
    for row in ((sample, [0., np.nan], 1), (sample, 1., 1), (sample, [0., 1.], -1),
                (model.act(state, explore=False), [1., 1.], 1), (bad, [1., 1.], 1)):
        with pytest.raises((ValueError, FloatingPointError)):
            team.update(model, opt, [row])
    assert not opt.state
