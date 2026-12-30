"""Small CPU rollouts spanning continuous, binary and categorical choices."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo


KINDS = ("collect", "return", "outbound", "leave", "fire", "pickup_retry", "return_retry")


def test_drive_trace_decays_by_simulated_ticks_across_held_and_instant_actions():
    # Same 1.5 s, same terminal payoff, zero intermediate values. A held
    # command and concurrent decisions should not change this coefficient.
    for intervals in ([15], [1]*15, [0, 15], [4, 0, 7, 4]):
        n = len(intervals)
        adv, target = ppo._collection_targets(
            torch.tensor([0.]*n+[1., 9.]), torch.zeros(n+2),
            [*intervals, 1, 1], [False]*n+[True, True],
            ["escape"]+["return"]*(n-1)+["fire", "fire"])
        assert adv[0].item() == pytest.approx((ppo.GAMMA*ppo.LAMBDA)**15)
        torch.testing.assert_close(adv, target)
        assert target[-2:].tolist() == [1., 9.]


def test_motion_credit_reports_each_field_and_action_without_changing_loss():
    m = ppo.CollectionScorePolicy()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    def row(kind, amount, dt):
        return (ppo.decide(m, np.zeros(32), kind, explore=False)[1], amount, dt)
    stats = ppo.update(m, opt, [[row("escape", 0., 15), row("return", 100., 1)],
                               [], [row("return", -1., 1)]], epochs=1)
    assert stats["trace_unit"] == "tick"
    a, empty, b = stats["motion_credit"]
    assert empty == {} and set(b) == {"return"}
    assert a["escape"]["raw_mean"] == pytest.approx((ppo.GAMMA*ppo.LAMBDA)**15)
    assert a["escape"]["ticks"] == 15 and a["escape"]["samples"] == 1
    assert b["return"]["raw_mean"] == pytest.approx(-.01)
    assert b["return"]["positive_fraction"] == 0.
    assert b["return"]["ppo_mean"] < 0
    assert abs(stats["policy"]) < 1e-5
    json.dumps(stats, allow_nan=False)


def test_collection_credit_reaches_later_scores_without_crossing_fields():
    rewards=torch.tensor([0.,0.,.25,1.,10.,0.])
    values=torch.tensor([.5,.2,0.,.3,.1,.1])
    dt=[0,100,300,1,1,20]
    ends=[False,False,False,True,True,True]
    kinds=["intent","leave","return","fire","intent","leave"]
    expected=.25*ppo.GAMMA**100 + ppo.GAMMA**400
    ordinary=ppo._targets(rewards,values,dt,ends)
    adv,targets=ppo._collection_targets(rewards,values,dt,ends,kinds)
    assert targets[:2].tolist()==pytest.approx([expected,expected])
    assert adv[:2].tolist()==pytest.approx([expected-.5,expected-.2])
    torch.testing.assert_close(adv[2:4],ordinary[0][2:4])
    torch.testing.assert_close(targets[2:4],ordinary[1][2:4])
    assert targets[4:].tolist()==[10.,0.]
    assert adv[-1]<0


def test_collection_signal_accounts_for_large_deliveries_and_subsequent_cycles():
    kinds=["leave","return","fire","collect","fire"]
    ends=[False]*4+[True]
    def signal(first,second):
        reward=torch.tensor([0.,0.,float(first),0.,float(second)])
        return ppo._collection_targets(reward,torch.zeros(5),[60,30,90,100,1],ends,kinds)[0][0]
    assert signal(40,40)>signal(40,0)>signal(15,0)
    assert signal(0,0)==0


def test_collection_credit_diagnostics_preserve_batch_and_separate_decisions():
    model = ppo.RecoveryScorePolicy()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    # Short and productive trips with identical state. The value heads start
    # at zero, and scores for the two fields must not mix.
    def trip(score):
        return [(ppo.decide(model, np.zeros(32), kind, explore=False)[1],
                 score if kind == "fire" else 0., 0)
                for kind in ("intent", "leave", "return", "fire")]
    stats = ppo.update(model, opt, [trip(100.), trip(500.)], epochs=1)
    groups = stats["credit"]
    assert set(groups) == {"intent", "leave", "other"}
    assert groups["intent"] == groups["leave"]
    assert groups["leave"]["raw_mean"] == pytest.approx(3.)
    assert groups["leave"]["raw_std"] == pytest.approx(2.)
    assert groups["leave"]["positive_fraction"] == .5
    # The return and fire decisions occur on the same simulation tick.
    assert groups["other"]["raw_mean"] == pytest.approx(3.)
    assert abs(stats["policy"]) < 1e-5
    json.dumps(stats, allow_nan=False)

    model.use_pickup_value = False
    assert "credit" not in ppo.update(model, opt, [trip(100.)], epochs=1)


def test_credit_diagnostics_omit_unsampled_heads_without_nan():
    model = ppo.RecoveryScorePolicy()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    sample = ppo.decide(model, np.zeros(32), "leave", explore=False)[1]
    stats = ppo.update(model, opt, [[(sample, 100., 1)]], epochs=1)
    assert stats["credit"] == {"leave": dict(raw_mean=1., raw_std=0., positive_fraction=1.)}
    json.dumps(stats, allow_nan=False)


def test_departure_credit_audit_uses_next_exit_value_only_within_same_field():
    model = ppo.RecoveryScorePolicy()
    opt = torch.optim.Adam(model.parameters(), lr=.001)

    def row(kind, reward, dt, v=0., depart=True):
        x = np.zeros(32, dtype=np.float32)
        x[8], x[24] = 1/64, 231/1600
        _, s = ppo.decide(model, x, kind, explore=False)
        if kind == "leave":
            raw = torch.tensor(float(depart))
            s = replace(s, raw=raw, logp=model.distribution(s.state, kind)[0].log_prob(raw).detach())
        return replace(s, value=torch.tensor(v)), reward, dt

    first = [row("leave", 0, 5, depart=False), row("leave", 0, 0, 1.),
             row("return", 0, 60), row("fire", 10, 20), row("outbound", 500, 1, 2.),
             row("outbound", 0, 5, 50.)]
    second = [row("leave", 0, 0, 1.), row("return", 20, 40)]
    third = [row("outbound", 500, 1, 100.)]
    stats = ppo.update(model, opt, [first, second, third], epochs=1)
    a,b = stats["departures"]
    assert (a["tick"], a["held"]) == (231, 1)
    assert a["raw_advantage"] == pytest.approx(.1*ppo.GAMMA**60 + 5.*ppo.GAMMA**80 - 1.)
    assert a["exit_bootstrap_advantage"] == pytest.approx(.1*ppo.GAMMA**60 + 2.*ppo.GAMMA**80 - 1.)
    assert b["raw_advantage"] == pytest.approx(-.8)
    assert b["exit_bootstrap_advantage"] == pytest.approx(-.8)
    # The deliberately pessimistic outbound advantages lower the batch
    # mean enough to flip this sign. Check the actual normalized signal.
    rows = first + second + third
    all_adv, _ = ppo._collection_targets(
        torch.tensor([r/100. for _,r,_ in rows]), torch.stack([s.value for s,_,_ in rows]),
        [dt for _,_,dt in rows], [False]*5+[True,False,True,True],
        [s.kind for s,_,_ in rows])
    expected = (all_adv-all_adv.mean()) / all_adv.std(unbiased=False)
    assert b["ppo_advantage"] == pytest.approx(expected[6].item())
    assert b["ppo_advantage"] > 0.
    assert 0. < a["probability"] < 1.
    json.dumps(stats, allow_nan=False)


def test_defaults_and_original_action_probabilities():
    model = ppo.ScorePolicy()
    state = np.linspace(-1, 1, 32, dtype=np.float32)
    for kind in KINDS:
        action, sample = ppo.decide(model, state, kind, explore=False)
        assert sample.kind == kind and sample.value == 0
        assert not sample.raw.requires_grad and not sample.logp.requires_grad
        if kind in KINDS[:3]:
            np.testing.assert_array_equal(action, np.zeros(3))
            assert action.dtype == np.float32
        else:
            assert action == 1 and isinstance(action, int)
        if kind == "fire":
            assert sample.logp.exp() == pytest.approx(torch.sigmoid(torch.tensor(2.2)).item())
        if kind == "leave":
            assert sample.logp.exp() == pytest.approx(torch.sigmoid(torch.tensor(.5)).item())
        if kind.endswith("retry"):
            assert sample.logp.exp() == pytest.approx(.2, abs=1e-5)
    torch.manual_seed(5)
    action, sample = ppo.decide(model, state, "return")
    state.fill(0)
    assert sample.state[0] == -1
    assert np.any(action) and np.all(np.abs(action) <= 1)
    np.testing.assert_allclose(action, sample.raw.tanh().numpy())
    dist = torch.distributions.Normal(torch.zeros(3), .22)
    torch.testing.assert_close(sample.logp, dist.log_prob(sample.raw).sum())


def test_one_rollout_across_heads_resets_only_at_field_boundaries():
    torch.manual_seed(11)
    m = ppo.ScorePolicy()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    samples = [ppo.decide(m, np.full(32, i / 7), kind)[1] for i,kind in enumerate(KINDS)]
    trips = [[(samples[0], 0., 10), (samples[1], 0., 0), (samples[2], 200., 100)],
             [], [(samples[3], 100., 1)], [(samples[4], -400., 5)],
             [(samples[5], 50., 2)], [(samples[6], -250., 2)]]
    stats = ppo.update(m, opt, trips, epochs=1)
    assert stats["samples"] == 7
    assert stats["counts"] == {k: 1 for k in KINDS}
    assert stats["mean_return"] == pytest.approx(
        (2*(.9985*.985)**10 + 2 + 2 + 1 - 4 + .5 - 2.5)/7, abs=2e-6)
    assert stats["ratio"] == pytest.approx(1., abs=1e-5)
    assert stats["clipped"] == 0 and stats["grad_norm"] > 0
    assert abs(stats["policy"]) < 1e-5  # whitened advantages
    assert all(d > 0 for d in stats["actor_delta"].values())
    assert torch.linalg.vector_norm(torch.cat([v.grad.flatten() for v in m.parameters()])) <= .801
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("kind", ["collect", "leave", "return_retry"])
def test_clipping_and_uninvolved_heads(kind):
    torch.manual_seed(8)
    m = ppo.ScorePolicy()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    _, sample = ppo.decide(m, np.ones(32), kind)
    sample = replace(sample, logp=sample.logp - math.log(2.))
    stats = ppo.update(m, opt, [[(sample, 100., 3)]], epochs=1)
    assert stats["ratio"] == pytest.approx(2., abs=1e-5)
    assert stats["clipped"] == 1
    assert stats["policy"] == pytest.approx(-1.2)
    assert all(v == 0 for k,v in stats["actor_delta"].items() if k != kind)


def test_reject_invalid_transitions_and_do_nothing_on_empty_batch():
    m = ppo.ScorePolicy()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    for state in (np.zeros((1,32)), np.full(32,np.inf), np.zeros(31)):
        with pytest.raises(ValueError):
            ppo.decide(m, state, "collect")
    with pytest.raises(ValueError):
        ppo.decide(m, np.zeros(32), "unknown")
    assert ppo.update(m, opt, [[], []])["samples"] == 0
    _, sample = ppo.decide(m, np.zeros(32), "pickup_retry")
    for r,t in [(0.,-1), (1.,.5), (float("nan"),4)]:
        with pytest.raises((ValueError, FloatingPointError)):
            ppo.update(m, opt, [[(sample,r,t)]])
    assert not opt.state


def test_successful_fire_choice_trains_even_on_singleton():
    model = ppo.ScorePolicy()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    action, sample = ppo.decide(model, np.zeros(32), "fire", explore=False)
    stats = ppo.update(model, opt, [[(sample, 400., 15)]])
    _, after = ppo.decide(model, np.zeros(32), "fire", explore=False)
    assert action == 1 and after.logp > sample.logp
    assert stats["actor_delta"]["fire"] > 0
    assert len(opt.state) > 0
    json.dumps(stats, allow_nan=False)
