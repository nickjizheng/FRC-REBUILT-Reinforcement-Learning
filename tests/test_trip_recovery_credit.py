"""CPU-only checks for opt-in recovery credit in the full-match V5 trainer."""
import copy
import json

import pytest
import torch

from frc_rebuilt.rl import score_ppo as ppo
from scripts.rl import overnight


def credit(kinds, amounts, values, dt, ends):
    rewards = torch.tensor(amounts, dtype=torch.float32)
    values = torch.tensor(values, dtype=torch.float32)
    raw, returns = ppo._collection_targets(rewards, values, dt, ends, kinds)
    centered = (raw - raw.mean()) / raw.std(unbiased=False).clamp_min(1.e-6)
    return ppo._trip_recovery_credit(
        rewards, values, dt, ends, kinds, raw, centered, returns)


def test_recovery_bootstraps_only_at_next_recovery_on_sim_clock():
    # These two recovery samples have 19 ticks between them, including a
    # concurrent return sample. Its arbitrary critic must have no influence.
    for intervening_value in (99., -99.):
        raw, scaled, target, weights, stats = credit(
            ["escape", "return", "return", "escape", "fire"],
            [-.01, -.02, .03, -.04, 2.], [1., intervening_value, 55., .75, 23.],
            [15, 0, 4, 12, 1], [False]*4+[True])
        last = -.04 + 2.*ppo.GAMMA**12
        first = (-.01 + ppo.GAMMA**15*.01
                 + ppo.GAMMA**19*(.75 + ppo.LAMBDA**19*(last-.75)))
        assert target[[0, 3]].tolist() == pytest.approx([first, last])
        assert raw[[0, 3]].tolist() == pytest.approx([first-1., last-.75])
        assert torch.equal(scaled[[0, 3]].sign(), raw[[0, 3]].sign())
        assert weights.tolist() == [.5, 1., 1., .5, 1.]
        assert stats["trips"] == 1 and stats["samples"] == 2


def test_last_recovery_uses_remaining_match_even_across_departures_but_not_fields():
    raw, scaled, target, weights, stats = credit(
        ["escape", "outbound", "leave", "escape", "escape", "escape"],
        [1., 2., 3., 4., 5., 100.], [2., 4., 7., 50., 99., 0.],
        [15, 5, 0, 15, 3, 1], [False]*4+[True, True])
    expected = 1. + 2.*ppo.GAMMA**15 + 7.*ppo.GAMMA**20 + 5.*ppo.GAMMA**35
    assert target[[0, 4, 5]].tolist() == pytest.approx([expected, 5., 100.])
    assert weights.tolist() == [1., 1., 1., .5, .5, 1.]
    assert stats["trips"] == 3
    assert scaled[4] < 0 < scaled[5]
    assert raw[4] == -94.


def test_weak_negative_recovery_is_not_flipped_by_unrelated_losses():
    m = ppo.CollectionScorePolicy()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    x = torch.zeros(32)
    escape = ppo.decide(m, x, "escape")[1]
    other = ppo.decide(m, x, "return")[1]
    trajectories = [[(escape, -1., 15)], [(other, -500., 1)]]
    stats = ppo.update(m, opt, trajectories, epochs=1, recovery_credit="trip_v1")
    assert stats["motion_credit"][0]["escape"]["ppo_mean"] == pytest.approx(-.01)
    assert stats["motion_credit"][1]["return"]["ppo_mean"] == pytest.approx(-1.)
    assert stats["recovery_credit"]["legacy_positive"] == 1
    assert stats["recovery_credit"]["positive"] == 0
    assert stats["policy"] == pytest.approx(.505)
    assert stats["actor_delta"]["escape"] > 0
    json.dumps(stats, allow_nan=False)


def test_equal_weight_per_trip_in_grouped_ppo_actor_critic_and_entropy():
    model = ppo.CollectionScorePolicy()
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    def sample(kind):
        return ppo.decide(model, torch.zeros(32), kind)[1]

    def entropy(kind):
        return model.distribution(torch.zeros(32), kind)[0].entropy().item()

    # Two escapes, one at the same instant as a return. The other field has
    # a single escape. Both trips should have weight one despite head grouping.
    a, b, c = (sample("escape") for _ in range(3))
    r = sample("return")
    expected_ent = (entropy("escape")*2 + entropy("return")) / 4
    stats = ppo.update(model, opt, [[(a, 0., 0), (r, 0., 0), (b, 100., 1)],
                                    [(c, -100., 1)]], epochs=1, recovery_credit="trip_v1")
    # Recovery policy terms cancel. The centered return term is 1/sqrt(3).
    assert stats["policy"] == pytest.approx(-1./(4.*3.**.5), abs=1.e-5)
    assert stats["value"] == pytest.approx(.5*3/4)
    assert stats["entropy"] == pytest.approx(expected_ent)
    assert stats["recovery_credit"]["trips"] == 2


def test_recovery_losses_follow_map_chunks_and_optimizer_order(monkeypatch):
    torch.manual_seed(138)
    model = ppo.CollectionScorePolicy()
    model.enable_navigation()
    frame = torch.zeros(5, 160, 160).numpy()
    frame[4] = 1.
    rows = []
    for i, kind in enumerate(("escape", "return", "escape", "escape", "fire", "escape")):
        image = frame if kind != "fire" else None
        _, sample = ppo.decide(model, torch.zeros(32), kind, surround=image)
        rows.append((sample, i*51.-80., 15))

    def loss(chunk):
        monkeypatch.setattr(ppo, "MAP_BATCH", chunk)
        net = copy.deepcopy(model)
        opt = torch.optim.Adam(net.parameters())
        stats = ppo.update(net, opt, [rows[:5], rows[5:]], epochs=1,
                           recovery_credit="trip_v1")
        assert stats["recovery_credit"]["lengths"] == [3, 1]
        return stats, net.navigation.heads["escape"].weight.grad

    a, ga = loss(2)
    b, gb = loss(64)
    for key in ("policy", "value", "entropy", "grad_norm"):
        assert a[key] == pytest.approx(b[key], rel=1.e-5, abs=1.e-6)
    torch.testing.assert_close(ga, gb, rtol=1.e-4, atol=2.e-6)


def test_reject_unknown_or_incompatible_mode_before_update():
    policy = ppo.CollectionScorePolicy()
    with pytest.raises(ValueError, match="V5"):
        ppo.update(policy, None, [], recovery_credit="other")
    with pytest.raises(ValueError, match="V5"):
        ppo.update(ppo.RecoveryScorePolicy(), None, [], recovery_credit="trip_v1")


def test_no_recovery_preserves_legacy_optimization_exactly():
    model = ppo.CollectionScorePolicy()
    rows = [(ppo.decide(model, torch.ones(32), k)[1], r, 4)
            for k, r in (("return", -2.), ("leave", .1), ("fire", 100.))]
    other = copy.deepcopy(model)
    expected = ppo.update(model, torch.optim.Adam(model.parameters()), [rows], epochs=2)
    actual = ppo.update(other, torch.optim.Adam(other.parameters()), [rows], epochs=2,
                        recovery_credit="trip_v1")
    assert actual.pop("recovery_credit")["samples"] == 0
    assert actual == expected
    for left, right in zip(model.parameters(), other.parameters(), strict=True):
        assert torch.equal(left, right)


def test_mode_must_be_explicit_and_survive_restarts(tmp_path):
    assert overnight.recovery_credit_mode(tmp_path, []) is None
    path = tmp_path/"recovery_credit.txt"
    path.write_text("bad", encoding="utf8")
    with pytest.raises(ValueError):
        overnight.recovery_credit_mode(tmp_path, [])
    path.write_text("trip_v1\n", encoding="utf8")
    assert overnight.recovery_credit_mode(tmp_path, []) == "trip_v1"
    history = [{"ppo": {"recovery_credit": {"mode": "trip_v1"}}}, {"kind":"control"}]
    assert overnight.recovery_credit_mode(tmp_path, history) == "trip_v1"
    path.unlink()
    with pytest.raises(ValueError):
        overnight.recovery_credit_mode(tmp_path, history)
