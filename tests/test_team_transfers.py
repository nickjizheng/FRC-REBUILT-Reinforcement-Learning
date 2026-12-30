"""CPU pass histories with the same 10 Hz release, custody and score signals as TeamEnv."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.custody import LaunchLedger
from frc_rebuilt.rl.team_credit import TeamCredit
from frc_rebuilt.rl.team_transfers import TransferLedger


def _slot(*, release=(), flight=(), land=(), hold=(), shot=(), score=(),
          pending=(), old=(), x=1., y=-5.6):
    flying = set(flight) | (set(release) - set(land))
    launches = LaunchLedger(airborne=flying | set(shot), ferry=flying)
    return NS(match_ferry_fired_this_step=set(release), match_ferry_landed_this_step=set(land),
              match_scored_this_step=list(score), router=NS(pending=dict.fromkeys(pending)),
              controller=NS(chassis_pose=lambda: ((x, y, 0), None), magazine=list(hold)),
              custody=NS(ever_scored=set(old) | set(score), launches=launches))


def _step(ledger, *slots):
    reward = ledger.observe([s or _slot() for s in slots])
    assert reward.shape == (len(slots),) and reward.dtype == np.float32
    return reward


def test_all_45_passes_count_including_42_previously_scored_ids():
    ledger, fresh = TransferLedger(3), TeamCredit(3)
    for slots in (
        [_slot(score=range(42), pending=range(42)), _slot(), _slot()],
        [_slot(old=range(42)), _slot(), _slot(hold=range(45))],
        [_slot(old=range(42)), _slot(), _slot(release=range(45))],
        [_slot(old=range(42)), _slot(), _slot(land=range(45))],
    ):
        assert not ledger.observe(slots).any()
        assert not fresh.observe(slots).any()
    assert fresh.report()["passes"] == fresh.report()["landings"] == 3
    report = ledger.report()
    assert report["passes"] == report["landings"] == 45
    assert report["recycled_passes"] == 42
    assert report["conversions"] == report["cross_pickups"] == 0
    assert report["per_robot"][2]["passes"] == 45
    json.dumps(report, allow_nan=False)


def test_recycled_id_requires_a_new_chain_and_cannot_farm_pickups():
    ledger = TransferLedger(2)
    for i in range(2):
        assert not _step(ledger, _slot(release=[1]), None).any()
        assert not _step(ledger, _slot(flight=[1]), None).any()
        np.testing.assert_allclose(_step(ledger, _slot(land=[1]), _slot(hold=[1])),
                                   [.1, .1] if not i else [0., 0.])
        assert not _step(ledger, None, _slot(hold=[1])).any()
        assert not _step(ledger, None, _slot(shot=[1])).any()
        np.testing.assert_allclose(_step(ledger, None, _slot(score=[1, 1], pending=[1])), [.5, .5])
        assert not _step(ledger, None, _slot(score=[1])).any()
        assert not _step(ledger, None, _slot(hold=[1])).any()
        assert not _step(ledger, None, _slot(score=[1])).any()
    report = ledger.report()
    assert report["passes"] == report["landings"] == report["cross_pickups"] == 2
    assert report["recycled_passes"] == report["paid_pickups"] == 1
    assert report["conversions"] == report["paid_conversions"] == 2
    assert report["per_robot"][0]["assists"] == report["per_robot"][1]["conversions"] == 2


def test_most_recent_sender_owns_conversion_even_if_prior_pickup_was_paid():
    ledger = TransferLedger(3)
    np.testing.assert_allclose(_step(ledger, _slot(release=[1], land=[1]), _slot(hold=[1]), None),
                               [.1, .1, 0])
    assert not _step(ledger, None, _slot(release=[1]), None).any()
    assert not _step(ledger, None, _slot(land=[1]), _slot(hold=[1])).any()
    np.testing.assert_allclose(_step(ledger, None, None, _slot(score=[1])), [0, .5, .5])
    report = ledger.report()
    assert [r["assists"] for r in report["per_robot"]] == [0, 1, 0]
    assert [r["cross_passes"] for r in report["per_robot"]] == [1, 1, 0]
    assert [v["conversions"] for v in report["volleys"]] == [0, 1]
    assert report["paid_pickups"] == 1


def test_pending_closes_pass_but_a_later_release_of_that_id_is_eligible():
    ledger = TransferLedger(2)
    _step(ledger, _slot(release=[1]), None)
    _step(ledger, None, _slot(pending=[1]))
    assert not _step(ledger, _slot(land=[1]), _slot(hold=[1])).any()
    assert not _step(ledger, None, _slot(score=[1])).any()
    _step(ledger, _slot(release=[1], land=[1]), None)
    np.testing.assert_allclose(_step(ledger, None, _slot(hold=[1])), [.1, .1])
    _step(ledger, _slot(pending=[1]), None)
    assert not _step(ledger, None, _slot(score=[1])).any()
    assert ledger.report()["conversions"] == 0


def test_conflicting_or_pending_evidence_cannot_credit_either_lifecycle():
    ledger = TransferLedger(3)
    _step(ledger, _slot(release=[1, 2], land=[1, 2]), _slot(hold=[1, 2]), None)
    # A new launch and a score of that same ball, two legal claimants for
    # another, and a third ID still queued in the inactive chute.
    assert not _step(ledger, _slot(release=[3], pending=[3]),
                     _slot(release=[1], score=[1, 2]), _slot(score=[2])).any()
    assert not _step(ledger, _slot(land=[3]), _slot(land=[1]), _slot(hold=[1, 3])).any()
    assert not _step(ledger, None, None, _slot(score=[1, 3])).any()
    report = ledger.report()
    assert report["passes"] == report["rejected_releases"] == 2
    assert report["cross_pickups"] == 2 and report["conversions"] == 0


@pytest.mark.parametrize("interruption", ["spill", "regrab", "wrong_owner", "other_shot",
                                           "missed_shot", "wrong_scorer", "held_score"])
def test_discontinuous_custody_cannot_become_an_assist(interruption):
    ledger = TransferLedger(3)
    _step(ledger, _slot(release=[3], land=[3]), _slot(hold=[3]), None)
    if interruption in ("regrab", "missed_shot"):
        _step(ledger, None, _slot(shot=[3]), None)
    row = dict(spill=(None, None), regrab=(_slot(hold=[3]), None),
               wrong_owner=(None, _slot(hold=[3])), other_shot=(None, _slot(shot=[3])),
               missed_shot=(None, None), wrong_scorer=(None, _slot(score=[3])),
               held_score=(_slot(hold=[3], score=[3]), None))[interruption]
    assert not _step(ledger, None, *row).any()
    assert not _step(ledger, None, _slot(score=[3]), None).any()
    assert ledger.report()["conversions"] == 0


def test_self_pickup_wrong_side_air_catch_and_conflicts_end_the_chain():
    ledger = TransferLedger(3)
    _step(ledger, _slot(release=range(1, 9)), _slot(release=[6]), None)
    # 1 self, 2 wrong end, 3 in flight, 4 simultaneous owners,
    # 5 wrong landing ID owner, 6 conflicting release, 7 floor miss, 8 out of bounds.
    assert not _step(ledger, _slot(land=[1, 2, 4, 6, 8], hold=[1], flight=[3]),
                     _slot(hold=[2, 3, 4], y=-2.), _slot(hold=[4, 8], land=[5], x=6.)).any()
    assert not _step(ledger, _slot(land=[7]), None, _slot(hold=range(1, 9))).any()
    assert not _step(ledger, None, None, _slot(score=range(1, 9))).any()
    report = ledger.report()
    assert report["cross_pickups"] == report["conversions"] == 0
    assert report["rejected_releases"] == 2


def test_volley_totals_follow_late_outcomes_and_snapshots_are_independent():
    ledger = TransferLedger(2)
    _step(ledger, _slot(release=[1], land=[1]), None)
    _step(ledger, None, None)
    _step(ledger, _slot(release=[2], land=[2]), None)
    first = ledger.report()
    first["per_robot"][0]["passes"] = first["volleys"][0]["passes"] = 999
    for _ in range(10):
        _step(ledger, None, None)
    _step(ledger, _slot(release=[3], land=[3]), None)
    np.testing.assert_allclose(_step(ledger, None, _slot(hold=[1, 2, 3])), [.3, .3])
    np.testing.assert_allclose(_step(ledger, None, _slot(score=[1, 2])), [1., 1.])
    report = ledger.report()
    assert report["per_robot"][0]["passes"] == 3
    assert [(v["sender"], v["start_step"], v["end_step"], v["passes"],
             v["cross_pickups"], v["conversions"]) for v in report["volleys"]] == [
                 (0, 1, 3, 2, 2, 2), (0, 14, 14, 1, 1, 0)]
    assert first["volleys"][0]["conversions"] == 0


def test_invalid_alliance():
    with pytest.raises(ValueError):
        TransferLedger(4)
    with pytest.raises(ValueError):
        TransferLedger(2).observe([_slot()])


def test_two_passes_and_legal_scores_via_real_launch_ledger_and_hub(monkeypatch):
    # Reuse the CPU body/actuator fixture, keeping the actual sensor, three
    # controller samples per decision, shared chute and TeamEnv score checks.
    from test_team_env import _advance, _make_env

    env = _make_env(monkeypatch, 3)
    sender, _, receiver = env.slots
    router = sender.router
    ledger = TransferLedger(3)
    fresh = TeamCredit(3)

    def step():
        assert not _advance(env)[2].any()
        fresh.observe(env.slots)
        return ledger.observe(env.slots)

    def release(slot, mode):
        slot.controller.magazine.remove(1)
        slot.controller.update.side_effect = [
            {"fired_indices": [1], "fired_modes": [mode]},
            *[{"fired_indices": [], "fired_modes": []}] * 2,
        ]
        assert not step().any()
        slot.controller.update.side_effect = None

    for cycle in range(2):
        sender.controller.magazine.append(1)
        assert not step().any()
        router.view.pos[1] = [1., -1., 1.]
        release(sender, "ferry")
        router.view.pos[1] = [1., -5., .076]
        assert not step().any()
        receiver.controller.magazine.append(1)
        np.testing.assert_allclose(step(), [.1, 0, .1] if not cycle else [0., 0., 0.])
        router.view.pos[1] = [0., -3.6449, 1.9]
        release(receiver, "score")
        router.view.pos[1, 2] = 1.4
        np.testing.assert_allclose(step(), [.5, 0., .5])
        assert receiver.match_scored_this_step == [1]
        for _ in range(100):
            if not router.pending:
                break
            assert not step().any()
        assert not router.pending
    report = ledger.report()
    assert report["passes"] == sender.ferry_fires == report["landings"] == 2
    assert report["conversions"] == report["cross_pickups"] == router.scored["blue"] == 2
    assert report["recycled_passes"] == report["paid_pickups"] == fresh.report()["conversions"] == 1
