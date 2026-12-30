"""Synthetic post-step events for a single shared-FUEL match."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_credit import TeamCredit


def _slot(*, launch=(), land=(), hold=(), score=(), x=1., y=-5.6, pending=(), old=()):
    return NS(match_ferry_fired_this_step=set(launch), match_ferry_landed_this_step=set(land),
              match_scored_this_step=list(score), controller=NS(
                  chassis_pose=lambda: ((x,y,0),None), magazine=list(hold)),
              custody=NS(ever_scored=set(old).union(score)), router=NS(pending=set(pending)))


@pytest.mark.parametrize("size,sender,receiver", [(2,0,1), (3,2,0)])
def test_credit_on_verified_pickup_and_then_legal_score(size,sender,receiver):
    tracker = TeamCredit(size)
    def step(a=None, b=None):
        slots = [_slot() for _ in range(size)]
        slots[sender], slots[receiver] = a or _slot(), b or _slot()
        credit = tracker.observe(slots)
        assert credit.shape == (size,) and credit.dtype == np.float32
        return credit

    both = np.zeros(size, np.float32)
    both[[sender,receiver]]=1
    assert not step(_slot(hold=[2,3,4]), _slot(hold=[99])).any()
    assert not step(_slot(launch=[2,3,4])).any()
    assert not step(_slot(land=[2,3])).any()
    np.testing.assert_allclose(step(b=_slot(hold=[2,3,4,5])), .2*both)
    assert not step(b=_slot(hold=[2,3,4,5])).any()
    assert not step().any()  # muzzle to sensor
    np.testing.assert_allclose(step(b=_slot(score=[2,3,4,5,3],pending=[2,3])), both)
    assert not step(b=_slot(score=[2,3,4,5])).any()
    stats=tracker.report()
    assert [stats[k] for k in ("passes","landings","cross_pickups","conversions")] == [3,2,2,2]
    assert stats["per_robot"][sender]["assists"] == stats["per_robot"][receiver]["conversions"] == 2
    assert stats["per_robot"][sender]["cross_passes"] == stats["per_robot"][receiver]["cross_pickups"] == 2
    stats["per_robot"][sender]["passes"]=42
    assert tracker.report()["passes"]==3
    json.dumps(stats,allow_nan=False)


def test_score_and_release_after_chute_never_reuse_identity():
    tracker = TeamCredit(2)
    assert not tracker.observe([_slot(score=[1],pending=[1,2]),_slot()]).any()
    assert not tracker.observe([_slot(launch=[1,2,3],old=[3]),_slot()]).any()
    assert not tracker.observe([_slot(land=[1,2,3]),_slot(hold=[1,2,3])]).any()
    assert not tracker.observe([_slot(),_slot(score=[1,2,3])]).any()
    assert tracker.report()["passes"]==tracker.report()["conversions"]==0


def test_miss_self_recovery_wrong_side_and_conflicting_claims():
    tracker = TeamCredit(3)
    tracker.observe([_slot(launch=range(1,8)), _slot(launch=[6]), _slot()])
    assert not tracker.observe([_slot(land=[1,2,3,4,5,6]),_slot(land=[5]),_slot(land=[7])]).any()
    assert not tracker.observe([_slot(hold=[1]),_slot(hold=[2,3],y=-2.),
                                _slot(hold=[3,4],x=6.)]).any()
    assert not tracker.observe([_slot(), _slot(), _slot(hold=range(1,8))]).any()
    assert not tracker.observe([_slot(), _slot(), _slot(score=range(1,8))]).any()
    assert tracker.report()["cross_pickups"]==tracker.report()["conversions"]==0


def test_only_original_teammate_after_clean_continuous_custody():
    tracker = TeamCredit(3)
    tracker.observe([_slot(launch=range(5)), _slot(), _slot()])
    np.testing.assert_allclose(tracker.observe([_slot(land=range(5)), _slot(hold=range(5)), _slot()]),
                               [.5,.5,0])
    tracker.observe([_slot(), _slot(launch=[0]), _slot()])
    # 0 re-passed, 1 spilled and recaptured, 2 handed to a third robot,
    # 3 claimed by both receivers, 4 legitimately scored by the receiver.
    assert not tracker.observe([_slot(), _slot(land=[0],hold=[1]),_slot(hold=[0,2])]).any()
    np.testing.assert_allclose(tracker.observe([
        _slot(), _slot(score=[1,3,4]), _slot(score=[0,2,3])]), [.5,.5,0])
    stats=tracker.report()
    assert stats["passes"]==stats["landings"]==stats["cross_pickups"]==5
    assert stats["conversions"]==1


def test_alliance_size_is_stable():
    with pytest.raises(ValueError):
        TeamCredit(1)
    with pytest.raises(ValueError):
        TeamCredit(2).observe([_slot()])
