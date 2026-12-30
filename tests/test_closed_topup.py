"""Inactive HUB pickup must leave the original loaded SCORE trip intact."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.custody import LaunchLedger
from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.shift_timing import CHANNELS
from frc_rebuilt.rl.team_receive import TeamRadio
from scripts.rl.overnight import Driver, PARK


def setup_shooter(*, first="blue", allow=True):
    def actor(x, kind):
        return int(kind == "fire" or kind == "home" and allow), kind

    actor.strategy = actor.piles = actor.anticipate = True
    c = NS(magazine=list(range(15)), shots_fired=0, _feed=False,
           chassis_pose=lambda: (None, (1., 0., 0., 0.)),
           solve_auto_aim=lambda side: dict(valid=True))
    slot = NS(controller=c, dumping=False, stage_d_first_inactive=first,
              cycle_v2=NS(phase=CyclePhase.SCORE, qualified_ids={2, 4}),
              custody=NS(fresh_score=0, recycled_score=0, ever_scored=set(),
                         launches=LaunchLedger()), router=NS(scored={"blue": 0}))
    d = Driver(slot, actor, 0, "official", False, 99, pace=COLLECTION)
    d.enter("shoot", 292)
    d.points.eligible = {2, 4}
    d.handoffs = d.returns = 1
    d.topup_peers = [(1.7, -5.65), (0., -1.)]
    s = np.zeros(30, np.float32)
    s[:4] = [-1.6 / 8, -5.7 / 8, 0., 1.]
    # The actual fused-camera decoder sees a yellow patch 1.3 m forward.
    image = np.zeros((5, 160, 160), np.float32)
    image[4] = 1
    image[:, 52:55, 76:79] = np.array([.92, .8, .17, .13, 1.])[:, None, None]

    def step(tick):
        slot.clock_s = tick / 10
        s[8] = len(c.magazine) / 8
        return d.act(slot, s, image, tick, PARK)
    return d, slot, s, image, step


def test_optional_sweep_keeps_trip_and_requires_a_verified_goal():
    d, slot, s, image, step = setup_shooter()
    np.testing.assert_array_equal(step(340), PARK)
    d.closed_topup = True
    cmd = step(341)
    assert cmd[0] > 0 and cmd[3] == 1 and max(cmd[5:]) < 0
    assert d.tape.last == "home"
    decision = next(e for e in d.events if e.get("kind") == "home")
    timing = dict(zip(CHANNELS, decision["timing"]))
    assert timing["open"] == 0 and timing["wait"] > .7 and timing["patch"] > 0
    assert timing["sweep_slack"] > 0
    slot.controller.magazine.append(24)
    s[0] = -.35 / 8
    np.testing.assert_array_equal(step(353), PARK)
    assert d.phase == "shoot" and d.starts == 292 and d.handoffs == d.returns == 1
    assert slot.cycle_v2.phase is CyclePhase.SCORE
    assert slot.cycle_v2.qualified_ids == d.points.eligible == {2, 4}
    assert d.points.goals == d.points.components["pickup"] == d.points.components["home"] == 0
    assert d.shift_stats.home_ids == {24}
    assert step(550)[5] == 1
    slot.controller.shots_fired = 1
    slot.controller.magazine.remove(24)
    step(551)
    assert d.points.goals == 0
    slot.custody.fresh_score = slot.router.scored["blue"] = 1
    slot.match_scored_this_step = {24}
    step(563)
    assert d.points.goals == 1 and d.shift_stats.home_scores == {24}


def test_rejection_leaves_robot_parked_without_resampling_every_tick():
    d, slot, s, image, step = setup_shooter(allow=False)
    d.closed_topup = True
    for tick in range(340, 350):
        np.testing.assert_array_equal(step(tick), PARK)
    assert [e["action"] for e in d.events if e.get("kind") == "home"] == [0]


@pytest.mark.parametrize("first,opens", [("blue", 550), ("blue", 1050),
                                         ("red", 800), ("red", 1300)])
def test_timeout_brakes_before_either_shift_and_keeps_fire_gate(first, opens):
    d, slot, s, image, step = setup_shooter(first=first)
    d.closed_topup = True
    assert step(opens - 70)[3] == 1
    for tick in range(opens - 30, opens):
        np.testing.assert_array_equal(step(tick), PARK)
    assert step(opens)[5] > 0


@pytest.mark.parametrize("hazard", ["dump", "feed", "flight", "full", "bump", "peer",
                                   "no_peers", "tilt", "phase", "repark"])
def test_unsafe_state_cancels_in_progress_pickup_and_releases_claim(hazard):
    d, slot, s, image, step = setup_shooter()
    d.closed_topup = True
    d.shift.team_radio = TeamRadio()
    assert step(340)[3] == 1
    assert d.index in d.shift.team_radio.claims
    if hazard == "dump":
        slot.dumping = True
    elif hazard == "feed":
        slot.controller._feed = True
    elif hazard == "flight":
        slot.custody.launches.airborne.add(84)
    elif hazard == "full":
        slot.controller.magazine = list(range(64))
    elif hazard == "bump":
        s[1] = -4.8 / 8
        d.launches = -1  # Already shot, suppress normal prelaunch repark.
    elif hazard == "peer":
        d.topup_peers[0] = (-.20, -5.7)
    elif hazard == "no_peers":
        del d.topup_peers
    elif hazard == "tilt":
        slot.controller.chassis_pose = lambda: (None, (.98, .20, 0., 0.))
    elif hazard == "phase":
        slot.cycle_v2.phase = CyclePhase.LEAVE
    elif hazard == "repark":
        d.reparking = True
    np.testing.assert_array_equal(step(341), PARK)
    assert d.index not in d.shift.team_radio.claims


def test_no_blind_sweep_or_use_of_assessment_grace():
    d, slot, s, image, step = setup_shooter()
    d.closed_topup = True
    np.testing.assert_array_equal(step(320), PARK)
    image[4] = 0
    d.shift.bank = ((-1.5, -6.5), 27, 333)
    np.testing.assert_array_equal(step(340), PARK)
    image[4] = 1
    assert step(365)[3] == 1
    assert step(402)[3] < 0
    assert step(1590)[3] < 0
