"""A tilted chassis can request learned repositioning without leaving SCORE."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import overnight as run
from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def parked_trip():
    # Reproduce the 15-FUEL standstill on seed 827120104 at a settled home Y.
    state = np.zeros(32, np.float32)
    state[:3] = [-1.52 / 8, -5.61 / 8, 1.]
    state[8] = 15 / 8
    view = np.zeros((5, 160, 160), np.float32)
    calls = []
    c = NS(magazine=list(range(15)), shots_fired=0, tilt=7.6, solves=0)

    def solve(alliance):
        assert alliance == "blue"
        c.solves += 1
        return dict(valid=c.tilt <= FIRE_MAX_TILT_DEG, tilt_deg=c.tilt,
                    blocked_reason="on a ramp / chassis tilted - not a legal firing platform")

    c.solve_auto_aim = solve
    custody = NS(fresh_score=0, recycled_score=0, ever_scored=set(), launches=NS(airborne=set()))
    slot = NS(controller=c, cycle_v2=NS(phase=CyclePhase.SCORE), dumping=False,
              custody=custody, router=NS(scored={"blue": 0}), clock_s=15.,
              stage_d_first_inactive="blue")

    def actor(obs, kind):
        calls.append(kind)
        return {"return": np.array([-.08, .01, .03]),
                "escape": np.array([.5, -.3, .4]), "fire": 1}[kind], kind

    driver = run.Driver(slot, actor, 0, "random", False, 99, pace=run.COLLECTION)
    driver.handoffs = 1
    driver.handoff_x = float(state[0])
    driver.enter("return", 0)

    def step(tick):
        prior = c.solves
        cmd = driver.act(slot, state, view, tick, run.PARK.copy())
        assert c.solves - prior <= 1
        driver.path.append([tick, driver.phase, *list(state[:2]*8), len(c.magazine),
                            c.shots_fired, 0, *cmd])
        driver.motion.append(list(state[2:7]))
        return cmd

    for tick in range(5):
        step(tick)
    assert driver.phase == "shoot" and driver.returns == 1
    calls.clear()
    return driver, slot, calls, step


def test_tilt_hands_back_drive_and_low_effort_escape_until_stably_level():
    driver, slot, calls, step = parked_trip()
    # Tick 4 was the first blocked pose. The learned return actor normally
    # requests very little movement here, even while stranded on a ramp.
    for tick in range(5, 8):
        np.testing.assert_array_equal(step(tick), run.PARK)
    assert not calls
    for tick in range(8, 20):
        cmd = step(tick)
        np.testing.assert_allclose(cmd[:3], [-.08, .01, .03])
        np.testing.assert_array_equal(cmd[3:], run.PARK[3:])
    assert calls == ["return"] * 12
    np.testing.assert_allclose(step(20)[:3], [.5, -.3, .4])
    assert calls[-1] == "escape"
    assert driver.reparking and driver.phase == "shoot"

    # A brief level bounce cancels the escape. No fire, no stale escape,
    # no second home reward while waiting for a stable legal platform.
    slot.controller.tilt = 2.
    for tick in range(21, 25):
        np.testing.assert_array_equal(step(tick), run.PARK)
    slot.controller.tilt = 7.01
    np.testing.assert_allclose(step(25)[:3], [-.08, .01, .03])
    slot.controller.tilt = FIRE_MAX_TILT_DEG
    for tick in range(26, 30):
        np.testing.assert_array_equal(step(tick), run.PARK)
    assert step(30)[5] > 0 and calls.count("fire") == 1
    assert driver.returns == driver.handoffs == 1 and driver.cycles == 0
    assert driver.points.components["home"] == 2.
    events = [e for e in driver.events if e.get("kind") == "repark"]
    assert [e["active"] for e in events] == [True, False]
    assert events[0]["cause"] == "tilt"
    assert not driver.reparking


@pytest.mark.parametrize("blocked_by", ["dumping", "flight", "window", "phase", "launched"])
def test_interlocks_do_not_initiate_tilt_repositioning(blocked_by):
    driver, slot, calls, step = parked_trip()
    if blocked_by == "dumping":
        slot.dumping = True
    elif blocked_by == "flight":
        slot.custody.launches.airborne.add(4)
    elif blocked_by == "window":
        slot.clock_s = 40.
    elif blocked_by == "phase":
        slot.cycle_v2.phase = CyclePhase.RETURN
    else:
        slot.controller.shots_fired = 1
        slot.controller.magazine.pop()
    for tick in range(5, 25):
        np.testing.assert_array_equal(step(tick), run.PARK)
    assert not calls and not driver.reparking


@pytest.mark.parametrize("blocked_by", ["dumping", "flight", "phase"])
def test_live_interlock_cancels_a_held_escape(blocked_by):
    driver, slot, calls, step = parked_trip()
    for tick in range(5, 21):
        step(tick)
    assert calls[-1] == "escape"
    if blocked_by == "dumping":
        slot.dumping = True
    elif blocked_by == "flight":
        slot.custody.launches.airborne.add(4)
    else:
        slot.cycle_v2.phase = CyclePhase.RETURN
    np.testing.assert_array_equal(step(21), run.PARK)
    slot.dumping = False
    slot.custody.launches.airborne.clear()
    slot.cycle_v2.phase = CyclePhase.SCORE
    np.testing.assert_allclose(step(22)[:3], [-.08, .01, .03])
    assert calls[-1] == "return"


def test_active_tilt_recovery_can_settle_during_a_blackout_but_cannot_fire():
    driver, slot, calls, step = parked_trip()
    for tick in range(5, 9):
        step(tick)
    assert driver.reparking
    slot.clock_s = 40.
    for tick in range(9, 15):
        assert step(tick)[5] < 0
    assert driver.reparking
    slot.controller.tilt = 0.
    for tick in range(15, 20):
        np.testing.assert_array_equal(step(tick), run.PARK)
    assert not driver.reparking and "fire" not in calls
    slot.clock_s = 60.
    assert step(20)[5] > 0


def test_gate_does_not_fire_on_inconsistent_tilt_or_drive_on_range_alone():
    driver, slot, calls, step = parked_trip()
    slot.controller.solve_auto_aim = lambda _: dict(valid=True, tilt_deg=8.)
    assert not run.launch_allowed(slot)
    slot.controller.solve_auto_aim = lambda _: dict(valid=False, tilt_deg=0.,
                                                    blocked_reason="outside calibrated range")
    for tick in range(5, 20):
        np.testing.assert_array_equal(step(tick), run.PARK)
    assert not calls and not driver.reparking
