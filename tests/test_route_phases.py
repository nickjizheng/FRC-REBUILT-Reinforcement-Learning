"""Re-drive only the recorded commands. The real cycle ledger owns crossings."""
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2Config, CycleV2State
from scripts.rl.route_phases import sync


def field():
    cycle = CycleV2State(CycleV2Config(sustained_collection=True))
    cycle.reset([0], position=-4., phase=CyclePhase.LEAVE)
    c = SimpleNamespace(magazine=[0], y=-5.55, speed=0., yaw_rate=0.,
                        aim=dict(valid=True, tilt_deg=0.))
    c.chassis_pose = lambda: ([1.52, c.y, 0.], None)
    c.chassis_velocity = lambda: ([c.speed, 0., 0.], c.yaw_rate)
    c.solve_auto_aim = lambda alliance: c.aim
    slot = SimpleNamespace(controller=c, cycle_v2=cycle, dumping=False, clock_s=12.,
                           stage_d_first_inactive=None)
    return slot, c, cycle


def drive(slot, t, phase, prev="shoot", press=False):
    cmd = np.array([.12, -.23, .34, 1., 1., 1. if press else -1., -1.], dtype=np.float32)
    saved = cmd.copy()
    assert sync(slot, phase, prev, cmd, t) is None
    np.testing.assert_array_equal(cmd[:5], saved[:5])
    assert cmd[6] == -1
    return cmd[5] > 0


def test_crossing_qualification_and_first_legal_press():
    slot, c, cycle = field()
    assert not drive(slot, 0, "exit", None, True)
    assert not drive(slot, 1, "collect", "exit", True)
    assert cycle.phase is CyclePhase.LEAVE
    cycle.update(c.magazine, (), -1., 0)
    assert not drive(slot, 2, "return", "collect")
    assert cycle.phase is CyclePhase.COLLECT  # preloads alone cannot return
    c.magazine.append(1)
    cycle.update(c.magazine, (), -1., 0)
    c.y = -1.
    assert not drive(slot, 3, "return", "return", True)
    assert cycle.phase is CyclePhase.RETURN
    assert not drive(slot, 4, "shoot", "return", True)
    assert cycle.phase is CyclePhase.RETURN
    c.y = -5.55
    cycle.update(c.magazine, (), c.y, 0)
    assert cycle.phase is CyclePhase.SCORE
    for t in range(5, 9):
        assert not drive(slot, t, "shoot")
    assert drive(slot, 9, "shoot")
    assert not drive(slot, 10, "shoot")
    assert c.magazine == [0, 1] and cycle.qualified_ids == {1}
    assert cycle.cycles_attempted == cycle.last_score == 0


def parked():
    slot, c, cycle = field()
    c.magazine.append(1)
    cycle.reset(c.magazine, c.y, phase=CyclePhase.SCORE, qualified_ids=[1])
    for t in range(4):
        assert not drive(slot, t, "return", "collect" if t == 0 else "return")
    return slot, c, cycle


def test_return_with_qualified_fuel_at_trench_edge():
    slot,c,cycle=field()
    cycle.update(c.magazine, (), -1., 0)
    c.magazine.append(1)
    cycle.update(c.magazine, (), -1., 0)
    cycle.update(c.magazine, (), -3.25, 0)
    assert cycle.region.name=="HOME"
    assert not drive(slot, 1, "return", "collect")
    assert cycle.phase is CyclePhase.RETURN


def test_press_on_first_settled_tick_and_delayed_click_during_previous_dump():
    slot, c, cycle = parked()
    assert drive(slot, 4, "shoot", "return", True)
    slot.dumping = True
    assert not drive(slot, 5, "shoot", press=True)
    assert not drive(slot, 6, "shoot")
    slot.dumping = False
    assert drive(slot, 7, "shoot")
    for t in range(8, 16):
        assert not drive(slot, t, "shoot")
    assert cycle.phase is CyclePhase.SCORE and c.magazine == [0, 1]


@pytest.mark.parametrize("key,value", [("speed", .21), ("yaw_rate", .24), ("y", -4.5)])
def test_delayed_settle_uses_actual_velocity_and_position(key, value):
    slot, c, _ = parked()
    old = getattr(c, key)
    setattr(c, key, value)
    assert not drive(slot, 4, "shoot", "return", True)
    setattr(c, key, old)
    for t in range(5, 9):
        assert not drive(slot, t, "shoot")
    assert drive(slot, 9, "shoot")


def test_aim_and_blackout_preserve_eligibility_without_stale_trigger():
    slot, c, cycle = parked()
    c.aim = dict(valid=False)
    assert not drive(slot, 4, "shoot", "return", True)
    c.aim = dict(valid=True, tilt_deg=75.)
    assert not drive(slot, 5, "shoot")
    c.aim = dict(valid=True)
    assert drive(slot, 6, "shoot")
    slot.clock_s, slot.stage_d_first_inactive = 43., "blue"
    assert not drive(slot, 7, "shoot", press=True)
    slot.clock_s = 65.
    assert not drive(slot, 8, "shoot")
    c.magazine.clear()
    assert not drive(slot, 9, "shoot", press=True)
    assert not drive(slot, 10, "exit", press=True)
    assert cycle.phase is CyclePhase.LEAVE


def test_pending_click_dies_on_departure_and_active_dump_is_never_interrupted():
    slot, c, cycle = parked()
    slot.dumping = True
    assert not drive(slot, 4, "shoot", "return", True)
    assert not drive(slot, 5, "exit", "shoot", True)
    assert slot.dumping and cycle.phase is CyclePhase.SCORE
    slot.dumping = False
    assert not drive(slot, 6, "exit", "exit")
    assert cycle.phase is CyclePhase.LEAVE
    assert c.magazine == [0, 1] and cycle.qualified_ids == {1}
    assert cycle.cycles_attempted == cycle.last_score == 0
    assert not drive(slot, 7, "collect", "exit", True)
