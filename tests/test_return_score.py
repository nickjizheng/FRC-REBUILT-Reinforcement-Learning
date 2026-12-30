from types import SimpleNamespace

import numpy as np
import pytest

from scripts.rl.return_pilot import ReturnTrip
from scripts.rl.return_score import FlightCredit, enter_return, shot_action, features, apply_correction
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def test_score_only_once_on_verified_new_handoff_ids_and_with_flight_delay():
    credit = FlightCredit({8, 9, 10}, {0, 1, 2}, start_tick=100)
    assert credit.observe(101, set()) == 0
    assert credit.observe(105, {1, 9, 50}) == pytest.approx(.995 ** 5)
    assert credit.observe(106, {1, 9, 50}) == 0
    assert credit.observe(127, {1, 9, 10, 50}) == pytest.approx(.995 ** 27)
    assert credit.paid == {9, 10} and credit.preload_scores == {1}
    assert not credit.finished(128, remaining=0, in_flight=True)
    assert not credit.finished(140, remaining=0, in_flight=False)
    assert credit.finished(149, remaining=0, in_flight=False)
    assert not credit.finished(151, remaining=4, in_flight=False)
    assert credit.finished(220, remaining=4, in_flight=True)


def test_enter_return_only_from_an_actual_loaded_collection():
    from unittest.mock import Mock
    phase = SimpleNamespace(phase=CyclePhase.COLLECT, latched=True,
                            qualified_ids=set(range(20)), _set_phase=Mock())
    with pytest.raises(ValueError):
        enter_return(phase, set(range(8)), set(range(8)))
    new = enter_return(phase, set(range(20)), set(range(8)))
    assert new == set(range(8, 20))
    phase._set_phase.assert_called_once_with(CyclePhase.RETURN)


def test_trigger_requires_measurement_and_score_phase_and_active_hub():
    from unittest.mock import Mock
    c = SimpleNamespace(magazine={10}, solve_auto_aim=Mock(return_value={"valid":True, "aligned":False}))
    slot = SimpleNamespace(controller=c, clock_s=12., stage_d_first_inactive=None,
                           cycle_v2=SimpleNamespace(phase=CyclePhase.SCORE))
    assert shot_action(slot, crossed=False)[5] < 0
    np.testing.assert_equal(shot_action(slot, crossed=True), [0,0,0,-1,1,1,-1])
    slot.cycle_v2.phase = CyclePhase.RETURN
    assert shot_action(slot, crossed=True)[5] < 0
    slot.cycle_v2.phase = CyclePhase.SCORE
    slot.clock_s, slot.stage_d_first_inactive = 44., "blue"
    assert shot_action(slot, crossed=True)[5] < 0
    slot.clock_s = 12.
    c.solve_auto_aim.return_value = {"valid":False}
    assert shot_action(slot, crossed=True)[5] < 0


def test_no_shooting_via_ppo_and_no_privileged_ball_ids_in_state():
    s = np.zeros(30, dtype=np.float32)
    s[:4] = [.25, 0, 1, 0]
    s[8] = 50/8
    a = ReturnTrip(4., 2., {1,2}, {1})
    b = ReturnTrip(4., 2., {32,88}, {32,88})
    base = a.drive(s)
    f = features(a, s, base, 5.)
    assert f.shape == (16,) and np.isfinite(f).all()
    np.testing.assert_equal(f, features(b, s, base, 5.))
    cmd = apply_correction(base, np.array([.15,-.15,.15]))
    np.testing.assert_equal(cmd[3:], [-1,1,-1,-1])
    assert abs(cmd[:3]).max() <= 1


def test_arrival_latches_across_aim_rotation_and_counts_delayed_scores():
    from scripts.rl.return_score import Attempt
    from unittest.mock import Mock
    c = SimpleNamespace(magazine=set(range(50)), shots_fired=0,
                        solve_auto_aim=Mock(return_value={"valid":True}),
                        chassis_pose=lambda: (np.array([1.52, -5.3, 0.01]), None))
    cycle = SimpleNamespace(phase=CyclePhase.SCORE)
    slot = SimpleNamespace(controller=c, clock_s=12., stage_d_first_inactive=None,
                           cycle_v2=cycle, custody=SimpleNamespace(ever_scored=set(),
                             launches=SimpleNamespace(airborne=set())),
                           router=SimpleNamespace(scored={"blue":0}))
    a = Attempt(0, "official", set(range(8)))
    a.trip = ReturnTrip(4., 1.6, c.magazine, set(range(8,50)))
    a.trip.entered = a.trip.exited = True
    a.trip.peak_z = .11
    a.trip.settled = 4
    a.previous_distance = .2
    a.rows.append((object(), 0.))
    p = np.zeros(30)
    p[:4] = [1.52/8, -5.3/8, 1., 0.]
    assert a.act(slot, p, 120, None, False)[5] == 1
    c.magazine.clear()
    p[6] = .4
    c.shots_fired = 50
    slot.custody.launches.airborne = {8, 10}
    assert a.act(slot, p, 124, None, False)[5] < 0
    assert a.result is None
    slot.custody.launches.airborne.clear()
    slot.custody.ever_scored.update([1,8,10])
    slot.router.scored["blue"] = 3
    a.act(slot, p, 130, None, False)
    a.act(slot, p, 140, None, False)
    assert a.result["retained_new"] == 42 and a.result["scored_new"] == 2
    assert a.result["scored_preloads"] == 1 and a.result["verified"] == 3
    assert a.result["crossed"] and a.rows[0][1] == pytest.approx(1 + .15*.2 - .005 + 2 * .995**10)


def test_summary_keeps_empty_trips_in_denominator():
    from scripts.rl.return_score import summarize
    runs = [dict(handoff=True, crossed=True, shots=50, verified=40, scored_new=34,
                 scored_preloads=6, return_success=True),
            dict(handoff=False, crossed=False, shots=0, verified=0, scored_new=0,
                 scored_preloads=0, return_success=False)]
    summary = summarize(runs)
    assert summary["trials"] == 2 and summary["mean_scored_new"] == 17
    assert summary["scored_new"] == 34 and summary["verified"] == 40
    assert summary["crossed"] == 1
