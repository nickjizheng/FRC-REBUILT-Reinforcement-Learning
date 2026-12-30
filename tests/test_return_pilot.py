import math
import numpy as np
import pytest

from scripts.rl.return_pilot import ReturnTrip, request_return, results


def state(x, y, held=50, yaw=math.pi / 2, speed=0):
    p = np.zeros(30)
    p[:6] = [x / 8, y / 8, math.sin(yaw), math.cos(yaw), 0, speed / 4]
    p[8] = held / 8
    return p


def test_real_load_required_before_handoff():
    assert not request_return(state(3, -3.8), 1.)
    assert not request_return(state(3, 0, 8), 19.)
    assert not request_return(state(3, 0, 49), 4.)
    assert request_return(state(3, 0, 50), 4.)
    assert request_return(state(3, 0, 23), 15.)


@pytest.mark.parametrize("side", [-1, 1])
def test_return_keeps_storage_extended_and_waits_for_alignment(side):
    r = ReturnTrip(4., side * 3., set(range(50)), set(range(8, 50)))
    a = r.drive(state(side * 3., -2.0))
    assert side * a[0] < 0 and a[1] >= 0 and list(a[3:]) == [-1, 1, -1, -1]
    assert r.drive(state(side * 1.52, -2., yaw=-1.4))[1] >= 0
    assert r.drive(state(side * 1.52, -2.))[1] < -.45
    assert r.drive(state(side * 1.5, -3.55))[1] < -.45
    np.testing.assert_equal(r.drive(state(side * 1.5, -5.15))[:3], [0, 0, 0])


def test_credit_needs_physical_over_bump_exit_and_original_ball_ids():
    r = ReturnTrip(4., 2., set(range(50)), set(range(8, 50)))
    r.measure(state(1.52, -3.10), .005)
    assert not r.crossed
    r.measure(state(1.52, -3.6), .12)
    r.measure(state(1.52, -4.35), .005)
    r.measure(state(1.52, -5.1, speed=-1.4), 0.)
    assert not r.crossed
    for _ in range(6):
        r.measure(state(1.52, -5.1), 0.)
    assert r.crossed
    out = r.report(set(range(5, 55)), 10.)
    assert out["retained"] == 45 and out["retained_new"] == 42 and out["success"]
    assert not r.report(set(range(40, 90)), 10.)["success"]
    mix = results([out, dict(success=False, crossed=False, handed_off=False)])
    assert mix["trials"] == 2 and mix["successes"] == 1 and mix["handoffs"] == 1
    assert mix["zero_loss_crossings"] == 0


def test_cannot_credit_a_teleport_or_crossing_in_another_lane():
    r = ReturnTrip(5., 1., set(range(40)), set(range(8, 40)))
    r.measure(state(-1.52, -3.6), .12)
    for _ in range(8):
        r.measure(state(1.52, -5.1), 0.)
    assert not r.crossed


@pytest.mark.parametrize("break_path", [(1.52, -2.85), (2.48, -3.88)])
def test_must_cross_same_bump_after_crest(break_path):
    r = ReturnTrip(5., 1., set(range(40)), set(range(8, 40)))
    r.measure(state(1.52, -3.1), .01)
    r.measure(state(1.52, -3.6), .12)
    r.measure(state(*break_path), .02)
    r.measure(state(1.52, -4.4), .01)
    for _ in range(8):
        r.measure(state(1.52, -5.1), 0.)
    assert not r.crossed


def test_optional_exit_alignment_only_constrains_driving_during_leave():
    from scripts.rl.return_pilot import align_exit
    from frc_rebuilt.rl.policy_v2 import PolicyPhase
    states = np.stack([state(3.36, -3.88), state(3.31, -3.31, yaw=1.35),
                       state(3.3, -1.96)])
    states[:2, 22 + int(PolicyPhase.LEAVE)] = 1.
    states[2, 22 + int(PolicyPhase.COLLECT)] = 1.
    actions = np.tile([-.2, .7, .38, -1., 1., -1., -1.], (3, 1))
    before = actions.copy()
    align_exit(states, actions)
    np.testing.assert_allclose(actions[0, :3], [0., .8, 0.], atol=.005)
    assert actions[1, 0] > 0 and actions[1, 2] > 0
    np.testing.assert_array_equal(actions[:, 3:], before[:, 3:])
    np.testing.assert_array_equal(actions[2], before[2])
