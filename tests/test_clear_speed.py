"""Clear-speed bounds and policy-to-controller integration without launching Isaac."""
import json
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController, DRIVER_SPEED_RATE
from frc_rebuilt.rl.clear_speed import ClearSpeed
from frc_rebuilt.rl.spec import decode_policy_actions
from frc_rebuilt.rl.team_tempo import Metrics, Traffic
from frc_rebuilt.swerve import MAX_WHEEL_SPEED_MPS


BASE = MAX_WHEEL_SPEED_MPS * DRIVER_SPEED_RATE


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for key in ("FULL_SPEED", "SPEED_FILE", "SPEED_RAMP", "SPEED_SCALE"):
        monkeypatch.delenv("FRC_POLICY_" + key, raising=False)


def setup(phase="collect"):
    p = np.zeros((3, 30), np.float32)
    p[:, 3] = 1
    p[1:, :2] = np.asarray([[-3., 3.], [-3., -5.]])/8
    c = NS(_feed=False, chassis_pose=lambda: (None, (1., 0., 0., 0.)),
           _driver_field_velocity=np.zeros(2), magazine=set())
    d = NS(phase=phase, retry=0, escape_until=0, clearance_start=None,
           shift=NS(target=None, blocked=False))
    ctrl = [c, NS(), NS()]
    slots = [NS(controller=control, dumping=False) for control in ctrl]
    drivers = [d, NS(phase="shoot"), NS(phase="shoot")]
    cmd = np.zeros((3, 7), np.float32)
    cmd[0] = [1, 0, 0, 1, 1, -1, -1]
    if phase != "collect":
        cmd[0, :4] = (0., 1. if phase=="exit" else -1., 0., -1.)
        p[0, :2] = [1.52/8, (-5.32 if phase=="exit" else -1.2)/8]
    blocked = np.array([False, True, True])

    def run(level=2, scale=None):
        speed = ClearSpeed(level)
        traffic = Traffic(p, horizon=1.25)
        Metrics().step(traffic, drivers, slots, cmd, blocked, ~blocked, 1., agile=True)
        if scale is not None:
            c.keyboard_translation_scale=scale
        old = c.keyboard_translation_scale
        before = cmd.copy()
        speed.apply(slots, drivers, {"proprio":p}, cmd, 310, traffic, blocked)
        np.testing.assert_array_equal(cmd, before)
        assert all(peer.keyboard_translation_scale == .7 for peer in ctrl[1:])
        json.dumps(speed.report(), allow_nan=False)
        return old, c.keyboard_translation_scale, speed.report()
    return run, p, c, d, slots[0], cmd, blocked


@pytest.mark.parametrize("phase", ["collect", "return", "exit"])
@pytest.mark.parametrize("level,nominal", [(1,3.54),(2,3.85)])
def test_full_stick_in_clear_lane(phase, level, nominal):
    run, p, c, d, s, cmd, blocked = setup(phase)
    old, scale, report = run(level)
    assert old == 1. and scale*BASE == pytest.approx(nominal)
    assert report[phase+"_robot_s"] == report["boost_robot_s"] == .1


@pytest.mark.parametrize("level,nominal", [(1,3.54),(2,3.85)])
def test_diagonal_cannot_exceed_nominal(level, nominal):
    run, p, c, d, s, cmd, blocked = setup()
    cmd[0, :2] = 1., 1.
    _, scale, report = run(level, scale=1.)
    assert scale*BASE*math.sqrt(2.) == pytest.approx(nominal)
    assert report["boost_robot_s"] == 0 and report["cap_robot_s"] == .1


@pytest.mark.parametrize("case", ["phase","tilt","turn","spinning","blocked","target","retry","escape",
    "clearance","dump","feed","shoot","pass","intake","retract","backwards","reverse","brake",
    "wheel_brake","sideways","far","near","peer","crossing","opposing","limit","small"])
def test_no_boost_on_interlock_or_risk(case):
    run, p, c, d, s, cmd, blocked = setup()
    if case=="phase": d.phase="shoot"
    if case=="tilt": c.chassis_pose=lambda:(None,(.97,.2,0.,0.))
    if case=="turn": cmd[0,2]=.49
    if case=="spinning": p[0,6]=.4
    if case=="blocked": blocked[0]=True
    if case=="target": d.shift.target=(1,1)
    if case=="retry": d.retry=1
    if case=="escape": d.escape_until=320
    if case=="clearance": d.clearance_start=300
    if case=="dump": s.dumping=True
    if case=="feed": c._feed=True
    if case=="shoot": cmd[0,5]=1.
    if case=="pass": cmd[0,6]=1.
    if case=="intake": cmd[0,3]=-1.
    if case=="retract": cmd[0,4]=-1.
    if case=="backwards": p[0,3]=-1.
    if case=="reverse": p[0,4]=-.2
    if case=="brake": cmd[0,0]=.6; p[0,4]=.65
    if case=="wheel_brake": cmd[0,0]=.6; c._driver_field_velocity[0]=2.4
    if case=="sideways": p[0,5]=.4
    if case=="far": p[0,:4]=[0.,1.5/8.,1.,0.];cmd[0,:2]=[0.,1.]
    if case=="near": p[0,0]=2.55/8.
    if case=="peer": p[1,:2]=[1.88/8.,0.]
    if case=="crossing": p[1,:2]=[2.1/8.,2.2/8.]; p[1,5]=-.75
    if case=="opposing": p[1,:2]=[2.8/8.,0.]; cmd[1,0]=-1.
    if case=="small": cmd[0,0]=.26
    old, new, report = run(scale=.70 if case=="limit" else 1.)
    assert old == new and report["boost_robot_s"] == 0


@pytest.mark.parametrize("case", ["hub","post","home","wrong_direction","open_intake","braking"])
def test_return_constraints(case):
    run, p, c, d, s, cmd, blocked = setup("return")
    if case=="hub": p[0,0]=.4/8
    if case=="post": p[0,0]=2.45/8
    if case=="home": p[0,1]=-4.6/8
    if case=="wrong_direction": cmd[0,1]=.8
    if case=="open_intake": cmd[0,3]=1.
    if case=="braking": p[0,1]=-3.98/8; p[0,5]=-.76
    old, new, _ = run(scale=1.)
    assert old == new


def test_nominal_reaches_controller_without_changing_slew_or_yaw():
    from frc_rebuilt.rl import vec_env
    assert vec_env._policy_speed_scale() is None and not vec_env._POLICY_FULL_SPEED
    run, p, c, d, s, cmd, blocked = setup()
    old, new, _ = run()
    a = decode_policy_actions(cmd).driver[0]
    c.chassis_yaw = lambda: 0.
    c._driver_omega = 0.
    result = []
    c.drive_swerve = lambda *v: result.append(v)
    for _ in range(50):
        CompetitionRobotController.drive(c, a[0], a[2], strafe=a[1],
            keyboard_scale=not vec_env._POLICY_FULL_SPEED, speed_scale=vec_env._policy_speed_scale())
    assert result[0] == pytest.approx((2.8/30.,0.,0.))
    assert result[-1] == pytest.approx((3.85,0.,0.))


@pytest.mark.parametrize("level", [0,True,False,-1,3,1.1,None])
def test_invalid_level(level):
    with pytest.raises(ValueError):
        ClearSpeed(level)


@pytest.mark.parametrize("key", ["FULL_SPEED","SPEED_FILE","SPEED_RAMP","SPEED_SCALE"])
def test_conflicting_policy_override(monkeypatch,key):
    monkeypatch.setenv("FRC_POLICY_"+key, "1")
    with pytest.raises(ValueError):
        ClearSpeed(1)
