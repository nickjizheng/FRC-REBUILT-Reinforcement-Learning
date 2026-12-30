import math
import pytest
from frc_rebuilt.calibrated_controls import CalibratedRobotControl
from frc_rebuilt.compressed_shot import ShotProfile
from scripts.rl import wing_probe


@pytest.mark.parametrize("distance", [2.15, 2.34, 2.48, 2.55, 2.60, 3.39])
def test_near_pose_preserves_shooting_distance_on_both_sides(distance):
    for side in (1, -1):
        x, y, yaw = wing_probe.pose(distance, side)
        assert x * side > 0 and y == pytest.approx(-5.6249)
        assert math.hypot(x, y+3.6449) == pytest.approx(distance)
        assert math.degrees(math.atan2(y+3.6449, x)) == pytest.approx(yaw)
    with pytest.raises(ValueError):
        wing_probe.pose(2.0)


def test_corner_trim_uses_load_at_trigger_press_until_release():
    import numpy as np
    from frc_rebuilt.competition_robot import CompetitionRobotController
    c = CompetitionRobotController()
    x,y,_ = wing_probe.pose(4.8)
    c.chassis_pose = lambda: (np.array([x,y,0.]),np.array([1.,0.,0.,0.]))
    c.chassis_yaw = lambda: 0.
    c.chassis_velocity = lambda: (np.zeros(3),0.)
    p = ShotProfile(drum=1.,only_at_stop=True,min_long_load=12,
                    long_map=[[4.35,0.,0.],[4.7,.13,-.235],[5.,.13,-.235],[5.7,0.,0.]])

    def adjustment():
        c.compressed_shot = None
        before = c.solve_auto_aim('blue')['setpoint']
        c.compressed_shot = p
        after = c.solve_auto_aim('blue')['setpoint']
        return after.exit_speed_mps - before.exit_speed_mps

    c.pen_reserved = set(range(12))
    c._update_score_stream('blue')
    assert adjustment() == pytest.approx(.13)
    c.pen_reserved = {0,1,2}
    c._ticks_from_first_exit = 20
    c._update_score_stream('blue')
    assert adjustment() == pytest.approx(-.235)
    c._update_score_stream(None)
    assert adjustment() == 0.
    c._update_score_stream('blue')
    c._ticks_from_first_exit = 20
    assert adjustment() == 0.


@pytest.mark.parametrize("minimum", [-1, 4.5, True, 101])
def test_invalid_corner_load_threshold(minimum):
    with pytest.raises(ValueError):
        ShotProfile(min_long_load=minimum)


def test_sender_commands_count_permitted_motors_only():
    import numpy as np
    from frc_rebuilt.competition_robot import CompetitionRobotController
    from scripts.rl.train_team import start_sender_report
    from types import SimpleNamespace as NS
    c = CompetitionRobotController()
    c.compressed_shot = ShotProfile(drum=1.,guide=6.7,only_at_stop=True,min_long_load=12,
                                   long_map=[[3.,0.,0.],[3.4,-.1,0.],[3.65,-.1,0.],[3.85,0.,0.]])
    c.chassis_pose = lambda: (np.array([0.,-7.1949,0.]),np.array([1.,0.,0.,0.]))
    c.chassis_yaw = lambda: 0.
    c.chassis_velocity = lambda: (np.zeros(3),0.)
    c._command_rollers = lambda: None
    c.container_extension = 1.
    c.pen_reserved = set(range(42))
    c._update_score_stream('blue')
    slots = [NS(controller=c)]
    rows = start_sender_report(slots)
    solution = c.solve_auto_aim('blue')
    assert solution['valid']
    c.fire_setpoint(None,solution,0.,enable_feed=False)
    assert rows[0]['score_ticks']==0
    c.fire_setpoint(None,solution,.03)
    assert rows[0]['speed_adjusted_ticks']==1
    assert rows[0]['min_exit_change_mps']==pytest.approx(-.1)
    assert rows[0]['deck_override_ticks']==0
    c._ticks_from_first_exit = 20
    c.chassis_pose = lambda: (np.array([0.,-6.0449,0.]),np.array([1.,0.,0.,0.]))
    near=c.solve_auto_aim('blue')
    c.fire_setpoint(None,near,.1)
    c.fire_setpoint(None,dict(near,mode='ferry'),.2)
    assert rows[0]['deck_override_ticks']==1
    assert rows[0]['max_guide_mps']==6.7
    assert rows[0]['score_ticks']==2
    assert start_sender_report(slots)[0]['score_ticks']==0
    assert rows[0]['score_ticks']==2


def test_range_offsets_respect_original_feed_and_interpolate_the_two_rows():
    cal = CalibratedRobotControl()
    p = ShotProfile(only_at_stop=True, drum=1., guide=6.7,
                    long_map=[[3.,0.,0.],[3.6,-.1,0.],[4.8,-.4,-.2],[5.7,0.,0.]])
    for d, first, stream in [(2.25,0.,0.),(3.6,-.1,0.),(4.2,-.25,-.1),(4.8,-.4,-.2),(5.7,0.,0.)]:
        for sustained in (True,False):
            sp = cal.solve_contact_shot([0,0],[0,0],[d,0],sustained=sustained)
            out = p.target(sp,56,sustained)
            assert out.exit_speed_mps == pytest.approx(sp.exit_speed_mps+(stream if sustained else first))
            assert out.motor_target_rps == pytest.approx(sp.motor_target_rps*out.exit_speed_mps/sp.exit_speed_mps)
            assert out.pitch_deg == sp.pitch_deg and out.clamped == sp.clamped
            if d>3:
                assert out.guide_mps == sp.guide_mps
                assert p.floor(56,sustained,out.pitch_deg) is None
            elif sustained:
                assert out.guide_mps == 6.7


@pytest.mark.parametrize('nodes', [[[3.,0.,0.],[2.,0.,0.]],[[3.,0.,0.],[3.,-.1,0.]],
                                   [[3.,math.nan,0.]],[[3.,0.]],[[4.,-1.2,0.]],[[2.2,-.1,0.]]])
def test_reject_bad_nodes(nodes):
    with pytest.raises(ValueError):
        ShotProfile(long_map=nodes)


def test_slow_floor_only_during_first_far_rows():
    p = ShotProfile(far_floor=[1.8,3.8,5.8], packed=5.2, start_bed=3., bed=6.5)
    assert p.floor(58,False,67.) == 1.8
    assert p.floor(58,True,67.) == pytest.approx(3.8)
    assert p.floor(40,True,67.) == pytest.approx(4.8)
    assert p.floor(8,True,67.) == pytest.approx(5.8)
    assert p.floor(58,True,71.) == pytest.approx(5.2)
    with pytest.raises(ValueError):
        ShotProfile(far_floor=[1.,8.,1.])


def test_fixture_ranges_and_score_windows():
    for r in [3.55,3.9,4.4,4.85]:
        x,y,h = wing_probe.pose(r)
        assert math.hypot(x,y+3.6449)==pytest.approx(r)
        assert 2.6<x<3.3 and -7.5<y<-5.4
        assert h == pytest.approx(math.degrees(math.atan2(y+3.6449,x)))
    with pytest.raises(ValueError):
        wing_probe.pose(5.4)
    x,y,h = wing_probe.pose(4.8, -1)
    assert (x,y,h) == pytest.approx((-3.1,wing_probe.pose(4.8)[1],-180.-wing_probe.pose(4.8)[2]))
    with pytest.raises(ValueError):
        wing_probe.pose(4.8, 0)
    rows = [dict(shots=n,hub=g,time_s=i/30,range_m=3.6) for i,(n,g) in enumerate(
        [(0,0),(2,0),(2,0),(3,1),(3,2)])]
    m=wing_probe.metrics(rows,3)
    assert m['shots']==3 and m['goals']==2 and m['rate']==pytest.approx(30.)
    with pytest.raises(ValueError):
        wing_probe.metrics(rows,2)
    with pytest.raises(ValueError):
        wing_probe.metrics(rows[:1],3)


def test_hood_stop_retains_fast_profile_even_if_motion_changes_effective_range():
    from dataclasses import replace
    cal = CalibratedRobotControl()
    p = ShotProfile(drum=1.,guide=6.7,only_at_stop=True,
                    long_map=[[3.,0.,0.],[3.6,-.1,-.03],[4.,0.,0.]])
    sp = cal.solve_contact_shot([0,0],[0,0],[3.25,0],sustained=True)
    close = replace(sp,pitch_deg=71.)
    out = p.target(close,40,True)
    assert out.exit_speed_mps == close.exit_speed_mps
    assert out.guide_mps == 6.7
    assert out.motor_target_rps == close.motor_target_rps
