import math
import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController
from frc_rebuilt.rollers import ROLLERS, motor_targets
from frc_rebuilt.compressed_shot import ShotProfile


def speeds(feed, guide, bed, reverse=False):
    targets, _ = motor_targets(intake=False, feed=feed, exit_mps=6., pitch_deg=71.,
                               guide_mps=guide, bed_override_mps=bed,
                               score_feed=True, clear_bridge=reverse)
    return {r.name: targets[r.joint]*r.radius for r in ROLLERS}


def test_independent_feeder_does_not_backdrive_at_the_guide_threshold():
    for guide in (5.9, 6.249, 6.251, 6.7):
        run = speeds(True, guide, 5.5)
        assert run['bed_1'] == pytest.approx(-5.5)
        assert run['guide_1'] == pytest.approx(-guide)
        assert speeds(False, guide, 5.5)['bed_1'] == 0.
        assert speeds(True, guide, 5.5, True)['bed_1'] > 0.


def test_deck_ramps_by_load_without_overriding_aim():
    p = ShotProfile(drum=.95, guide=6.55, packed=4.5, bed=6.3)
    assert p.floor(70, True) == pytest.approx(4.5)
    assert p.floor(40, True) == pytest.approx(5.4)
    assert p.floor(25, True) == pytest.approx(6.3)
    assert p.floor(70, False) < p.floor(70, True)
    c = CompetitionRobotController()
    c.chassis_pose = lambda: (np.array([1.52, -5.74, .01]),np.array([1.,0.,0.,0.]))
    c.chassis_yaw = lambda: 0.
    c.chassis_velocity = lambda: (np.zeros(3),0.)
    c._score_hub = "blue"
    c._ticks_from_first_exit = 20
    assert c.compressed_shot is None
    original = c.solve_auto_aim("blue")["setpoint"]
    c.compressed_shot = p
    sp = c.solve_auto_aim("blue")["setpoint"]
    assert sp.guide_mps == 6.55
    assert sp.exit_speed_mps == pytest.approx(.95*original.exit_speed_mps)
    assert sp.motor_target_rps == pytest.approx(.95*original.motor_target_rps)
    assert sp.chassis_yaw_rad == original.chassis_yaw_rad
    assert sp.pitch_deg == original.pitch_deg
    assert not c._feed


@pytest.mark.parametrize('kwargs',[{'guide':math.nan},{'packed':-1.},{'drum':1.3},{'bed':float("inf")}])
def test_refuse_invalid_profile(kwargs):
    with pytest.raises(ValueError):
        ShotProfile(**kwargs)


def test_far_speed_trim_does_not_push_near_shots_long():
    from frc_rebuilt.calibrated_controls import CalibratedRobotControl
    ctrl = CalibratedRobotControl()
    p = ShotProfile(drum=.955, wing_trim=.055)
    for distance,scale in [(2.24,.955),(2.6,.955),(3.10,.9825),(3.5,1.01),(4.5,1.01)]:
        sp = ctrl.solve_contact_shot(np.zeros(2), np.zeros(2), np.array([distance,0.]), sustained=True)
        assert p.target(sp,72,True).exit_speed_mps == pytest.approx(sp.exit_speed_mps*scale)


def test_range_hood_correction_is_bounded():
    from frc_rebuilt.calibrated_controls import CalibratedRobotControl
    p = ShotProfile(hood_trim=5.)
    ctrl = CalibratedRobotControl()
    for distance in [2.2,3.55,4.3,5.7]:
        s = ctrl.solve_contact_shot(np.zeros(2), np.zeros(2), [distance,0], sustained=True)
        assert p.target(s,64,True).pitch_deg == pytest.approx(min(71.,s.pitch_deg+5.))


def test_tunnel_speed_blends_with_range_without_disturbing_near_burst():
    from frc_rebuilt.calibrated_controls import CalibratedRobotControl
    ctrl = CalibratedRobotControl()
    p = ShotProfile(guide=6.8, start_guide=5.7, far_guide=7.8, far_start_guide=6.5)
    for distance,first,stream in [(2.3,5.7,6.8),(3.1,6.1,7.3),(3.5,6.5,7.8),(4.2,6.5,7.8)]:
        s = ctrl.solve_contact_shot(np.zeros(2), np.zeros(2), [distance,0])
        assert p.target(s,64,False).guide_mps == pytest.approx(first)
        assert p.target(s,64,True).guide_mps == pytest.approx(stream)
    with pytest.raises(ValueError):
        ShotProfile(far_guide=8.1)
    with pytest.raises(ValueError):
        ShotProfile(far_start_guide=float('nan'))


def test_stop_only_profile_preserves_whole_far_calibration():
    from frc_rebuilt.calibrated_controls import CalibratedRobotControl
    ctrl = CalibratedRobotControl()
    p = ShotProfile(drum=1., guide=6.7, only_at_stop=True)
    for distance in (2.2, 3.1, 3.55, 4.2):
        for sustained in (False, True):
            sp = ctrl.solve_contact_shot(np.zeros(2), np.zeros(2), [distance,0], sustained=sustained)
            output = p.target(sp, 60, sustained)
            if distance > 3.:
                assert output is sp
                assert p.floor(60, sustained, sp.pitch_deg) is None
            else:
                assert output.guide_mps == (6.7 if sustained else 5.)
                assert p.floor(60, sustained, sp.pitch_deg) == (p.packed if sustained else p.start_bed)
    with pytest.raises(ValueError):
        ShotProfile(only_at_stop="no")
    with pytest.raises(ValueError):
        ShotProfile(only_at_stop=True, hood_trim=-1.)
