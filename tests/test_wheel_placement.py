"""The fixed CAD mesh and driven wheel colliders must use the same frame."""
import math

import numpy as np
import pytest

from frc_rebuilt import competition_robot as robot
from frc_rebuilt.swerve import MODULE_POSITIONS, WHEEL_RADIUS_M


def test_module_anchors_match_independent_static_tire_mesh_and_steer_clearance():
    with np.load(robot.SPLIT_CAD_ASSETS["static"], allow_pickle=False) as cad:
        pts = cad["vertices"]
        low = pts[pts[:, 2] < .015]
    scoop = next(r for r in robot.ROLLERS if r.name == "scoop")
    for name, (mx, my) in MODULE_POSITIONS.items():
        # Split at the chassis midpoint, independent of the new wheel positions.
        subset = low[((low[:, 0] - robot.BUMPER_CENTER_X_M)*mx > 0) & (low[:, 1]*my > 0)]
        assert len(subset) >= 32
        mid = .5 * (subset.min(0) + subset.max(0))
        x, y, z = robot.cad_module_center(name)
        np.testing.assert_allclose([x, y], mid[:2], atol=.005)
        assert z == pytest.approx(WHEEL_RADIUS_M)
        assert (x-robot.BUMPER_CENTER_X_M, y) == pytest.approx((mx, my))
        swept = math.hypot(WHEEL_RADIUS_M, .045/2)
        assert abs(x-robot.BUMPER_CENTER_X_M) + swept < robot.BUMPER_OUTER_HALF_M - robot.BUMPER_DEPTH_M
        assert math.hypot(x-scoop.x, z-scoop.z) > swept+scoop.radius


def test_frozen_rollout_and_new_template_are_distinct():
    from scripts.rl.train_spatial import TEMPLATE
    from scripts.rl.export_env_template import OUT
    assert TEMPLATE.name == "env_template_contact.usd"
    assert OUT.resolve() != TEMPLATE.resolve()
    assert robot.PHYSICS_CONTRACT == "rebuilt-2026-roller-v6"
    assert robot.CAD_WHEEL_PHYSICS_CONTRACT != robot.PHYSICS_CONTRACT


def test_chassis_load_is_supported_by_both_axles_under_braking():
    # Static chassis alone, 0.5 g longitudinal deceleration. The shifted v7
    # wheels left just 2.6% on the rear axle, before adding a loaded intake.
    x, y, z = robot.CHASSIS_COM_M
    rear_fraction = (.134225 - x - .5*z) / .55245
    front_fraction = (x + .418225 - .5*z) / .55245
    assert min(front_fraction, rear_fraction) >= .25
    assert abs(y) < .01 and .15 <= z <= .21


def test_low_guard_intercepts_floor_fuel_on_all_four_faces_with_pitch_margin():
    # At 2 degrees about the opposite axle the far edge rises almost 25 mm.
    # Leave a few mm of vertical face below the ball equator even then.
    bounds = [(np.array(c) - h, np.array(c) + h) for h, c in robot.underbody_rails()]
    for axis in (0, 1):
        for side in (-1, 1):
            for along in np.linspace(-.424, .424, 87):
                xy = np.array([-.142, 0.])
                xy[axis] += side * .424
                xy[1-axis] += along
                assert any(np.all(a[:2] <= xy) and np.all(xy <= b[:2])
                           and a[2] <= .045 and b[2] >= .065-1e-6 for a,b in bounds)


def test_rails_stay_in_bumper_shadow_and_outside_swerve_and_pickup():
    sweep = math.hypot(.0510032, .0225)
    for half, center in robot.underbody_rails():
        lo, hi = np.array(center) - half, np.array(center) + half
        assert lo[2] >= .030 and hi[2] <= .065001
        assert -.572001 <= lo[0] and hi[0] <= .288001
        assert -.430001 <= lo[1] and hi[1] <= .430001
        for module in MODULE_POSITIONS:
            p = np.array(robot.cad_module_center(module))[:2]
            assert np.linalg.norm(p - np.clip(p, lo[:2], hi[:2])) > sweep + .004
        assert .326 - hi[0] > .030 + .004


def test_deploy_motor_yields_before_it_can_jack_the_chassis_on_the_scoop():
    # Quasistatic, vertical resistance on the inner pickup roller. At the
    # deployed stop its 155 mm moment arm is the shortest in the low row.
    # Reserve at least half the empty front axle load for contact transients.
    c = robot.CompetitionRobotController()
    kp, kd, limit = c.fold_drive
    assert 0 < limit / .155 < .25 * 52 * 9.81
    assert 0 < kp * math.radians(3) <= limit
    assert 0 < kd * math.radians(60) <= limit
    old = robot.CompetitionRobotController(guarded=False)
    assert old.fold_drive == (500., 50., 180.)
