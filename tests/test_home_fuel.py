"""Home sweeps use a sensed FUEL patch and odometry only."""
import math

import numpy as np
import pytest

from frc_rebuilt.rl.home_fuel import HomeTarget, home_drive, home_target


def pose(x=-1.6, y=-5.7, yaw=0., angular_rate=0.):
    return np.array((x / 8, y / 8, math.sin(yaw), math.cos(yaw), 0., 0., angular_rate / 6))


def frame(*patches):
    image = np.zeros((5, 160, 160), np.float32)
    image[4] = 1
    for forward, left in patches:
        # Three-by-three visible yellow samples inside one 20 cm pile tile.
        i, j = (4 * round((3.9 - metres) / .2) for metres in (forward, left))
        image[:, i:i + 3, j:j + 3] = np.array([.92, .80, .17, .13, 1.])[:, None, None]
    return image


def test_rotate_observation_into_field_and_steer_with_new_pose():
    s = pose(yaw=-math.pi / 2)
    image = frame((1.3, .3))
    original = image.copy()
    t = home_target(s, image)
    assert (t.x, t.y, t.mass) == pytest.approx((-1.3, -7., 9 / 8))
    assert t.distance == pytest.approx(math.hypot(1.3, .3))
    assert t.turn == pytest.approx(math.atan2(.3, 1.3))
    np.testing.assert_array_equal(image, original)
    vx, vy, turn = home_drive(s, t)
    assert vx > 0 and vy < 0 and turn > 0
    # Once the target goes under the intake, do not need to see it again.
    assert home_target(s, frame()) is None
    assert home_drive(pose(-1.3, -6.4, -math.pi / 2), t)[2] == pytest.approx(0, abs=1e-5)
    assert home_drive(pose(-1.3, -6.75, -math.pi / 2), t) is None


def test_refuse_hidden_onboard_and_obstructed_targets():
    assert home_target(pose(), frame((.3, .1))) is None
    image = frame((1.9, .1))
    image[4] = 0
    assert home_target(pose(), image) is None
    image[4] = 1
    image[3, 59:63, 68:88] = .8
    assert home_target(pose(), image) is None
    assert home_drive(pose(), None) is None


def test_screen_home_boundary_and_tower_along_entire_path():
    assert home_target(pose(yaw=math.pi / 2), frame((2.1, .1))) is None
    assert home_target(pose(-1.8, -6.9), frame((3.7, .1))) is None
    assert home_target(pose(-1.8, -5.5), frame((3.7, .1))) is not None
    assert home_target(pose(-1.6, -3.8), frame((.7, .1))) is None
    # A previously valid target cannot justify continuing after a knockback.
    t = home_target(pose(), frame((1.3, .3)))
    assert home_drive(pose(-1.6, -4.6), t) is None
    assert home_drive(pose(-3.6, -5.3), t) is None


def test_keep_lip_reach_at_depot_without_driving_bumper_into_wall():
    s = pose(yaw=-math.pi / 2)
    t = home_target(s, frame((2.3, -.1)))
    assert t.y == pytest.approx(-8.)
    assert home_drive(s, t)[1] < 0
    assert home_drive(pose(-1.7, -7.50, -math.pi / 2), t) is None
    assert home_target(s, frame((3.3, -.1))) is None


def test_choose_visible_cluster_and_turn_intake_before_translating():
    s = pose(x=0.)
    t = home_target(s, frame((.9, .1), (-1.5, .1), (-1.7, .1), (-1.9, .1)))
    assert t.x < 0 and t.mass == pytest.approx(27 / 8)
    vx, vy, turn = home_drive(s, t)
    assert vx == vy == 0 and 0 < turn <= 1
    aligned = pose(x=0., yaw=t.turn)
    vx, vy, turn = home_drive(aligned, t)
    assert -.61 < vx < 0 < vy and abs(turn) < 1e-6


def test_no_motion_on_invalid_estimate():
    t = HomeTarget(-1., -5.7, 2., .6, 0.)
    for bad in (pose(yaw=math.nan), pose(x=math.inf), pose(angular_rate=math.nan), np.zeros(7)):
        assert home_target(bad, frame((1.3, .3))) is None
        assert home_drive(bad, t) is None
    assert home_drive(pose(), HomeTarget(math.nan, -5.7, 2., .6, 0.)) is None
