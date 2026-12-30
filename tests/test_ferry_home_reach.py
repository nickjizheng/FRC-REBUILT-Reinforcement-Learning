"""Optional HOME reception of an observed wall-side patch."""
import math

import numpy as np
import pytest

from frc_rebuilt.rl import home_fuel as hf
from frc_rebuilt.rollers import ROLLERS
from frc_rebuilt.rules import FUEL_RADIUS_M


def pose(x, y, heading=0., vx=0., vy=0.):
    return np.array((x/8, y/8, math.sin(heading), math.cos(heading), vx/4, vy/4, 0.))


def frame(forward, left):
    image = np.zeros((5, 160, 160), np.float32)
    image[4] = 1.
    row, col = (4*round((3.9-v)/.2) for v in (forward, left))
    image[:, row:row+3, col:col+3] = np.array([.92, .80, .17, .13, 1.])[:, None, None]
    return image


@pytest.mark.parametrize("side", (-1, 1))
def test_driver_wall_accepts_reachable_oblique_patch_only_when_enabled(side):
    s = pose(1.5*side, -6.8, -math.pi/2)
    image = frame(1.1, 1.3*side)
    original = image.copy()
    assert not list(hf.visible_targets(s, image))
    ((t, score),) = hf.visible_targets(s, image, wall_reach=True)
    np.testing.assert_array_equal(image, original)
    assert (t.x, t.y, t.mass) == pytest.approx((2.8*side, -7.9, 9/8))
    assert score > 0
    assert hf.home_drive(s, t) is None
    end_x, end_y = hf.wall_stance(t)
    assert end_x == pytest.approx(t.x) and end_y > hf._BACK
    vx, vy, turn = hf.home_drive(s, t, wall_reach=True)
    assert vx*side > 0 and vy < 0 and abs(turn) < 1e-6
    assert vx/vy == pytest.approx((end_x-1.5*side)/(end_y+6.8))
    assert hf.home_drive(pose(end_x, end_y, -math.pi/2), t, wall_reach=True) is None


@pytest.mark.parametrize("side", (-1, 1))
def test_side_reception_keeps_turn_clearance_and_brakes(side):
    s = pose(3.05*side, -5.65, 0. if side > 0 else math.pi)
    ((t, _),) = hf.visible_targets(s, frame(.7, -1.3*side), wall_reach=True)
    end_x, end_y = hf.wall_stance(t)
    assert abs(end_x) < hf._SIDE and end_y == pytest.approx(t.y)
    assert hf.home_drive(pose(3.4*side, -6.), t, wall_reach=True) is None
    fast = pose(end_x-.08*side, end_y, 0. if side > 0 else math.pi, vx=side)
    assert hf.home_drive(fast, t, wall_reach=True)[:2] == (0., 0.)


def test_home_reach_rejects_blocked_and_unseen_patches():
    s = pose(-1.5, -6.8, -math.pi/2)
    image = frame(1.1, -1.3)
    image[4] = 0
    assert not list(hf.visible_targets(s, image, wall_reach=True))
    image[4] = 1
    # A high surface on the new sideways path, away from the old direct ray.
    image[3, 74:76, 104:106] = .8
    assert not list(hf.visible_targets(s, image, wall_reach=True))


@pytest.mark.parametrize("xy", [
    (-2., -8.19), (3.95, -6.), (3.7, -7.9),  # Beyond roller reach
    (.3, -7.9), (2.4, -7.9),  # Inside tower or across its face
    (-3.7, -4.8),  # In the trench
])
def test_latched_patch_cannot_bypass_clearance(xy):
    t = hf.HomeTarget(*xy, 2., 1., 0.)
    assert hf.home_drive(pose(-1.6, -6.8), t, wall_reach=True) is None


def test_brake_crosswise_drift_toward_driver_wall():
    t = hf.HomeTarget(-2.8, -7.95, 2., 1., 0.)
    drifting = pose(-1.6, -7.4, -math.pi/2, vy=-.9)
    assert hf.home_drive(drifting, t, wall_reach=True)[:2] == (0., 0.)


def test_square_up_reaches_roller_contact_within_sweep_budget():
    # The real command slew runs at 30 Hz between 10 Hz policy decisions.
    t = hf.HomeTarget(2.8, -7.9, 2., 1., 0.)
    p, velocity = np.array([1.5, -6.8]), np.zeros(2)
    for _ in range(32):
        cmd = hf.home_drive(pose(*p, -math.pi/2, *velocity), t, wall_reach=True)
        if cmd is None:
            break
        desired = np.asarray(cmd[:2]) * (4.59*.70)
        for _ in range(3):
            accel = 4. if np.linalg.norm(desired) < np.linalg.norm(velocity) else 2.8
            delta = desired-velocity
            velocity += delta*min(1., accel/30/max(1e-9, np.linalg.norm(delta)))
            p += velocity/30
            assert hf._clear_path(*p, *p)
    else:
        pytest.fail("Sweep timed out")
    roller = next(r for r in ROLLERS if r.name == "pickup")
    assert abs(t.x-p[0]) < roller.width/2-FUEL_RADIUS_M
    assert math.hypot(p[1]-t.y-roller.x, roller.z-FUEL_RADIUS_M) < roller.radius+FUEL_RADIUS_M
