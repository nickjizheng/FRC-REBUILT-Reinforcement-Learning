"""The FUEL speed guard must distinguish runaway contacts from off-field gravity."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.match_contacts import check_bounds
from frc_rebuilt.rl.vec_env import VecCompetitionEnv


def shared_field():
    xyz = np.zeros((504, 3), np.float32)
    velocity = np.zeros_like(xyz)
    router = NS(pending={}, _previous_positions=xyz)
    fuel = NS(get_linear_velocities=lambda: velocity)
    controller = NS(chassis_pose=lambda: (np.zeros(3), None),
                    chassis_velocity=lambda: (np.zeros(3), 0.))
    lost = set()
    slots = [NS(index=i, clock_s=41.467, router=router, fuel=fuel,
                out_of_play=lost, controller=controller) for i in range(3)]
    xyz[65] = (4.0801, -23.3139, -.3806)
    check_bounds(slots[0], xyz)
    # Last recorded point of run 28, seed 9929, followed by another 0.1 s
    # of free fall. The next sample crosses the 120 m/s component limit.
    xyz[65] = (12.9, -122.76, -725.27)
    velocity[65] = (.81, -9.17, -120.52)
    cfg = NS(num_envs=3, max_robot_linear_speed=50., max_robot_angular_speed=200.,
             max_position_abs=100., max_fuel_speed=120.)
    return NS(cfg=cfg, slots=slots), xyz, velocity


def test_out_of_play_free_fall_does_not_end_shared_match_or_move_fuel():
    env, xyz, velocity = shared_field()
    initial = xyz.copy(), velocity.copy()
    assert not VecCompetitionEnv._detect_unhealthy(env).any()
    np.testing.assert_array_equal(xyz, initial[0])
    np.testing.assert_array_equal(velocity, initial[1])
    assert env.slots[0].out_of_play == {65}
    env.slots[0].out_of_play.clear()
    assert VecCompetitionEnv._detect_unhealthy(env).all()


@pytest.mark.parametrize("row", [
    (0, 0, -999.), (0, 0, 122.), (121., 0, -121.), (0, -121., -121.),
    (0, np.nan, -121.), (0, 0, -np.inf),
])
def test_escaped_body_still_has_solver_guards(row):
    env, _, velocity = shared_field()
    velocity[65] = row
    assert VecCompetitionEnv._detect_unhealthy(env).all()


@pytest.mark.parametrize("row", [
    (0., 0., .1), (4.9, .2, -.3), (12., 1., -.2), (0., -18., np.nan),
    (12., np.inf, -700.), (4.9, -.3, -700.),
])
def test_stale_loss_id_never_exempts_an_active_or_invalid_position(row):
    env, xyz, _ = shared_field()
    xyz[65] = row
    assert VecCompetitionEnv._detect_unhealthy(env).all()


def test_lost_body_cannot_mask_an_active_overspeed_or_bad_robot():
    env, _, velocity = shared_field()
    velocity[2, 2] = -121.
    assert VecCompetitionEnv._detect_unhealthy(env).all()
    velocity[2, 2] = 0.
    env.slots[0].controller.chassis_velocity = lambda: (np.zeros(3), 205.)
    assert VecCompetitionEnv._detect_unhealthy(env).all()
