"""Per-episode swerve resets without starting Isaac."""
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController, MODULE_ORDER


@pytest.mark.parametrize("extended", [False, True])
def test_snap_clears_prior_steering_and_wheel_state_only_at_reset(extended):
    robot = CompetitionRobotController()
    robot._steer_indices = dict(zip(MODULE_ORDER, [1, 3, 6, 9]))
    robot._drive_indices = dict(zip(MODULE_ORDER, [0, 2, 5, 8]))
    robot._mechanism_indices = {"horizontal_retract": 4}
    robot._motor_indices = {"throat_gate": 7}
    robot._net_indices = [10]
    # The previous trip ended with steering modules turned over 90 degrees.
    positions = np.array([45, 2.8, -23, -2.4, -.1, 62, 2.2, .1, 89, -3, .02, 5.])
    velocities = np.arange(1., 13.)
    robot.articulation = SimpleNamespace(
        get_joint_positions=lambda: positions,
        get_joint_velocities=lambda: velocities,
        set_joint_positions=lambda q: np.copyto(positions, q),
        set_joint_velocities=lambda dq: np.copyto(velocities, dq),
    )
    robot._command_mechanism_joints = lambda: None
    robot._apply_mechanism_visuals = lambda: None
    robot.snap_storage_state(extended)
    wheels = list(robot._steer_indices.values()) + list(robot._drive_indices.values())
    np.testing.assert_equal(positions[wheels], 0.)
    np.testing.assert_equal(velocities[wheels], 0.)
    assert positions[4] == 0. if extended else positions[4] < 0.
    np.testing.assert_equal(positions[[7, 10]], 0.)
    assert (positions[11], velocities[11]) == (5., 12.)

    # Changing the storage setpoint while driving must not reset the wheels.
    positions[wheels] = 2.2
    velocities[wheels] = -4.
    robot.set_storage_extended(not extended)
    np.testing.assert_equal(positions[wheels], 2.2)
    np.testing.assert_equal(velocities[wheels], -4.)
