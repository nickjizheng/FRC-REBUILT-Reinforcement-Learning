"""Replay the saved overnight reset and heading without starting Isaac."""
import numpy as np
import pytest

from scripts.rl.record_fuel import reset_layout
from scripts.rl.record_motion import robot_poses
from frc_rebuilt.rl.fuel_layout import collection_layout


def test_alternating_replay_uses_saved_seed_without_moving_other_staging():
    home = np.zeros((504, 3), dtype=float)
    home[:, 2] = .075
    home[400:408, 1] = 8.
    home[416:, 1] = -8.
    initial = home.copy()
    trace = dict(summary=dict(seed=37243),
                 episodes=[dict(layout=layout) for layout in ("official", "random")*2],
                 paths=[[[0, "exit", 3.3582, -3.885]]] * 4)
    rng = np.random.default_rng([37243, 2])
    for slot in range(4):
        result = reset_layout(home, trace, slot)
        if slot % 2:
            expected = collection_layout(400, 3.3582, -3.885, rng)
            np.testing.assert_array_equal(result[:400], expected)
            np.testing.assert_array_equal(result[400:], initial[400:])
            if slot == 1:
                np.testing.assert_allclose(result[0, :2], [-2.2352, -1.6002], atol=1e-5)
        else:
            np.testing.assert_array_equal(result, initial)
        rng.integers(0, 2**31 - 1)
    np.testing.assert_array_equal(home, initial)


def test_replay_uses_measured_heading_through_wrap_and_checks_lengths():
    rows = [[i, "exit", 0., 0., 8, 0, 0, 0., 0., 0., 0., 0.] for i in range(3)]
    motion = np.zeros((3, 5))
    yaw = np.radians([174., 179., 185.])
    motion[:, :2] = np.column_stack([np.sin(yaw), np.cos(yaw)])
    np.testing.assert_allclose(robot_poses(rows, motion)[:, 3], yaw)
    np.testing.assert_allclose(robot_poses(rows)[:, 3], np.pi/2)
    with pytest.raises(ValueError, match="heading"):
        robot_poses(rows, motion[:-1])
    motion[2, 0] = np.nan
    with pytest.raises(ValueError, match="heading"):
        robot_poses(rows, motion)
