"""CPU checks of the spatial curriculum through the environment reset path."""

from unittest.mock import Mock

import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.vec_env import EnvSlot, VecCompetitionEnv, VecEnvCfg, _clear_spawn


def _env(seed=7, mode="collect", **options):
    env = object.__new__(VecCompetitionEnv)
    env.cfg = VecEnvCfg(
        num_envs=1, seed=seed, stagec_v2=True, cycle_v2_reset_modes=(mode,),
        spawn_under_trench=True, lock_storage_extended=False, **options,
    )
    env._validate_cycle_v2_cfg()
    env.rng = np.random.default_rng(seed)
    # Official neutral spacing plus fixed depot, outpost and off-field examples.
    xy = [(sign * (.1016 + .1524 * i), .1524 * (j - 5.5), .076)
          for sign in (-1, 1) for i in range(17) for j in range(12)]
    env._fuel_home = np.asarray(xy + [(2., 6., .075), (-2., -6., .5), (9., 0., -2.)],
                                np.float32)
    env._fuel_home_quat = np.zeros((len(env._fuel_home), 4), np.float32)
    return env


def _reset(env):
    art = Mock(dof_names=[])
    c = Mock(magazine=[])
    c.chassis_pose.side_effect = lambda: art.set_world_pose.call_args.args
    fuel = Mock(count=len(env._fuel_home))
    slot = EnvSlot(0, np.zeros(3), c, Mock(), art, fuel)
    env._reset_slot(slot)
    (x, y, _), q = c.chassis_pose()
    return (x, y, 2 * np.arctan2(q[3], q[0])), fuel.set_world_poses.call_args.kwargs["positions"]


def test_spatial_curriculum_removes_only_the_fixed_collection_bonus():
    baseline = _env()
    spatial = _env(spatial_collection=True)
    slot = EnvSlot(0, np.zeros(3), None, None, None, None)
    for env, expected in ((baseline, .75), (spatial, 0.)):
        assert env._cycle_v2_progress_reward(slot, CyclePhase.COLLECT, (1.55, -1.6)) == 0.
        assert env._cycle_v2_progress_reward(slot, CyclePhase.COLLECT, (1.55, -1.2)) == expected
        assert env._cycle_v2_progress_reward(slot, CyclePhase.RETURN, (1.55, -1.6)) == 0.
        assert env._cycle_v2_progress_reward(slot, CyclePhase.RETURN, (1.55, -2.1)) == .75


def test_spatial_flag_does_not_change_full_match_or_legacy_resets():
    full = _env(mode="full")
    spatial = _env(mode="full", spatial_collection=True)
    for _ in range(2):
        pose, xyz = _reset(full)
        pose2, xyz2 = _reset(spatial)
        np.testing.assert_array_equal(pose2, pose)
        np.testing.assert_array_equal(xyz2, xyz)
        assert full.rng.bit_generator.state == spatial.rng.bit_generator.state
    assert not VecEnvCfg().spatial_collection


@pytest.mark.parametrize("layout", ["random", "left", "right"])
def test_mixed_stream_collect_reset_keeps_subsequent_match_rng(layout):
    baseline = _env()
    spatial = _env(spatial_collection=True, spatial_layout=layout)
    _reset(baseline)
    _reset(spatial)
    assert baseline.rng.bit_generator.state == spatial.rng.bit_generator.state


def test_spatial_drills_vary_heading_and_local_supply_without_overlaps():
    poses, biases = [], []
    for seed in range(16):
        env = _env(seed, spatial_collection=True)
        before = env._fuel_home.copy()
        pose, points = _reset(env)
        assert points.shape == before.shape
        np.testing.assert_array_equal(env._fuel_home, before)
        np.testing.assert_array_equal(points[408:], before[408:])
        assert np.all(np.abs(points[:408, :2]) < [3.8, 2.5])
        assert _clear_spawn(points, *pose) is points
        dist = np.linalg.norm(points[None, :] - points[:, None], axis=-1)
        np.fill_diagonal(dist, np.inf)
        assert np.min(dist) > .152
        poses.append(pose)
        dx, dy = (points[:408, :2] - pose[:2]).T
        near = (dx**2 + dy**2 < 2.**2) & (dy > 0)
        biases.append(np.sign(dx[near]).sum())
    assert np.ptp(np.array(poses)[:, 2]) > 1.
    assert min(biases) < -10 and max(biases) > 10


@pytest.mark.parametrize("seed", [0, 9, 121])
def test_pair_swaps_reachable_patches_with_identical_pose(seed):
    pose, left = _reset(_env(seed, spatial_collection=True, spatial_layout="left"))
    pose2, right = _reset(_env(seed, spatial_collection=True, spatial_layout="right"))
    assert pose == pose2 == pytest.approx((0., -1.55, np.pi / 2))
    np.testing.assert_array_equal(left[:408] * [-1, 1, 1], right[:408])
    np.testing.assert_array_equal(left[408:], right[408:])
    x, y = left[:408, :2].T
    near = (x**2 + (y + 1.55)**2 < 2.**2) & (y > -1.55)
    assert np.sum(near & (x < 0)) >= np.sum(near & (x > 0)) + 20


def test_bad_spatial_config_fails_before_building_scene():
    with pytest.raises(ValueError, match="spatial_layout"):
        _env(spatial_collection=True, spatial_layout="other")
    with pytest.raises(ValueError, match="spatial_collection"):
        _env(spatial_layout="right")
    env = object.__new__(VecCompetitionEnv)
    env.cfg = VecEnvCfg(spatial_collection=True)
    with pytest.raises(ValueError, match="stagec_v2"):
        env._validate_cycle_v2_cfg()


def test_two_sided_probe_retains_a_smaller_reachable_alternative():
    pose, a = _reset(_env(30, spatial_collection=True, spatial_layout="left",
                          spatial_distractors=True))
    pose2, b = _reset(_env(30, spatial_collection=True, spatial_layout="right",
                           spatial_distractors=True))
    assert pose == pose2
    np.testing.assert_array_equal(a[:408] * [-1, 1, 1], b[:408])
    x, y = a[:408, :2].T
    near = (x**2 + (y + 1.55)**2 < 4.) & (y > -1.55)
    rich = np.sum(near & (x < 0))
    assert 28 <= rich <= 53
    assert np.sum(near & (x > 0)) == rich // 4
    assert len(np.unique(a[:408], axis=0)) == 408
