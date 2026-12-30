"""A single physical episode from the GUI trench pose through the fifteenth pickup."""
from unittest.mock import Mock

import numpy as np

from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.vec_env import EnvSlot, VecCompetitionEnv
from scripts.rl.train_spatial import environment_config, parse_args


def make_drill():
    args = parse_args(["train", "--out", "unused", "--stage", "trench_collect"])
    env = object.__new__(VecCompetitionEnv)
    env.cfg = environment_config(args.stage, 11, 1)
    env._validate_cycle_v2_cfg()
    env.rng = np.random.default_rng(11)
    env._fuel_home = np.zeros((504, 3), np.float32)
    env._fuel_home[:, 2] = .075
    env._fuel_home[408:, 1] = 6
    env._fuel_home_quat = np.zeros((504, 4), np.float32)
    art = Mock(dof_names=[])
    controller = Mock(magazine=[])
    controller.chassis_pose.side_effect = lambda: art.set_world_pose.call_args.args
    def load(fuel, count, indices):
        controller.magazine = list(indices[:count])
    controller.preload.side_effect = load
    slot = EnvSlot(0, np.zeros(3), controller, Mock(), art, Mock(count=504))
    env._reset_slot(slot)
    return env, slot


def test_trench_drill_starts_compact_and_uses_both_layouts():
    from frc_rebuilt.competition_robot import BLUE_TRENCH_START_TRANSLATION
    env, slot = make_drill()
    layouts = set()
    for _ in range(12):
        c = slot.controller
        np.testing.assert_allclose(c.chassis_pose()[0], BLUE_TRENCH_START_TRANSLATION)
        c.snap_storage_state.assert_called_with(False)
        assert not c.intake_on and len(c.magazine) == 8
        assert slot.cycle_v2.phase is CyclePhase.LEAVE
        assert slot.stage_d_lane_end_s == 12 and env.cfg.episode_len_s == 160
        assert slot.cycle_v2_stats["first_pickup_s"] is None
        layout = slot.cycle_v2_stats["fuel_layout"]
        positions = slot.fuel.set_world_poses.call_args.kwargs["positions"]
        assert np.array_equal(positions, env._fuel_home) == (layout == "official")
        np.testing.assert_array_equal(positions[408:], env._fuel_home[408:])
        layouts.add(layout)
        env._reset_slot(slot)
    assert layouts == {"official", "random"}


def test_clearance_is_not_a_terminal_and_preloads_never_count():
    env, slot = make_drill()
    cycle = slot.cycle_v2
    load = slot.controller.magazine
    def tick(ids, y):
        result = cycle.update(ids, [], (3.36, y), 0)
        return env._cycle_v2_skill_succeeded(slot, result.milestones, 3.36)
    assert not tick(load, -2.48) and cycle.phase is CyclePhase.LEAVE
    assert not tick(load, -2.3) and cycle.phase is CyclePhase.COLLECT
    assert not tick(load[:-1], -2.)
    assert not tick(load + list(range(14)), -2.)
    assert not tick(load + list(range(1, 15)), -2.)
    assert tick(load + list(range(15)), -2.)


def test_exit_distance_rewards_forward_motion_only():
    env, slot = make_drill()
    progress = env._cycle_v2_progress_reward
    assert progress(slot, CyclePhase.LEAVE, (3.36, -3.8)) == 0
    assert progress(slot, CyclePhase.LEAVE, (3.06, -3.8)) == 0
    assert progress(slot, CyclePhase.LEAVE, (3.36, -3.2)) > 0
    assert progress(slot, CyclePhase.COLLECT, (3.36, -2.)) == 0
    assert progress(slot, CyclePhase.COLLECT, (1., 0.)) == 0


def test_drill_labels_teach_exit_and_retain_visual_collection():
    import torch
    from frc_rebuilt.rl.spatial_ppo import auxiliary_loss
    state = torch.zeros(3, 30)
    state[:, 2] = 1.
    state[:, 0] = 3.3582 / 8
    state[0, 23] = state[1, 24] = state[2, 25] = 1
    mean = torch.zeros(3, 7, requires_grad=True)
    maps = torch.zeros(3, 1, 40, 40)
    _, guide = auxiliary_loss(mean, maps, state, maps, maps, -torch.ones(3, 3),
                              torch.ones(3), trench_collect=True)
    guide.backward()
    assert mean.grad[0, 1] < 0 and abs(mean.grad[0, 0]) < .001
    assert mean.grad[1, 0] > 0
    assert not mean.grad[2].any() and not mean.grad[:, 3:].any()
