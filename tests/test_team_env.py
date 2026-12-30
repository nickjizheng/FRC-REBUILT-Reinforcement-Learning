"""CPU tests for shared-field staging, ball custody and the 30 Hz HUB sensor."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from frc_rebuilt.competition_robot import BLUE_TRENCH_START_TRANSLATION, CompetitionRobotController
from frc_rebuilt.isaac_scene import HubRouter
from frc_rebuilt.rl.team_env import TeamEnv, spawn_positions
from frc_rebuilt.rl.vec_env import EnvArticulationAdapter, EnvSlot, VecCompetitionEnv
from scripts.rl.train_spatial import environment_config


class _Bodies:
    """In-memory equivalent of the indexed Isaac pose/velocity views."""
    dof_names = ()

    def __init__(self, count):
        self.count = count
        self.pos = np.zeros((count, 3), np.float32)
        self.quat = np.zeros((count, 4), np.float32)
        self.writes = []

    def set_world_poses(self, positions, indices, orientations=None):
        self.writes.append((tuple(indices), positions.copy()))
        self.pos[indices] = positions
        if orientations is not None:
            self.quat[indices] = orientations

    def get_world_poses(self, indices=slice(None)):
        return self.pos[indices], self.quat[indices]

    def get_linear_velocities(self, indices=slice(None)):
        return np.zeros_like(self.pos[indices])

    def initialize(self, *args, **kwargs):
        pass

    get_angular_velocities = get_linear_velocities
    set_linear_velocities = set_angular_velocities = set_joint_velocities = initialize


def _make_env(monkeypatch, n=2, *, shared=True):
    # Keep the actual controller preloads, router, clock, reward and reset code.
    # Only replace Isaac, sensor frames and physical actuator writes.
    def scene(env):
        assert env.cfg.num_envs == (1 if shared else n)
        env.sim, env.stage = None, Mock()
        env.mates = [f"/RobotMate{i}/CompetitionRobot" for i in range(1, n)]
        env.fuel_per_env = 504
        env._fuel_home = np.zeros((504, 3), np.float32)
        env._fuel_home[:, 2] = .076
        env._fuel_home[456:, 1] = 6.
        env._fuel_home_quat = np.zeros((504, 4), np.float32)

    def initialize(c, adapter):
        c.articulation = adapter
        c.drive_swerve = c.step_mechanisms = c.step_intake = Mock()
        c.update = Mock(return_value={"fired_indices": [], "fired_modes": []})

    def views(env):
        env.slots = []
        for i in range(env.cfg.num_envs):
            origin = np.zeros(3)
            art = EnvArticulationAdapter(_Bodies(1), 0, origin)
            c, fuel = CompetitionRobotController(), _Bodies(504)
            c.initialize(art)
            router = HubRouter(fuel, fuel.count)
            router.step = Mock(wraps=router.step)
            env.slots.append(EnvSlot(i, origin, c, router, art, fuel))

    monkeypatch.setitem(sys.modules, "isaacsim.core.prims", SimpleNamespace(Articulation=lambda path: _Bodies(1)))
    monkeypatch.setattr(CompetitionRobotController, "initialize", initialize)
    monkeypatch.setattr(VecCompetitionEnv, "_build_scene", scene)
    monkeypatch.setattr(VecCompetitionEnv, "_build_views", views)
    monkeypatch.setattr(VecCompetitionEnv, "_build_cameras", lambda env: setattr(env, "cameras", {}))
    monkeypatch.setattr("frc_rebuilt.rl.vec_env.step_frame", lambda *a, **kw: None)
    cfg = environment_config("sustained_collect", 11, n)
    cfg.match_contacts = cfg.fuel_skirt = cfg.balanced_collection_layouts = True
    cfg.stage_d_opener_span_s = 160.
    cfg.match_ferry = cfg.stage_d_ferry = cfg.stage_d_ferry_blackout_only = True
    cfg.stage_d_ferry_reward = 0.
    return (TeamEnv if shared else VecCompetitionEnv)(cfg)


def _advance(env):
    return env.step(np.tile([0., 0., 0., -1., -1., -1., -1.], (len(env.slots), 1)))


@pytest.mark.parametrize("size", [0, 1, 4])
def test_unsupported_team_sizes_fail_before_isaac(size):
    with pytest.raises(ValueError):
        spawn_positions(size)


@pytest.mark.parametrize("flag", ["match_contacts", "surround_observation", "stage_d"])
def test_team_requires_contact_physics_surround_and_match_rules(flag):
    cfg = environment_config("sustained_collect", 11, 2)
    cfg.match_contacts = True
    setattr(cfg, flag, False)
    with pytest.raises(ValueError, match="trench match contract"):
        TeamEnv(cfg)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("varied", [False, True])
def test_one_field_and_disjoint_preloads(monkeypatch, n, varied):
    env = _make_env(monkeypatch, n)
    assert env.cfg.num_envs == len(env.slots) == n
    first = env.slots[0]
    assert first.router.strict_eligibility and not first.router.sandbox
    first.fuel.writes.clear()
    env.team_varied = varied
    obs = env.reset_slots(reversed(range(n)))
    x, y, z = BLUE_TRENCH_START_TRANSLATION
    starts = np.asarray(env.starts)
    np.testing.assert_allclose(starts[:2], [(x, y, z), (-x, y, z)])
    if n == 3:
        assert starts[2, 0] == 0 and -6.28 < starts[2, 1] < -5.
    np.testing.assert_allclose(obs["proprio"][:, :2] * 8, starts[:, :2])
    np.testing.assert_allclose(obs["proprio"][:, 2:4], [[1., 0.]] * n, atol=1e-6)
    assert len(first.fuel.writes) == n + 1
    full_ids, layout = first.fuel.writes[0]
    assert full_ids == tuple(range(504))
    assert np.array_equal(layout, env._fuel_home) == (not varied)
    end = 408 + 8*n
    np.testing.assert_array_equal(layout[408:end], env._fuel_home[408:end])
    for i, slot in enumerate(env.slots):
        assert slot.router is first.router and slot.fuel is first.fuel
        assert slot.out_of_play is first.out_of_play
        assert slot.stage_d_episode_seed == first.stage_d_episode_seed
        assert slot.cycle_v2_stats["fuel_layout"] == ("random" if varied else "official")
        ids = list(range(408 + 8*i, 416 + 8*i))
        assert slot.controller.magazine == ids
        assert slot.custody.prev_magazine == set(ids)
        assert not slot.custody.fresh_collect and not slot.controller.balls_collected
        assert first.fuel.writes[i + 1][0] == tuple(ids)
        assert np.linalg.norm(first.fuel.pos[ids, :2] - starts[i, :2], axis=1).max() < .7


def test_partial_reset_rejected_and_one_unhealthy_robot_ends_whole_match(monkeypatch):
    env = _make_env(monkeypatch)
    first, second = env.slots
    first.fuel.writes.clear()
    for request in ([0], [1], [], [0, 0], [1, 0, 1]):
        with pytest.raises(ValueError, match="entire alliance"):
            env.reset_slots(request)
    assert not first.fuel.writes
    second.controller.chassis_velocity = lambda: (np.zeros(3), 1e6)
    _, _, done, info = _advance(env)
    assert done.tolist() == [True, True] and info["unhealthy"] == [1]
    assert set(info["episode_stats"]) == {0, 1}
    assert first.clock_s == second.clock_s == 0.
    assert len(first.fuel.writes) == 3


def test_auto_boundary_has_one_clock_one_result_and_one_credit_per_ball(monkeypatch):
    env = _make_env(monkeypatch, 3)
    env.cfg.stage_d_synthetic_red_auto = (1, 1)
    router = env.slots[0].router
    # Two physical crossings on the 23 s tick reverse the comparison with
    # red if another robot recomputes AUTO after processing the sensor.
    for slot in env.slots:
        slot.clock_s = 22.98
    router._previous_positions = router.view.pos.copy()
    for idx, slot in enumerate(env.slots[:2]):
        slot.custody.launches.airborne.add(idx)
        router._previous_positions[idx] = [0., -3.6449, 1.9]
        router.view.pos[idx] = [0., -3.6449, 1.4]
    _, _, done, _ = _advance(env)
    assert not done.any()
    assert router.step.call_count == 3
    assert router.scored["blue"] == 2
    assert router.match_first_inactive == "red"
    assert [s.match_scored_this_step for s in env.slots] == [[0], [1], []]
    assert [s.custody.fresh_score for s in env.slots] == [1, 1, 0]
    for slot in env.slots:
        assert slot.clock_s == pytest.approx(23.08)
        assert slot.stage_d_first_inactive == "red"
        assert slot.controller.update.call_count == 3
    _advance(env)
    assert all(not s.match_scored_this_step for s in env.slots)
    assert sum(s.custody.fresh_score for s in env.slots) == 2


@pytest.mark.parametrize("receiver", [0, 1])
def test_teammate_capture_and_relaunch_end_the_original_flight(monkeypatch, receiver):
    env = _make_env(monkeypatch)
    sender, other = env.slots[1-receiver], env.slots[receiver]
    ledger = sender.custody.launches
    ledger.airborne.update([4, 5, 6])
    ledger.ferry.update([4, 5, 6])
    other.controller.magazine.append(4)
    other.controller.update.side_effect = [
        {"fired_indices": [5], "fired_modes": ["score"]},
        *[{"fired_indices": [], "fired_modes": []}] * 2,
    ]
    sender.fuel.pos[4:7, 2] = .55
    _advance(env)
    assert ledger.airborne == ledger.ferry == {6}
    assert other.custody.launches.airborne == {5}
    assert not other.custody.launches.ferry


def test_duplicate_custody_and_overcredit_are_rejected(monkeypatch):
    env = _make_env(monkeypatch)
    a, b = env.slots
    a.controller.magazine.append(b.controller.magazine[0])
    with pytest.raises(RuntimeError, match="Duplicate"):
        env._verify_alliance()
    a.controller.magazine.pop()
    a.match_scored_this_step.append(42)
    b.match_scored_this_step.append(42)
    with pytest.raises(RuntimeError, match="Duplicate"):
        env._verify_alliance()
    b.match_scored_this_step.clear()
    a.custody.fresh_score = 1
    with pytest.raises(RuntimeError, match="HUB events"):
        env._verify_alliance()


@pytest.mark.parametrize("field,value", [("clock_s", .1), ("stage_d_first_inactive", "red")])
def test_split_match_clocks_or_windows_are_rejected(monkeypatch, field, value):
    env = _make_env(monkeypatch)
    setattr(env.slots[1], field, value)
    with pytest.raises(RuntimeError, match="clocks or HUB eligibility"):
        env._verify_alliance()


def test_independent_solo_fields_still_reset_and_count_separately(monkeypatch):
    env = _make_env(monkeypatch, shared=False)
    first, second = env.slots
    assert first.router is not second.router and first.fuel is not second.fuel
    assert first.controller.magazine == second.controller.magazine == list(range(408, 416))
    _advance(env)
    assert first.router.step.call_count == second.router.step.call_count == 3
    env.reset_slots([1])
    assert first.clock_s == pytest.approx(.1) and second.clock_s == 0.
    assert len(first.fuel.writes) == 2 and len(second.fuel.writes) == 4
