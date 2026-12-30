"""Offline checks for staged pickup, native return and telemetry segregation."""
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController
from frc_rebuilt.rl.custody import CustodyState
from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.cycle_v2 import CycleV2State, CyclePhase
from scripts.rl import loaded_probe as probe


def robot_slot(i):
    class Art:
        def set_world_pose(self, p, q):
            self.pose = p, q

        def get_world_pose(self):
            return self.pose

        def set_velocities_zero(self):
            pass

    class Fuel:
        count = 504

        def __init__(self):
            self.points = np.zeros((self.count, 3), dtype=np.float32)

        def set_world_poses(self, positions, indices, orientations=None):
            self.points[indices] = positions

        def get_world_poses(self):
            return self.points, None

        def set_linear_velocities(self, values, indices):
            pass

        set_angular_velocities = set_linear_velocities

    robot = CompetitionRobotController()
    robot.articulation = Art()
    robot._apply_mechanism_visuals = lambda: None
    robot.drive_swerve = lambda *a: None
    return SimpleNamespace(index=i, controller=robot, articulation=robot.articulation,
                           fuel=Fuel(), custody=CustodyState(), cycle_v2=CycleV2State(),
                           stage_d_episode_seed=77, clock_s=4., dumping=False,
                           stage_d_first_inactive=None,
                           router=SimpleNamespace(sandbox=False, rng=random.Random(), scored={"blue": 0}))


def test_stage_mirrored_carpet_and_readback():
    grid = np.array([(.155*(i % 42 - 21), .155*(i//42 - 5.5), .076)
                     for i in range(504)], dtype=np.float32)
    env = SimpleNamespace(_reset_slot=lambda s: None, _fuel_home=grid,
                          _fuel_home_quat=np.zeros((504, 4)))
    slots = [robot_slot(i) for i in range(2)]
    a, b = [probe.stage(env, s, 32) for s in slots]
    assert a == b and len(set(a)) == 32
    floor = np.setdiff1d(np.arange(504), a)
    np.testing.assert_allclose(slots[0].fuel.points[floor] * (-1, 1, 1),
                               slots[1].fuel.points[floor])
    for s in slots:
        assert set(s.controller.magazine) == set(a)
        assert s.cycle_v2.phase == CyclePhase.COLLECT
        assert not s.cycle_v2.qualified_ids
        pts = s.fuel.points[a]
        assert (np.linalg.norm(pts[:, None] - pts[None, :], axis=-1) + np.eye(32)).min() > .15


def test_bad_sensor_frames_or_invalid_steps_fail_closed():
    def check(obs, unhealthy=()):
        probe.validate(obs, [0, 0], [False, False], {"unhealthy": unhealthy})

    obs = {"surround": np.ones((2, *probe.SURROUND_SHAPE)), "proprio": np.zeros((2, 30))}
    check(obs)
    with pytest.raises(RuntimeError):
        check(dict(**obs, privileged=np.zeros(2)))
    with pytest.raises(RuntimeError):
        check(obs, (0,))
    obs["surround"][0, 4] = 0.
    with pytest.raises(RuntimeError):
        check(obs)
    obs["surround"][0, 4] = np.nan
    with pytest.raises(RuntimeError):
        check(obs)


class Actor:
    pace = COLLECTION

    def __init__(self):
        self.calls = []

    def __call__(self, vector, kind):
        self.calls.append((vector, kind))
        return (1 if kind == "fire" else [.2, -.7, 0]), SimpleNamespace(kind=kind)


def fixture():
    slot, actor = robot_slot(0), Actor()
    slot.controller.magazine = list(range(32))
    slot.cycle_v2.reset(slot.controller.magazine, [0., 0., 0.], phase=CyclePhase.COLLECT)
    field = probe.Return(slot, actor, slot.controller.magazine.copy())
    state = np.zeros(30, np.float32)
    image = np.ones(probe.SURROUND_SHAPE, np.float32)

    def step(tick, *, ticks=20):
        state[8] = len(slot.controller.magazine) / 8
        return field.step(slot, tick, state, image, 55, ticks)

    return slot, actor, field, state, step


def test_underfill_never_enters_actor():
    slot, actor, field, state, step = fixture()
    for tick in range(probe.SETTLE + probe.FILL_LIMIT + 1):
        cmd = step(tick)
        assert cmd[5] < 0
    assert not actor.calls
    assert field.record["outcome"] == "insufficient_load"
    assert "departure" not in field.record


def test_native_policy_handoff_retention_and_timeout():
    slot, actor, field, state, step = fixture()
    for tick in range(8):
        cmd = step(tick)
        assert bool(cmd[3] > 0) == (tick >= probe.SETTLE)
    assert not actor.calls
    slot.controller.magazine = list(range(56))
    slot.cycle_v2.qualified_ids = set(range(32, 56))
    cmd = step(8)
    np.testing.assert_allclose(cmd[:3], [.2, -.7, 0])
    assert slot.cycle_v2.phase == CyclePhase.RETURN and actor.calls[-1][1] == "return"
    slot.controller.magazine = list(range(3, 59))
    for tick in range(9, 29):
        step(tick)
    assert any(k == "escape" for _, k in actor.calls)
    assert field.record["outcome"] == "timeout"
    assert field.record["load"] == field.record["end_load"] == 56
    assert field.record["retained_end"] == 53
    json.dumps(field.record, allow_nan=False)


def test_shooting_arrival_stops_before_firing_even_if_policy_wants_to():
    slot, actor, field, state, step = fixture()
    for tick in range(7):
        step(tick)
    slot.controller.magazine = list(range(55))
    slot.cycle_v2.qualified_ids = set(range(32, 55))
    step(7)
    slot.cycle_v2._set_phase(CyclePhase.SCORE)
    state[1] = -5.25 / 8
    slot.controller.solve_auto_aim = lambda side: {"valid": True}
    for tick in range(8, 13):
        cmd = step(tick)
        assert np.all(cmd[5:] < 0)
    assert field.finished and actor.calls[-1][1] == "fire"
    assert field.record["outcome"] == "arrived"
    assert field.record["elapsed_s"] == .5
    assert field.record["retained_end"] == 55
