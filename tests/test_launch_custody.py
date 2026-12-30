"""CPU regressions for the controller, 30 Hz events and 10 Hz rewards."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import CompetitionRobotController
from frc_rebuilt.rl.custody import CustodyState, LaunchLedger
from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2Config, CycleV2State
from frc_rebuilt.rl.spec import CompetitionRLSpec
from frc_rebuilt.rl.vec_env import EnvSlot, VecCompetitionEnv, VecEnvCfg


@pytest.mark.parametrize("poll_first", [False, True])
def test_muzzle_preserves_ferry_mode_after_switch_to_score(poll_first):
    ctrl = CompetitionRobotController()
    ctrl.chassis_pose = lambda: (np.zeros(3), np.array([1., 0., 0., 0.]))
    ctrl.chassis_velocity = lambda: (np.zeros(3), 0.)
    positions = np.array([[-.28, 0., .46]])
    fuel = SimpleNamespace(get_world_poses=lambda: (positions, None))
    if poll_first:
        ctrl.step_intake(fuel, set())
    ctrl.fire_setpoint(fuel, ctrl.solve_ferry("blue"), 0.)
    if not poll_first:
        ctrl.step_intake(fuel, set())
    positions[0, 2] = .70
    ctrl.step_intake(fuel, set())
    shot = ctrl.update(fuel, .1, "blue", allow_drive=False, fire_mode="score")
    assert shot["fired_indices"] == [0] and shot["fired_modes"] == ["ferry"]
    assert ctrl.update(fuel, .2, "blue", allow_drive=False)["fired_modes"] == []


def observe(ledger, fired=(), positions=None, **kwargs):
    return ledger.observe(
        {"fired_indices": [i for i, _ in fired], "fired_modes": [m for _, m in fired]},
        magazine=kwargs.get("magazine", ()), pending=kwargs.get("pending", ()),
        positions=np.ones((5, 3)) if positions is None else positions,
        events=kwargs.get("events", ()), allow_ferry=kwargs.get("allow_ferry", True),
        board_y=-2.775,
    )


def test_ferry_requires_launch_and_observed_home_landing():
    ledger = LaunchLedger()
    assert observe(ledger, [(0, "ferry"), (1, "ferry"), (2, "score"), (3, "ferry")])[1] == set()
    # 0 lands home, 1 lands short, 2 was a HUB shot, 3 is recaptured.
    # 4 spilled directly onto the floor without passing the muzzle.
    poses = np.array([[1., -4., .08]] * 5)
    poses[1, 1] = -1.0
    assert observe(ledger, positions=poses, magazine=[3])[1] == {0}
    assert observe(ledger, positions=poses)[1] == set()
    observe(ledger, [(1, "ferry")], allow_ferry=False)
    assert observe(ledger, positions=poses)[1] == set()
    assert ledger.owncourt_pickups([0, 1], {0}, {0, 1}) == 1
    assert ledger.owncourt_pickups([0], {0}, {0}) == 0


def test_no_stale_credit_after_inactive_hub_recapture_or_reset():
    cust = CustodyState()
    observe(cust.launches, [(i, "score") for i in range(4)])
    observe(cust.launches, pending={1}, magazine=[2])
    scores, _, _ = observe(cust.launches, events=[
        ("red", 0), ("blue", 1), ("blue", 2), ("blue", 3), ("blue", 3),
    ])
    assert scores == [3]
    observe(cust.launches, [(1, "score")])
    cust.reset([1])
    assert observe(cust.launches, events=[("blue", 1)])[0] == []


def test_cycle_spill_cannot_mint_extra_base_or_qualified_pickups():
    cycle = CycleV2State(CycleV2Config(base_collect_reward=.4))
    cycle.reset([1], [0., 0.], phase=CyclePhase.COLLECT)
    assert cycle.update([1, 2], [], [0., 0.], 0).collect_reward == 1.5
    cycle.update([], [], [0., 0.], 0)
    reentry = cycle.update([1, 2], [], [0., 0.], 0)
    assert reentry.collect_reward == 0 and reentry.qualified_ids == {2}
    cycle.update([], [2], [0., -5.], 1)
    assert cycle.update([2], [], [0., 0.], 1).collect_reward == 1.5


def _slot_env(monkeypatch):
    """Use the real policy-step and cycle code with a CPU controller fixture."""
    monkeypatch.setattr("frc_rebuilt.rl.vec_env.step_frame", lambda *a, **kw: None)
    env = object.__new__(VecCompetitionEnv)
    env.cfg = VecEnvCfg(
        num_envs=1, episode_len_s=160., lock_storage_extended=True, stagec_v2=True, stage_d=True,
        dump_on_press=True, stage_d_live_dump_min_load=1, stage_d_live_dump_reward=3.,
        stage_d_home_arrival_min_load=1, stage_d_home_arrival_reward=4.,
    )
    env.sim, env.cameras, env.spec = None, [], CompetitionRLSpec()
    env.collect_weight = 0.
    env._detect_unhealthy = lambda: np.array([False])
    env._observe = lambda decoded: {}
    ctrl = CompetitionRobotController()
    ctrl.magazine = [0]
    ctrl.chassis_pose = lambda: (np.array([1., -5., 0.]), np.array([1., 0., 0., 0.]))
    ctrl.chassis_velocity = lambda: (np.zeros(3), 0.)
    ctrl.step_mechanisms = lambda **kw: None
    ctrl.step_intake = lambda *a, **kw: None
    ctrl.solve_auto_aim = lambda alliance: {"valid": True}
    ctrl.solve_ferry = lambda alliance: {"valid": False}
    ctrl.update = lambda *a, **kw: {"fired_indices": [], "fired_modes": []}
    router = SimpleNamespace(
        scored={"blue": 0}, score_events=[], pending={}, step=lambda t: None,
        _previous_positions=np.ones((2, 3)),
    )
    slot = EnvSlot(0, np.zeros(3), ctrl, router, None, None)
    slot.custody = CustodyState()
    slot.custody.reset(ctrl.magazine)
    slot.cycle_v2 = CycleV2State()
    slot.cycle_v2.reset(ctrl.magazine, [1., -5.])
    slot.cycle_v2_stats = defaultdict(int, milestones={}, timeline=[])
    slot.dumping, slot.dump_mode, slot.ferry_fires = False, None, 0
    env.slots = [slot]
    return env, slot


@pytest.mark.parametrize("fired", [False, True])
def test_policy_step_distinguishes_empty_dump_from_spill(monkeypatch, fired):
    env, slot = _slot_env(monkeypatch)
    ctrl = slot.controller
    ticks = iter(range(3))

    def update(*args, **kwargs):
        tick = next(ticks)
        if tick == 0:
            ctrl.magazine.clear()
            if fired:
                return {"fired_indices": [0], "fired_modes": ["score"]}
        return {"fired_indices": [], "fired_modes": []}

    def route(t):
        if t > .08:
            slot.router.score_events.extend([("blue", 0), ("blue", 1)])
            slot.router.scored["blue"] = 2

    ctrl.update, slot.router.step = update, route
    _, _, _, info = env.step(np.array([[0., 0., 0., 0., 1., 1., 0.]]))
    assert slot.cycle_v2.latched == fired
    assert slot.dump_aborted_this_step != fired
    assert slot.stage_d_live_dump_paid == fired
    assert info["reward_components"][0]["score"] == (10. if fired else 0.)
    assert slot.router.scored["blue"] == 2


def test_idle_cost_disabled_does_not_rearm_blackout_arrival(monkeypatch):
    env, slot = _slot_env(monkeypatch)
    slot.cycle_v2.reset([0], [1., -5.], phase=CyclePhase.SCORE, qualified_ids=[0])
    slot.clock_s = 40.
    slot.stage_d_first_inactive = "blue"
    for _ in range(3):
        env.step(np.zeros((1, 7)))
    assert slot.cycle_v2_stats["home_arrival_reward"] == 4.
