"""CPU tests of the match action, 30 Hz controller and observed ball IDs."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt.competition_robot import (
    CompetitionRobotController, FERRY_HUB_BLOCK_Y_M, MATCH_FERRY_MAX_SPEED_MPS,
)
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rollers import motor_targets
from test_launch_custody import _slot_env
from test_sustained_env import sustained_drill


PARK = np.array([[0., 0., 0., -1., 1., -1., -1.]])
FERRY = PARK.copy()
FERRY[0, 6] = 1.


def _toggle(cfg, enabled):
    cfg.match_ferry = cfg.stage_d_ferry = cfg.stage_d_ferry_blackout_only = enabled
    cfg.stage_d_ferry_reward = 0.


def test_ferry_opt_in_is_resettable_and_rejects_legacy_reward_and_commit():
    env, slot = sustained_drill()
    env.cfg.stage_d_opener_span_s = 160.
    env.cfg.balanced_collection_layouts = True
    env.cfg.stage_d_score_deadline_guard = True
    env.cfg.stage_d_ferry = True
    with pytest.raises(ValueError, match="sustained_collection"):
        env._validate_cycle_v2_cfg()
    _toggle(env.cfg, True)
    env.cfg.stage_d_ferry_reward = 1.
    with pytest.raises(ValueError, match="match_ferry"):
        env._reset_slot(slot)
    env.cfg.stage_d_ferry_reward = 0.
    env.cfg.stage_d_ferry_dump_on_press = True
    with pytest.raises(ValueError, match="match_ferry"):
        env._reset_slot(slot)
    env.cfg.stage_d_ferry_dump_on_press = False
    for enabled in (True, False, True):
        _toggle(env.cfg, enabled)
        slot.match_ferry_fired_this_step.add(2)
        slot.match_ferry_landed_this_step.add(1)
        slot.match_scored_this_step.append(3)
        env._reset_slot(slot)
        assert slot.controller.match_ferry is enabled
        assert not slot.match_ferry_fired_this_step
        assert not slot.match_ferry_landed_this_step
        assert not slot.match_scored_this_step


def _physical_slot(monkeypatch):
    # Exercise the actual drive/aim logic with read-only pose samples and
    # no Isaac motor writes. The fixture only replaces the physics backend.
    env, slot = _slot_env(monkeypatch)
    _toggle(env.cfg, True)
    env.cfg.stage_d_score_deadline_guard = True
    slot.ferried_ids = set()
    slot.clock_s = 40.
    slot.stage_d_first_inactive = "blue"
    slot.cycle_v2.reset([0], [2.3, 0.], phase=CyclePhase.COLLECT)
    c = slot.controller = CompetitionRobotController()
    c.match_ferry = True
    c.chassis_pose = lambda: (np.array([2.3, 0., 0.]), np.array([1., 0., 0., 1.])/math.sqrt(2))
    c.chassis_velocity = lambda: (np.zeros(3), 0.)
    c.step_mechanisms = lambda **kw: None
    c.drive_swerve = c.drive = lambda *a, **kw: None
    ball = slot.router._previous_positions = np.array([[2.30, -.28, .46]])
    slot.fuel = SimpleNamespace(get_world_poses=lambda: (ball.copy(), None))
    return env, slot, c, ball


def test_match_ferry_uses_real_motors_and_releases_immediately(monkeypatch):
    env, slot, c, ball = _physical_slot(monkeypatch)
    env.step(FERRY)
    solution = c.last_aim_solution
    assert solution["target_xy"] == pytest.approx((2.3, -5.5))
    assert solution["valid"] and c._feed and not slot.dumping
    targets, _ = motor_targets(intake=False, feed=True, exit_mps=solution["speed_mps"],
                               pitch_deg=solution["pitch_deg"])
    assert -targets["roller_launch_rear"] / math.tau == pytest.approx(solution["motor_target_rps"])
    assert c.shots_fired == slot.ferry_fires == 0
    assert not slot.match_ferry_fired_this_step
    np.testing.assert_allclose(ball, [[2.3, -.28, .46]])
    env.step(PARK)
    assert not c._feed and not c.state_machine.wants_fire and not slot.dumping
    assert not slot.match_ferry_landed_this_step


def test_ferry_waits_for_settle_and_cannot_start_in_live_window(monkeypatch):
    env, slot, c, _ = _physical_slot(monkeypatch)
    c.chassis_velocity = lambda: (np.array([MATCH_FERRY_MAX_SPEED_MPS + .01, 0., 0.]), 0.)
    env.step(FERRY)
    assert not c._feed
    c.chassis_velocity = lambda: (np.zeros(3), 0.)
    env.step(FERRY)
    assert c._feed
    slot.clock_s = 54.96
    env.step(FERRY)
    assert not c._feed and not c.state_machine.wants_fire and not slot.dumping
    assert slot.stage_d_masked_ferries > 0
    assert not slot.match_ferry_fired_this_step


@pytest.mark.parametrize("y,expected", [(-5., {0}), (-FERRY_HUB_BLOCK_Y_M[1] + .02, set())])
def test_pass_must_cross_muzzle_and_land_home_even_after_reactivation(monkeypatch, y, expected):
    env, slot, c, ball = _physical_slot(monkeypatch)
    slot.clock_s = 54.89
    env.step(FERRY)
    assert c._feed
    # Last ball is physically committed. Only the release sensor may
    # register its flight, even if it clears the muzzle after reactivation.
    ball[0, 2] = .68
    env.step(PARK)
    assert slot.match_ferry_fired_this_step == {0}
    assert c.shots_fired == slot.ferry_fires == 1
    assert not slot.ferried_ids and not slot.match_ferry_landed_this_step
    ball[0] = [2.3, y, .08]
    env.step(PARK)
    assert slot.match_ferry_landed_this_step == slot.ferried_ids == expected
    assert slot.cycle_v2_stats["v2_ferry_reward"] == 0.
    assert not slot.match_ferry_fired_this_step and not slot.match_scored_this_step
    env.step(PARK)
    assert not slot.match_ferry_landed_this_step


def test_pass_through_live_hub_counts_only_raw_sensor_and_later_score_can_count(monkeypatch):
    env, slot, c, ball = _physical_slot(monkeypatch)
    env.step(FERRY)
    ball[0, 2] = .70
    env.step(PARK)
    slot.clock_s = 55.
    slot.router.scored["blue"] = 1
    slot.router.score_events.append(("blue", 0))
    env.step(PARK)
    assert not slot.custody.launches.airborne and not slot.match_scored_this_step
    assert not slot.custody.ever_scored and slot.router.scored["blue"] == 1
    # A later regular launch of the same ID remains eligible.
    for n in (2, 3):
        slot.custody.launches.airborne.add(0)
        slot.router.scored["blue"] = n
        slot.router.score_events.append(("blue", 0))
        env.step(PARK)
        assert slot.match_scored_this_step == [0]
    assert slot.custody.fresh_score == slot.custody.recycled_score == 1


def test_pass_target_uses_same_side_and_refuses_unstable_or_obstructed_pose():
    c = CompetitionRobotController()
    c.match_ferry = True
    p = np.array([-1.7, 0., 0.])
    q = np.array([1., 0., 0., 0.])
    c.chassis_pose = lambda: (p, q)
    assert c.solve_ferry("blue")["target_xy"] == pytest.approx((-2.3, -5.5))
    c.container_extension = .25
    assert not c.solve_ferry("blue")["valid"]
    c.container_extension = 1.
    q[1] = .15
    assert not c.solve_ferry("blue")["valid"]
    q[1] = 0.
    p[:2] = (0., -2.6)
    assert "HUB" in c.solve_ferry("blue")["blocked_reason"]
