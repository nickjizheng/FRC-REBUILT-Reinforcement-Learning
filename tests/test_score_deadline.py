"""Control-tick tests for the opt-in scorer. No Isaac process required."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.custody import CustodyState
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.spec import CompetitionRLSpec
from frc_rebuilt.rl.vec_env import VecCompetitionEnv, VecEnvCfg
from frc_rebuilt.robot_model import ShooterStateMachine


@pytest.mark.parametrize("first, edge, reopen", [
    ("blue", 33., 55.), ("blue", 83., 105.),
    ("red", 58., 80.), ("red", 108., 130.),
])
def test_score_deadline_covers_current_and_landing_time(first, edge, reopen):
    assert stage_d.blue_score_window_open(edge - 1.7, first)
    assert stage_d.blue_hub_eligible(edge - .2, first)
    assert not stage_d.blue_score_window_open(edge - .2, first)
    assert not stage_d.blue_score_window_open(edge + .1, first)
    assert not stage_d.blue_score_window_open(reopen - .2, first)
    assert stage_d.blue_score_window_open(reopen, first)


def test_before_shift_decision_and_at_episode_end():
    assert stage_d.blue_score_window_open(21.9, None)
    assert not stage_d.blue_score_window_open(31.7, None)
    assert stage_d.blue_score_window_open(31.7, "red")
    assert stage_d.blue_score_window_open(158., "blue")
    assert not stage_d.blue_score_window_open(159., "blue")
    assert not stage_d.blue_score_window_open(float("nan"), "blue")


class ControlIssued(Exception):
    pass


def _tick(clock, *, guard=True, latched=False, single=False, request=True,
          auto=False, mode="score", first="blue"):
    # Exercise the real VecCompetitionEnv.step up to the physical controller.
    env = object.__new__(VecCompetitionEnv)
    env.cfg = VecEnvCfg(num_envs=1, stagec_v2=True, stage_d=True,
                        stage_d_score_deadline_guard=guard, stage_d_auto_score_press=auto,
                        stage_d_ferry_dump_on_press=(mode == "ferry"),
                        dump_on_press=not single, lock_storage_extended=True)
    env.spec = CompetitionRLSpec()
    env._action_frame = Mock()
    env._pin_cycle_v2_reserve = Mock()
    sm = ShooterStateMachine()
    if single:
        sm.request_single()
    sm.set_continuous(latched)
    c = Mock(magazine=list(range(24)), state_machine=sm)
    c.solve_auto_aim.return_value = c.solve_ferry.return_value = {"valid": True}
    c.update.side_effect = ControlIssued
    slot = SimpleNamespace(controller=c, index=0, clock_s=clock - 1/30, fuel=object(),
                           router=Mock(pending={}), cycle_v2_reserved_ids=set(),
                           stage_d_first_inactive=first, stage_d_masked_fires=0,
                           cycle_v2=SimpleNamespace(latched=True, phase=CyclePhase.SCORE),
                           dumping=latched, dump_mode=mode, cycle_v2_stats={},
                           custody=CustodyState())
    env.slots = [slot]
    with pytest.raises(ControlIssued):
        env.step(np.array([[0, 0, 0, -1, 1, 1 if request else -1, -1]], np.float32))
    return slot


def test_late_start_and_automatic_press_are_both_masked():
    # train_022, slot 3 requested at t=31.7. All 24 physical exits came past t=33.
    assert not _tick(31.7).dumping
    assert not _tick(31.7, request=False, auto=True).dumping
    assert _tick(31.7, first="red").dumping
    assert _tick(31.7, guard=False).dumping
    assert VecEnvCfg().stage_d_score_deadline_guard is False


@pytest.mark.parametrize("clock", [31.7, 33.4])
def test_stops_committed_dump_immediately_even_after_request_released(clock):
    slot = _tick(clock, latched=True, request=False)
    assert not slot.dumping
    assert not slot.controller.state_machine.wants_fire
    assert slot.dump_remaining_count == 24
    assert not _tick(clock, request=False, single=True).controller.state_machine.wants_fire
    assert _tick(clock, latched=True, request=False, mode="ferry").dumping
    assert _tick(clock, latched=True, request=False, guard=False).dumping
    assert _tick(31., latched=True, request=False).dumping
