"""Same-tick home pickup opportunity after releasing a nearly empty volley."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.robot_model import ShooterStateMachine
from frc_rebuilt.rl.custody import CustodyState
from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2State
from frc_rebuilt.rl.team_receive import Relay
from frc_rebuilt.rl.volley_release import ReleaseClock
from scripts.rl.overnight import Driver, PARK


def scenario(load=1, *, accept=True, patch=True, relay=True):
    def policy(features, kind):
        if kind == "outbound":
            return np.zeros(3), kind
        assert kind == "home"
        return int(accept), kind

    policy.strategy = policy.piles = policy.sweep_exit = True
    controller = NS(magazine=list(range(load)), shots_fired=31, compact_feeder_ready=True,
                    state_machine=ShooterStateMachine(), _feed=False)
    cycle = CycleV2State()
    cycle.reset(controller.magazine, phase=CyclePhase.SCORE, qualified_ids=controller.magazine)
    slot = NS(controller=controller, cycle_v2=cycle, custody=CustodyState(),
              router=NS(scored={"blue":0}), stage_d_first_inactive="blue",
              dumping=False, dump_mode="score")
    slot.custody.launches.airborne.add(85)
    d = Driver(slot, policy, 0, "official", False, 99, pace=COLLECTION)
    d.handoffs = d.returns = 1
    d.release_clock = ReleaseClock()
    d.enter("shoot", 1350)
    if relay:
        d.shift.team_radio = Relay()
    pose = np.zeros(30, np.float32)
    pose[:4] = [-2.75/8, -5.7/8, 0., 1.]
    image = np.zeros((5,160,160), np.float32)
    image[4] = 1.
    if patch:
        # Fused yellow patch 1.3 m ahead, 0.3 m to the right of the roller axis.
        image[:,52:55,84:87] = np.array([.92,.80,.17,.13,1.])[:,None,None]

    def step(tick):
        slot.clock_s = tick/10
        pose[8] = len(controller.magazine)/8
        return d.act(slot, pose, image, tick, PARK)

    def release(tick=1450):
        d.release_clock.update(tick-4, len(controller.magazine), controller.shots_fired, True)
        return step(tick)

    return d, slot, release, step


@pytest.mark.parametrize("load,relay,tick", [(1, True, 1420), (2, False, 1530)])
def test_clear_tail_can_start_real_camera_sweep_on_release(load, relay, tick):
    d, slot, release, _ = scenario(load, relay=relay)
    d.late_home_enabled = True
    cmd = release(tick)
    assert d.phase == "home" and d.starts == tick
    assert cmd[3] > 0 and cmd[0] > 0 and max(cmd[5:]) < 0
    assert d.shift.start_load == load and slot.controller.magazine == list(range(load))
    assert slot.cycle_v2.phase is CyclePhase.LEAVE
    assert slot.cycle_v2.qualified_ids == set(range(load))
    assert slot.custody.launches.airborne == {85} and not d.points.goals
    event, = [e for e in d.events if e.get("kind") == "late_home"]
    assert event["accepted"] and event["onboard"] == load and event["t"] == tick


@pytest.mark.parametrize("case", ["disabled","early","late","no_target","declined","blocked",
                                   "feeding","dumping","intake_retry"])
def test_fallback_still_exits_immediately(case):
    d, slot, release, _ = scenario(2, accept=case!="declined", patch=case!="no_target")
    if case != "disabled":
        d.late_home_enabled = True
    if case == "blocked":
        slot.controller.compact_feeder_ready = False
    if case == "feeding":
        slot.controller._feed = True
    if case == "dumping":
        slot.dumping = True
        slot.controller._feed = True
        slot.custody.launches.begin_dump("score", slot.controller.magazine)
    if case == "intake_retry":
        slot.controller.intake_retry_phase = "retry"
    cmd = release({"early":1419, "late":1531}.get(case,1450))
    assert d.phase == "exit" and np.any(cmd[:3]) and max(cmd[5:]) < 0
    assert slot.controller.magazine == [0,1]
    assert slot.custody.launches.airborne == {85} and not d.points.goals
    assert any(e.get("kind") == "home" for e in d.events) == (case=="declined")
    if case in ("declined", "no_target"):
        event, = [e for e in d.events if e.get("kind") == "late_home"]
        assert not event["accepted"]


def test_latched_score_dump_with_idle_feeder_ends_before_the_offer():
    d, slot, release, _ = scenario(2)
    d.late_home_enabled = True
    slot.dumping = True
    slot.controller.state_machine.set_continuous(True)
    slot.custody.launches.begin_dump("score", slot.controller.magazine)
    cmd = release()
    assert not slot.dumping and not slot.controller.state_machine.wants_fire
    assert d.phase == "home" and cmd[3] > 0 and np.any(cmd[:3])
    assert slot.controller.magazine == [0, 1] and slot.custody.launches.airborne == {85}


def test_empty_sweep_remains_available_before_endgame():
    d, slot, release, _ = scenario(0)
    d.late_home_enabled = True
    cmd = release(1120)
    assert d.phase == "home" and cmd[3] > 0 and cmd[0] > 0
    assert not any(e.get("kind") == "late_home" for e in d.events)


def test_no_gain_sweep_does_not_loop_or_fabricate_goals():
    d, slot, release, step = scenario()
    d.late_home_enabled = True
    release()
    assert d.phase == "home"
    # Keep the original FUEL and allow the normal camera sweep to time out.
    slot.custody.fresh_score = slot.router.scored["blue"] = 1
    slot.custody.ever_scored.add(85)
    step(1451)
    assert d.points.goals == 1
    step(1486)
    assert d.phase == "shoot" and d.release_clock.tail is None
    cmd = release(1491)
    assert d.phase == "exit" and np.any(cmd[:3])
    assert len([e for e in d.events if e.get("kind") == "late_home"]) == 1
    assert d.points.goals == 1 and slot.controller.magazine == [0]
    assert not d.shift.team_radio.claims
