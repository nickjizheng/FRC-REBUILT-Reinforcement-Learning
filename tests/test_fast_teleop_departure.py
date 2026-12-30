"""Team driver transitions on the actual 10 Hz decision boundary."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.robot_model import ShooterStateMachine
from frc_rebuilt.rl import home_fuel
from frc_rebuilt.rl.custody import CustodyState
from frc_rebuilt.rl.cycle_pace import COLLECTION
from frc_rebuilt.rl.cycle_v2 import CyclePhase, CycleV2State
from frc_rebuilt.rl.volley_release import ReleaseClock
from scripts.rl.overnight import Driver, PARK


def shooter(load=0, *, active=True, clear=True):
    calls = []
    def actor(features, kind):
        calls.append(kind)
        assert kind in ("home", "outbound", "fire")
        return (np.zeros(3) if kind == "outbound" else 1), kind
    actor.strategy = actor.piles = True
    c = NS(magazine=list(range(load)), shots_fired=3 if active else 0,
           state_machine=ShooterStateMachine(), _feed=bool(active and load),
           compact_feeder_ready=clear, solve_auto_aim=lambda _: dict(valid=True))
    cycle = CycleV2State()
    cycle.reset(c.magazine, phase=CyclePhase.SCORE, qualified_ids=c.magazine)
    slot = NS(controller=c, cycle_v2=cycle, custody=CustodyState(),
              router=NS(scored={"blue":0}), stage_d_first_inactive="blue",
              dumping=c._feed, dump_mode="score", dump_ticks=0)
    if active:
        slot.custody.launches.airborne.add(85)
        if load:
            c.state_machine.set_continuous(True)
            slot.custody.launches.begin_dump("score", c.magazine)
    d = Driver(slot, actor, 0, "official", False, 99, pace=COLLECTION)
    d.handoffs = d.returns = 1
    d.release_clock = ReleaseClock()
    d.enter("shoot", 560)
    pose = np.zeros(30, np.float32)
    pose[:4] = [-2.75/8, -5.7/8, 1, 0]
    image = np.zeros((5,160,160), np.float32)
    def step(tick):
        slot.clock_s = tick/10
        pose[8] = len(c.magazine)/8
        return d.act(slot, pose, image, tick, PARK)
    return d, slot, calls, step


def test_empty_moves_immediately_with_no_early_turn_sample_and_credits_late_goal():
    d, slot, calls, step = shooter()
    slot.cycle_v2._set_phase(CyclePhase.LEAVE)
    cmd = step(560)
    assert d.phase == "exit" and d.starts == 560 and calls == ["outbound"]
    assert cmd[1] > 0 and max(cmd[5:]) < 0
    assert sum(e.get("kind") == "exit_in_flight" for e in d.events) == 1
    assert slot.custody.launches.airborne == {85} and not d.points.goals
    slot.custody.fresh_score = slot.router.scored["blue"] = 1
    slot.custody.ever_scored.add(85)
    step(561)
    assert d.points.goals == 1 and d.points.components["goals"] == 10
    assert not d.tape.rows


@pytest.mark.parametrize("load,clear", [(1,True), (2,True), (2,False)])
def test_tail_deadline_keeps_inventory_and_selects_safe_outbound_prior(load, clear):
    d, slot, calls, step = shooter(load, clear=clear)
    for t in range(560, 564):
        step(t)
        assert d.phase == "shoot" and slot.dumping
    cmd = step(564)
    assert d.phase == "exit" and d.starts == 564
    assert calls == ["outbound"] and np.any(cmd[:3]) and max(cmd[5:]) < 0
    assert d.exit_lane == pytest.approx(-2.75 if clear else -1.52)
    assert slot.cycle_v2.phase is CyclePhase.LEAVE
    assert slot.controller.magazine == list(range(load))
    assert slot.cycle_v2.qualified_ids == set(range(load))
    assert slot.custody.launches.airborne == {85}
    assert not slot.dumping and not slot.controller.state_machine.wants_fire
    assert not d.points.goals and not d.cycles
    event, = [e for e in d.events if e.get("kind") == "volley_exit"]
    assert event["reason"] == "tail" and event["onboard"] == load and event["t"] == 564
    assert event["obstructed"] is not clear


def test_aborted_large_dump_uses_protected_bump_prior():
    d, slot, calls, step = shooter(11)
    step(560)
    assert d.phase == "shoot"
    cmd = step(620)
    assert d.phase == "exit" and calls == ["outbound"]
    assert d.shift.swept and d.exit_lane == pytest.approx(-1.52)
    assert cmd[0] > 0 and max(cmd[5:]) < 0 and not slot.dumping
    assert len(slot.controller.magazine) == 11 and slot.cycle_v2.cycles_attempted == 0


def test_aim_wait_and_repark_do_not_use_a_full_volley_budget():
    d,slot,_,step=shooter(37)
    d.time_from_launch=True
    d.launches=slot.controller.shots_fired
    step(560)
    step(620)
    assert d.phase=="shoot" and d.release_clock.started is None
    slot.controller.shots_fired+=1
    step(621)
    assert d.release_clock.started==621
    step(636)
    assert d.phase=="shoot" and len(slot.controller.magazine)==37
    step(681)
    assert d.phase=="exit" and not slot.dumping


def test_retry_after_four_launches_keeps_large_load_in_scoring_cycle():
    d,slot,_,step=shooter(48)
    d.time_from_launch=True
    d.launches=slot.controller.shots_fired
    step(560)
    slot.controller.shots_fired+=4
    slot.controller.magazine=slot.controller.magazine[4:]
    step(576)
    step(591)
    assert d.phase=="shoot" and slot.dumping
    slot.controller.magazine=slot.controller.magazine[:2]
    step(593)
    step(597)
    assert d.phase=="exit" and len(slot.controller.magazine)==2 and not slot.dumping


def test_empty_can_move_to_visible_home_pickup_on_the_same_tick(monkeypatch):
    d, slot, calls, step = shooter()
    target = home_fuel.HomeTarget(-1.5, -5.7, 4., 1.25, 0.)
    monkeypatch.setattr(home_fuel, "home_target", lambda *_: target)
    cmd = step(560)
    assert d.phase == "home" and d.starts == 560
    assert cmd[3] > 0 and np.any(cmd[:3]) and calls == ["home"]
    assert d.tape.last == "home" and not d.tape.rows


def test_cancelled_home_target_does_not_insert_a_park_tick(monkeypatch):
    d, _, calls, step = shooter()
    target = home_fuel.HomeTarget(-2.75, -5.7, 4., 0., 0.)
    monkeypatch.setattr(home_fuel, "home_target", lambda *_: target)
    cmd = step(560)
    assert d.phase == "exit" and d.starts == 560
    assert cmd[1] > 0 and calls == ["home", "outbound"]


def test_cold_loaded_robot_can_wait_for_open_window():
    d, slot, calls, step = shooter(18, active=False)
    d.enter("shoot", 340)
    for t in range(340, 460):
        np.testing.assert_array_equal(step(t), PARK)
    assert d.phase == "shoot" and not calls
    assert step(550)[5] == 1 and calls == ["fire"]


def test_release_clock_does_not_leak_between_volleys():
    d, slot, calls, step = shooter(1)
    step(560)
    step(564)
    assert d.phase == "exit"
    slot.cycle_v2._set_phase(CyclePhase.SCORE)
    d.enter("shoot", 620)
    d.launches = slot.controller.shots_fired
    slot.controller._feed = slot.dumping = False
    assert step(620)[5] == 1
    assert d.phase == "shoot" and calls[-1] == "fire"


def timed_shooter(load=51, start=1069):
    d,s,_,step=shooter(load)
    d.enter("shoot",start)
    d.time_from_launch=d.live_volley=True
    d.launches=s.controller.shots_fired
    def launch(t):
        s.controller.shots_fired+=1
        s.controller.magazine.pop()
        step(t)
    launch(start)
    return d,s,launch,step


def test_active_large_volley_can_finish_but_has_a_hard_deadline():
    d,s,launch,step=timed_shooter()
    launch(1128)
    step(1129)
    assert d.phase=="shoot" and s.dumping
    for tick in range(1130,1169,4):
        launch(tick)
        assert d.phase=="shoot"
    launch(1169)
    assert d.phase=="exit" and not s.dumping
    assert len([e for e in d.events if e.get("kind")=="volley_extend"])==1
    assert s.custody.launches.airborne=={85}


def test_no_extension_after_stall_or_when_only_tail_remains():
    d,s,launch,step=timed_shooter()
    step(1129)
    assert d.phase=="exit"
    d,s,launch,step=timed_shooter(5)
    launch(1129)
    assert d.phase=="shoot"
    launch(1130)
    assert d.phase=="exit" and len(s.controller.magazine)==2
    d,s,launch,step=timed_shooter()
    launch(1129)
    step(1137)
    assert d.phase=="exit"


def test_closed_feed_releases_only_after_shooting_stops_and_preserves_score_ledger():
    d,s,launch,step=timed_shooter(start=308)
    step(318)
    assert d.phase=="shoot"
    s.custody.launches.finish_dump()
    s.dumping=False
    step(319)
    assert d.phase=="shoot"  # Feed still enabled.
    s.controller._feed=False
    cmd=step(320)
    assert d.phase=="exit" and max(cmd[5:])<0
    assert any(e.get("reason")=="window_closed" for e in d.events)
    assert len(s.controller.magazine)==50 and s.custody.launches.airborne=={85}
    assert s.cycle_v2.phase is CyclePhase.LEAVE


def test_closed_window_cannot_release_an_unstarted_or_final_volley():
    d,s,_,step=shooter(34,active=False)
    d.time_from_launch=d.live_volley=True
    d.enter("shoot",340)
    step(340)
    assert d.phase=="shoot"
    d,s,launch,step=timed_shooter(start=1560)
    s.custody.launches.finish_dump()
    s.dumping=s.controller._feed=False
    step(1590)
    assert d.phase=="shoot"


@pytest.mark.parametrize("gap", [8, 22, 36])
def test_loaded_retry_has_one_fixed_budget_even_for_a_repark(monkeypatch, gap):
    monkeypatch.setenv("FRC_VOLLEY_RETRY", "1")
    d,s,launch,step=timed_shooter(start=566)
    launch(626-gap)
    if gap==36:  # Repark with no active dump. The normal fire gate must still decide.
        s.custody.launches.finish_dump()
        s.dumping=s.controller._feed=False
    for tick in range(626,644):
        step(tick)
        assert d.phase=="shoot"
    assert len([e for e in d.events if e.get("kind")=="volley_retry"])==1
    step(644)
    assert d.phase=="exit" and not s.dumping and len(s.controller.magazine)==49
    assert s.custody.launches.airborne=={85}
    d.enter("shoot",650)
    assert d.volley_retry_until is None


def test_loaded_retry_preserves_progress_and_hard_deadline(monkeypatch):
    monkeypatch.setenv("FRC_VOLLEY_RETRY", "1")
    d,s,launch,step=timed_shooter(start=566)
    launch(604)
    step(626)
    for tick in range(642,666,4):
        launch(tick)
        assert d.phase=="shoot"
    launch(666)
    assert d.phase=="exit"
    assert len(s.controller.magazine)==42


def test_retry_can_follow_progress_but_never_rearms(monkeypatch):
    monkeypatch.setenv("FRC_VOLLEY_RETRY","1")
    d,s,launch,step=timed_shooter(start=566)
    launch(625)
    step(626)
    assert d.volley_retry_until is None
    step(633)
    assert d.volley_retry_until==651
    launch(648)
    step(651)
    assert d.phase=="shoot"
    step(656)
    assert d.phase=="exit"
    assert len([e for e in d.events if e.get("kind")=="volley_retry"])==1


@pytest.mark.parametrize("cause",["off","low_load","closed","closing","lost_aim","invalid","stale"])
def test_volley_retry_rejects_ineligible_attempts(monkeypatch,cause):
    monkeypatch.setenv("FRC_VOLLEY_RETRY","0" if cause=="off" else "1")
    start={"closed":260,"closing":248}.get(cause,566)
    d,s,launch,step=timed_shooter(16 if cause=="low_load" else 48,start)
    launch(start+(15 if cause=="stale" else 35))
    if cause=="lost_aim":
        s.dump_lost_aim_ticks=1
    if cause=="invalid":
        s.custody.launches.finish_dump()
        s.dumping=s.controller._feed=False
        s.controller.solve_auto_aim=lambda _:dict(valid=False)
    step(start+60)
    assert d.phase=="exit" and d.volley_retry_until is None


def test_loaded_retry_never_delays_tail_or_empty(monkeypatch):
    monkeypatch.setenv("FRC_VOLLEY_RETRY","1")
    for remaining in [0,1,2]:
        d,s,launch,step=timed_shooter(start=566)
        launch(604)
        step(626)
        assert d.phase=="shoot"
        s.controller.magazine=s.controller.magazine[:remaining]
        step(627)
        assert d.phase=="exit"


def test_parked_miss_keeps_scoring_credit_but_releases_motion_only_after_quiet_interval(monkeypatch):
    d,s,_,step=shooter(35,active=False)
    d.live_volley=d.time_from_launch=d.closed_topup=True
    s.custody.launches.airborne.add(308)
    s.controller.shots_fired=d.launches=62
    d.enter("shoot",400)
    blocked=[]
    def observe(driver,slot,tick,pose,image,flying,stopped):
        blocked.append(flying)
    monkeypatch.setattr(d.shift,"closed_pickup",observe)
    for t in range(400,426):step(t)
    assert all(blocked[:25]) and not blocked[25]
    assert d.flight_clear_tick==425 and s.custody.launches.airborne=={308}
    # A new muzzle crossing resets the timer. Keep the feeder interlock
    # engaged so the separate closed-window exit cannot end this fixture.
    s.controller._feed=True
    s.controller.shots_fired+=1
    step(426)
    assert blocked[-1] and d.flight_clear_tick is None
    for t in range(427,452):step(t)
    assert not blocked[-1]
    step(455)
    assert blocked[-1] and d.flight_clear_tick is None
    assert s.custody.launches.airborne=={308} and s.router.scored["blue"]==0
