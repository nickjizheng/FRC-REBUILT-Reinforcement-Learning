"""A stalled departure may reuse its own ammunition once without a second arrival."""
import numpy as np
import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase, FieldRegion
from scripts.rl.overnight import PARK
from test_fast_teleop_departure import timed_shooter


def stalled(monkeypatch, *, flag="1", remaining=52, start=560):
    if flag is None:
        monkeypatch.delenv("FRC_LOADED_RECOVERY", raising=False)
    else:
        monkeypatch.setenv("FRC_LOADED_RECOVERY", flag)
    driver, slot, _, step = timed_shooter(remaining+1, start=start)
    driver.topup_peers = [(1., -5.5), (1.5, -1.)]
    driver.points.eligible = {1, 2}
    slot.custody.fresh_score = slot.router.scored["blue"] = 1
    slot.custody.ever_scored.add(85)
    step(start+60)
    assert driver.phase == "exit" and slot.cycle_v2.phase is CyclePhase.LEAVE
    slot.controller._feed = False
    pose = np.zeros(30, np.float32)
    pose[:4] = [-2.75/8, -5.7/8, 1, 0]
    image = np.zeros((5,160,160), np.float32)
    def drive(tick):
        slot.clock_s = tick/10
        pose[8] = len(slot.controller.magazine)/8
        out = driver.act(slot,pose,image,tick,PARK)
        driver.path.append([tick,driver.phase,*map(float,pose[:2]*8),len(slot.controller.magazine)])
        driver.motion.append(pose[2:7].tolist())
        return out
    for t in range(start+61,start+120):
        drive(t)
        assert driver.phase=="exit"
    return driver,slot,pose,drive


def test_stalled_deadline_uses_normal_gate_and_preserves_ledger(monkeypatch):
    d,s,pose,step=stalled(monkeypatch)
    inventory=list(s.controller.magazine)
    old=(d.points.components["home"], d.returns, d.handoffs, d.cycles, d.goal_start)
    assert step(680)[5]==1.
    assert d.phase=="shoot" and s.cycle_v2.phase is CyclePhase.SCORE
    assert not s.dumping and s.controller.magazine==inventory
    assert s.custody.launches.airborne=={85} and d.points.eligible=={1,2}
    assert s.cycle_v2.cycles_attempted==0 and d.points.goals==1
    assert (d.points.components["home"],d.returns,d.handoffs,d.cycles,d.goal_start)==old
    assert d.events[-1]["kind"]=="fire"
    # New muzzle crossing followed by a real score, with the remainder released
    # after a second dry deadline. No second cycle credit or repeated recovery.
    s.controller.shots_fired+=1
    s.controller.magazine.pop()
    step(681)
    s.custody.fresh_score=s.router.scored["blue"]=2
    step(690)
    assert d.points.goals==2 and d.points.components["goals"]==20
    step(741)
    for t in range(742,825):
        step(t)
        assert d.phase=="exit"
    assert (d.points.components["home"],d.returns,d.handoffs,d.cycles,d.goal_start)==old
    assert sum(bool(e.get("loaded_recovery")) for e in d.events)==1


def test_policy_can_decline_and_depart_again(monkeypatch):
    d,s,_,step=stalled(monkeypatch)
    old=d.decide
    d.decide=lambda kind,*args: 0 if kind=="fire" else old(kind,*args)
    assert step(680)[5]<0 and d.phase=="shoot"
    for t in range(681,720):
        assert step(t)[5]<0
    assert d.phase=="exit" and not s.dumping
    assert d.handoffs==d.returns==d.cycles==1


@pytest.mark.parametrize("condition", [
    "default","off","small","lost","turn","moving","away","edge","declining",
    "bad_aim","tilt","dump","feeding","nonhome","busy","history","gap","sweep",
    "blocked","closed","closing","no_trip","no_peers","fresh_flight"])
def test_refuses_routine_or_unsafe_departures(monkeypatch,condition):
    flag={"default":None,"off":"0"}.get(condition,"1")
    start=690 if condition=="closing" else 560
    d,s,p,step=stalled(monkeypatch,flag=flag,start=start,remaining=14 if condition=="small" else 52)
    c=s.controller
    if condition=="lost":c.magazine=list(range(100,152))
    if condition=="turn":p[6]=.15
    if condition=="moving":p[4]=.18
    if condition=="away":p[1]=-4.52/8
    if condition=="edge":p[0]=3.45/8
    if condition=="declining":d.motion[-2][2]=.4
    if condition=="bad_aim":c.solve_auto_aim=lambda _:dict(valid=False)
    if condition=="tilt":c.solve_auto_aim=lambda _:dict(valid=True,tilt_deg=50.)
    if condition=="dump":s.dumping=True
    if condition=="feeding":c._feed=True
    if condition=="nonhome":s.cycle_v2.region=FieldRegion.AWAY
    if condition=="busy":d.topup_peers.append((-1.7,-5.7))
    if condition=="history":d.path[-8][2]-=.3
    if condition=="gap":d.path[-4][0]-=1
    if condition=="sweep":d.shift.topup_target=object()
    if condition=="blocked":c.intake_retry_phase="relief"
    if condition=="closed":s.stage_d_first_inactive="red"
    if condition=="no_trip":d.handoffs=0
    if condition=="no_peers":d.topup_peers=None
    if condition=="fresh_flight":c.shots_fired+=1
    if condition=="no_trip":
        d.assisted=True
    step(start+120)
    assert d.phase=="exit" and s.cycle_v2.phase is CyclePhase.LEAVE
    assert not any(e.get("loaded_recovery") for e in d.events)


def test_retained_load_can_wait_for_safe_pose_without_resetting_credit(monkeypatch):
    # R2's recorded first stationary opportunity on nimble228-10346.
    d,s,p,step=stalled(monkeypatch,start=623)
    d.topup_peers=[(1.55,-5.60),(-2.5,-1.)]
    p[:2]=[1.42/8,-5.70/8]
    for t in range(743,1191):
        step(t)
        assert d.phase=="exit"
    d.topup_peers=[(-3.,.7),(-1.,1.)]
    s.controller.solve_auto_aim=lambda _:dict(valid=True,tilt_deg=3.16)
    assert step(1191)[5]==1.
    event,=[e for e in d.events if e.get("loaded_recovery")]
    assert event["onboard"]==52 and event["exit_seconds"]==50.8
    assert d.cycles==d.handoffs==d.returns==1


def test_no_reentry_after_observed_departure_or_mismatched_handoff(monkeypatch):
    d,s,p,step=stalled(monkeypatch)
    d.handoffs+=1
    d.returns+=1
    step(680)
    assert d.phase=="exit"
    # Only a new qualifying deadline can arm the next actual trip.
    s.cycle_v2._set_phase(CyclePhase.SCORE)
    d.launches=s.controller.shots_fired
    d.enter("shoot",681)
    s.controller.magazine.pop()
    s.controller.shots_fired+=1
    step(681)
    step(741)
    assert d.phase=="exit"
    for t in range(742,801):
        step(t)
        assert d.phase=="exit"
    assert step(801)[5]<0 and d.phase=="exit"  # 1.5 s lead time no longer available.
    for t in range(802,1050):
        step(t)
    assert step(1050)[5]==1. and d.phase=="shoot"
    assert d.returns==d.handoffs==2
