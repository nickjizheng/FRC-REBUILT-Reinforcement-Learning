"""Inactive-window tests against observed BUMP queues."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_spacing import Spacing
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def setup(side=-1,enabled=True):
    # Main 64 around 40 s. Shooter had 2, returner had 51 FUEL.
    xy=np.array([[side*1.62,-5.71],[side*1.66,-3.72],[-side*1.65,-5.9]])
    t=NS(xy=xy,velocity=np.zeros((3,2)))
    ds=[NS(phase=phase,events=[],reparking=False,shift=NS(topup_target=None))
        for phase in ("shoot","return","shoot")]
    slots=[NS(controller=NS(shots_fired=20,magazine=list(range(n)),_feed=False,
                            chassis_pose=lambda: (None,(1.,0.,0.,0.))),
              clock_s=40.,stage_d_first_inactive="blue",dumping=False,
              cycle_v2=NS(phase=CyclePhase.SCORE),custody=NS(launches=NS(airborne=set())))
           for n in (2,51,35)]
    g=Spacing(3,clear_home=enabled)
    mask=np.zeros(3,bool)
    cmd=np.tile(np.array([0.,0.,0.,-1.,1.,-1.,-1.]),(3,1))
    cmd[1,1]=-.65

    def step(tick):
        for s in slots:
            s.clock_s=tick/10
        sent=cmd.copy()
        guard=g.apply(slots,ds,t,sent,tick,mask)
        np.testing.assert_array_equal(sent[:,2:],cmd[:,2:])
        np.testing.assert_array_equal(sent[~guard],cmd[~guard])
        assert not (guard & mask).any()
        return bool(guard[0]),sent[0,0]
    return step,slots,ds,t,mask,cmd,g


@pytest.mark.parametrize('side',[-1,1])
def test_yield_on_flat_carpet_when_closed(side):
    step,slots,ds,t,mask,cmd,g=setup(side)
    assert not any(step(k)[0] for k in range(395,398))
    motions=[step(k) for k in range(398,437)]
    assert any(active and 0<x*side<=.50 for active,x in motions)
    assert sum(a for a,_ in motions)<=20
    assert motions[-1]==(False,0.)
    assert g.report()["home_clear_starts"]==1 and g.report()["home_clear_timeouts"]==1
    assert ds[0].events[0]["peer"]==1


@pytest.mark.parametrize("reason",["disabled","active","grace","reserve","busy","moving","topup",
    "other_lane","empty","peer_empty","feed","dump","airborne","shot","tilt","tower","ramp",
    "third","third_approach","prior","unknown","reparking","phase","turn","intake"])
def test_do_not_disturb_shooting_or_trade_one_conflict_for_another(reason):
    step,slots,ds,t,mask,cmd,g=setup(enabled=reason!="disabled")
    start={"active":570,"grace":307,"reserve":505}.get(reason,400)
    c=slots[0].controller
    if reason=="busy": ds[1].phase="shoot"
    if reason=="moving": t.velocity[0,0]=.4
    if reason=="topup": ds[0].shift.topup_target=object()
    if reason=="other_lane": t.xy[1,0]*=-1
    if reason=="empty": c.magazine=[]
    if reason=="peer_empty":slots[1].controller.magazine=[]
    if reason=="feed": c._feed=True
    if reason=="dump": slots[0].dumping=True
    if reason=="airborne": slots[0].custody.launches.airborne.add(3)
    if reason=="shot": cmd[0,5]=1
    if reason=="tilt": c.chassis_pose=lambda: (None,(.96,.28,0.,0.))
    if reason=="tower": t.xy[0,1]=-6.52
    if reason=="ramp": t.xy[0,1]=-4.9
    if reason=="third": t.xy[2]=[-3.2,-6.]
    if reason=="third_approach": t.xy[2]=[-3.25,-7.3]; t.velocity[2,1]=1.5
    if reason=="prior": mask[0]=True
    if reason=="unknown": slots[0].stage_d_first_inactive=None
    if reason=="reparking": ds[0].reparking=True
    if reason=="phase": slots[0].cycle_v2.phase=CyclePhase.LEAVE
    if reason=="turn":cmd[0,2]=.25
    if reason=="intake":cmd[0,3]=1.
    for k in range(start,start+10):
        assert step(k)==(False,0.)


@pytest.mark.parametrize("change",["new_peer","now_live","feeding","reserve","reached","return_done","override"])
def test_recheck_every_tick(change):
    step,slots,ds,t,mask,cmd,g=setup()
    for k in range(392,401):
        active,x=step(k)
    assert active and x<0
    tick=401
    if change=="new_peer": t.xy[2]=[-3.2,-6.]
    if change=="now_live":tick=560
    if change=="feeding":slots[0].controller._feed=True
    if change=="reserve":tick=520
    if change=="reached":t.xy[0,0]=ds[0].events[0]["goal"]+.01
    if change=="return_done":ds[1].phase="shoot"
    if change=="override":mask[0]=True
    assert step(tick)==(False,0.)
    assert g.report()["home_clear_starts"]==1


def test_timed_out_flight_veto_is_valid_for_only_the_current_sensor_tick():
    step,slots,ds,t,mask,cmd,g=setup()
    slots[0].custody.launches.airborne.add(308)
    for tick in range(488,501):
        ds[0].flight_clear_tick=tick
        t.xy[1,1]=-2.28 if tick<500 else -2.426
        moving,_=step(tick)
    assert moving and g.report()["home_clear_starts"]==1
    assert step(501)==(False,0.)
    assert slots[0].custody.launches.airborne=={308}


def exit_fixture(side=1):
    from frc_rebuilt.rl.team_home_clearance import HomeClearance
    _,slots,ds,traffic,mask,cmd,_=setup(side)
    g=HomeClearance(3,exit_only=True)
    traffic.xy[:]=[[side*1.68,-5.78],[-side*.67,-5.32],[-side*1.85,-5.67]]
    slots[0].controller.magazine=[1]
    slots[1].controller.magazine=[]
    slots[2].controller.magazine=[2]
    ds[1].phase="exit"
    ds[1].exit_lane=side*1.52
    cmd[1,0]=side*.65
    mask[1]=True
    ds[1].events=[dict(t=t,kind="recovery",reason="exit_retry",lane=side*l)
                  for t,l in ((830,-1.52),(861,1.52))]
    def step(t):
        for s in slots: s.clock_s=t/10
        sent=cmd.copy()
        changed=g.apply(slots,ds,traffic,sent,t,mask)
        np.testing.assert_array_equal(sent[:,1:],cmd[:,1:])
        np.testing.assert_array_equal(sent[~changed],cmd[~changed])
        assert not changed[1:].any()
        if changed[0]: assert 0<sent[0,0]*side<=.5
        return changed[0]
    return step,slots,ds,traffic,mask,cmd,g


@pytest.mark.parametrize("side",[-1,1])
def test_ferry_80_slide_only_the_selected_idle_shooter(side):
    step,slots,ds,traffic,mask,cmd,g=exit_fixture(side)
    assert not any(step(t) for t in range(853,861))
    assert step(861)
    assert ds[0].events[-1]["kind"]=="exit_clear"
    for t in range(862,881): assert step(t)
    assert not step(881)
    assert ds[0].events[-1]["kind"]=="exit_clear_end"
    ds[1].events.append(dict(t=895,kind="recovery",reason="exit_retry",lane=-side*1.52))
    ds[1].exit_lane=-side*1.52
    assert not step(895)
    assert g.report()["home_clear_starts"]==1


@pytest.mark.parametrize("mode",["alone","moving","loaded","offlane","single","feeding",
                                 "next_lane","late","occupied","prior","far","tipped"])
def test_exit_clearance_is_limited_to_a_blocked_pair(mode):
    step,slots,ds,traffic,mask,cmd,g=exit_fixture()
    if mode=="alone":ds[2].phase="home"
    if mode=="moving":traffic.velocity[2,0]=.45
    if mode=="loaded":slots[1].controller.magazine=[9]
    if mode=="offlane":traffic.xy[2,0]=-2.7
    if mode=="single":ds[1].events.pop(0)
    if mode=="feeding":slots[0].controller._feed=True
    if mode=="next_lane":ds[1].exit_lane=-1.52
    if mode=="occupied":traffic.xy[1,0]=1.48
    if mode=="prior":mask[0]=True
    if mode=="far":traffic.xy[1,1]=-4.1
    if mode=="tipped":slots[0].controller.chassis_pose=lambda:(None,(.96,.28,0.,0.))
    start=861 if mode!="late" else 1016
    for e in ds[1].events:e["t"]+=start-861
    assert not any(step(t) for t in range(start-8,start+5))


@pytest.mark.parametrize("mode",["feed","steer","changed_lane","ready","reopen","loaded","phase"])
def test_exit_clearance_immediately_yields_control(mode):
    step,slots,ds,traffic,mask,cmd,g=exit_fixture()
    for t in range(855,862): active=step(t)
    assert active
    if mode=="feed":slots[0].controller._feed=True
    if mode=="steer":cmd[0,2]=.35
    if mode=="changed_lane":ds[1].exit_lane=-1.52
    if mode=="ready":traffic.xy[0,0]=2.98
    if mode=="loaded":slots[1].controller.magazine=[9]
    if mode=="phase":ds[1].phase="collect"
    assert not step(1052 if mode=="reopen" else 862)


@pytest.mark.parametrize("side",[-1,1])
def test_observed_approaches_settle_before_reopening_under_the_drive_limits(side):
    from frc_rebuilt.competition_robot import CompetitionRobotController, DRIVER_CONTROL_DT_S as dt
    for start_x in (1.45,1.62,1.95):
        step,slots,ds,t,mask,cmd,g=setup(side)
        t.xy[0,0]=side*start_x
        t.xy[1,0]=side*1.52
        c=CompetitionRobotController.__new__(CompetitionRobotController)
        c._driver_field_velocity=np.zeros(2,np.float32)
        c._driver_omega=0.
        c.chassis_yaw=lambda:0.
        c.drive_swerve=lambda *args:None
        for k in range(495,528):
            _,vx=step(k)
            for _ in range(round(.1/dt)):
                c.drive(vx,0.,0.)
                t.velocity[0]=c._driver_field_velocity
                t.xy[0]+=t.velocity[0]*dt
            assert abs(t.xy[0,0])<3.2
            if k>=520:
                assert vx==0.
        assert abs(t.xy[0,0]-t.xy[1,0])>=1.30
        assert np.linalg.norm(t.velocity[0])<.01
