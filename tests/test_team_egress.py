from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_egress import Egress
from frc_rebuilt.rl.team_trench import CENTER


def setup(x=3.1, choose=True, check_mouth=False, check_fold=False, **options):
    n=3
    policy=Egress(n,check_mouth=check_mouth,check_fold=check_fold,**options)
    drivers=[NS(phase="exit" if i==0 else "shoot",handoffs=2,events=[]) for i in range(n)]
    pose=np.zeros((n,30),np.float32)
    pose[:,:2]=np.array([(x,-5.71),(0,-6.1),(-1,2.)])/8
    pose[:,2]=1.
    slots=[NS(controller=NS(magazine=[],_feed=False,container_extension=1.,intake_extension=1.,
                            compact_feeder_ready=True),
              dumping=False,cycle_v2=NS(phase=CyclePhase.LEAVE)) for i in range(n)]
    prior=[]
    def choose_exit(i,base,*args):
        prior.append(base)
        return choose
    def step(t):
        cmd=np.tile(np.array([.25,.5,.1,-1.,1.,-1.,-1.]),(n,1))
        take=policy.apply(NS(choose_exit=choose_exit),slots,drivers,pose,cmd,t)
        assert not take[1:].any()
        return take[0],cmd[0]
    return policy,drivers,pose,slots,prior,step


@pytest.mark.parametrize("side",[-1,1])
def test_choose_and_hold_until_the_measured_crossing(side):
    e,d,p,s,prior,step=setup(CENTER*side)
    take,cmd=step(500)
    assert take and cmd[4]<0 and cmd[1]<.5 and prior[0]>0
    s[0].controller.container_extension=s[0].controller.intake_extension=0.
    take,cmd=step(501)
    assert take and cmd[1]>.6 and cmd[4]<0
    for i,y in enumerate((-4.8,-4.3,-3.9,-3.4,-3.,-2.6)):
        p[0,1]=y/8
        take,cmd=step(i+502)
        assert take and cmd[1]>.6 and abs(cmd[0])<.05 and abs(cmd[2])<.05
    p[0,1]=-2.35/8
    d[0].phase="collect"
    assert not step(508)[0]
    assert e.report()["completed_s"]["trench"]==[.8] and len(prior)==1


def test_policy_can_use_bump_even_at_side():
    e,d,p,s,prior,step=setup(3.2,False)
    for tick in range(10):
        take,cmd=step(tick)
        assert not take and cmd[4]==1.
    assert len(prior)==1 and e.report()["selected_trench"]==0


def test_exit_priority_delays_sampling_until_a_free_route_is_available():
    e,d,p,s,prior,step=setup()
    cmd=np.tile(np.array([.54,0.,0.,-1.,1.,-1.,-1.]),(3,1))
    before=cmd.copy()
    hold=np.array([True,False,False])
    mask=e.apply(NS(),s,d,p,cmd,499,defer=hold)
    assert not mask.any() and not prior and e.active[0] is None
    assert np.array_equal(cmd,before)
    assert step(500)[0] and len(prior)==1


@pytest.mark.parametrize("choice,compact",[(True,True),(False,True),(True,False)])
def test_early_trench_offer_preserves_fold_check_and_respects_policy(choice,compact):
    from frc_rebuilt.rl.exit_priority import ExitPriority
    e,d,p,s,_,_=setup(1.52,check_mouth=True,check_fold=True)
    d[0].release_clock=object()
    d[1].phase="return"
    p[1,:2]=[1.48/8,-3.81/8]
    s[0].controller.chassis_pose=lambda:(None,(1.,0.,0.,0.))
    s[0].controller.magazine=[1]
    s[0].controller.compact_feeder_ready=compact
    a=ExitPriority(3)
    choices=[]
    def choose(*args):
        choices.append(args)
        return choice
    for t,x in enumerate([1.52,2.93,2.95]):
        p[0,0]=x/8
        cmd=np.tile(np.array([-.5,.2,0.,-1.,1.,-1.,-1.]),(3,1))
        keep=a.apply(s,d,p,cmd,600+t,np.zeros(3,bool))
        assert keep[0]
        guided=e.apply(NS(choose_exit=choose),s,d,p,cmd,600+t,defer=a.defer)
        assert bool(guided[0])==bool(t and choice and compact)
        assert len(choices)==int(t>0 and compact)
        assert cmd[0,0]>=0. and (cmd[0,4]<0)==guided[0]


@pytest.mark.parametrize("side",[-1,1])
@pytest.mark.parametrize("choose",[True,False])
def test_returner_removes_distance_penalty_but_does_not_force_a_route(side,choose):
    e,d,p,s,prior,step=setup(side*1.52,choose,oncoming=True)
    p[1,:2]=[side*1.47/8,-2.54/8]
    d[1].phase="return"
    active,cmd=step(300)
    assert bool(active)==choose and prior==pytest.approx([.95])
    assert e.report()["oncoming_offers"]==1
    assert e.report()["oncoming_trench"]==int(choose)
    assert d[0].events[-1]["oncoming"]
    p[1,1]=0.
    step(301)
    assert len(prior)==1


@pytest.mark.parametrize("case",["off","other_lane","other_phase","away","far","trench_busy","loaded"])
def test_unchanged_when_return_conflict_is_absent_or_ineligible(case):
    e,d,p,s,prior,step=setup(1.52,False,oncoming=case!="off")
    d[1].phase="return"
    p[1,:2]=[1.52/8,-2.65/8]
    if case=="other_lane":p[1,0]*=-1
    if case=="other_phase":d[1].phase="collect"
    if case=="away":p[1,5]=.7/4
    if case=="far":p[1,1]=1./8
    if case=="trench_busy":p[2,:2]=[CENTER/8,-3.2/8]
    if case=="loaded":s[0].controller.magazine=[1,2,3]
    assert not step(300)[0]
    if case in ("trench_busy","loaded"):
        assert not prior
    else:
        assert len(prior)==1 and prior[0]<0
    assert not e.report().get("oncoming_offers")


@pytest.mark.parametrize("why",["peer","cross","opening","late","load","feed","dump","phase"])
def test_no_unsafe_or_ineligible_offers(why):
    e,d,p,s,prior,step=setup()
    if why=="peer":p[1,:2]=[3.34/8,-3.4/8]
    if why=="cross":
        p[1,:2]=[3.3/8,-1./8]
        p[1,5]=-2./4
    if why=="opening":d[0].handoffs=0
    if why=="late":p[0,1]=-4.1/8
    if why=="load":s[0].controller.magazine=[3]
    if why=="feed":s[0].controller._feed=True
    if why=="dump":s[0].dumping=True
    if why=="phase":s[0].cycle_v2.phase=CyclePhase.SCORE
    assert not step(500)[0] and not prior


@pytest.mark.parametrize("side",[-1,1])
def test_intake_obstruction_releases_on_open_carpet_after_one_second(side):
    e,d,p,s,prior,step=setup(side*CENTER,check_fold=True)
    s[0].controller.compact_feeder_ready=False
    for tick in range(592,602):
        held,cmd=step(tick)
        assert held and cmd[4]<0
    held,cmd=step(602)
    assert not held and cmd[4]>0 and not step(603)[0]
    assert e.report()["fold_blocks"]==1 and e.fallback==1 and len(prior)==1
    assert [v["kind"] for v in d[0].events]==["exit_choice","trench_fold_blocked","exit_fallback"]


def test_brief_clogs_and_missed_samples_do_not_cancel_a_good_trench_choice():
    e,_,p,s,prior,step=setup(CENTER,check_fold=True)
    c=s[0].controller
    c.compact_feeder_ready=False
    for tick in [*range(50,58),*range(59,67)]:
        assert step(tick)[0]
    c.compact_feeder_ready=True
    assert step(67)[0]
    c.compact_feeder_ready=False
    for tick in range(68,76):
        assert step(tick)[0]
    c.compact_feeder_ready=True
    c.intake_extension=c.container_extension=0.
    assert step(76)[1][1]>.6
    assert e.report()["fold_blocks"]==0 and not e.fallback and len(prior)==1


def test_never_switch_in_slot_or_on_old_profile():
    for enabled in (False,True):
        e,_,p,s,prior,step=setup(CENTER,check_fold=enabled)
        s[0].controller.compact_feeder_ready=False
        assert step(0)[0]
        if enabled:
            p[0,1]=-4.35/8
        for tick in range(1,20):
            assert step(tick)[0]
        assert e.fallback==0
        assert ("fold_blocks" in e.report())==enabled


def test_field_side_release_after_unproductive_alignment():
    e,d,p,s,prior,step=setup()
    assert step(500)[0]
    assert not step(543)[0] and e.fallback==1
    assert not step(550)[0] and len(prior)==1


@pytest.mark.parametrize("load,clear,offer", [(2,True,True),(2,False,False),(3,True,False),(0,False,False)])
def test_retained_fuel_uses_real_fold_clearance(load, clear, offer):
    e,d,p,s,prior,step=setup(CENTER,check_fold=True)
    d[0].release_clock = object()
    c=s[0].controller
    c.magazine=list(range(load))
    c.compact_feeder_ready=clear
    held,cmd=step(600)
    assert bool(held) == offer and len(prior)==int(offer)
    if held:
        assert cmd[4] < 0 and cmd[1] < .5
        c.container_extension=c.intake_extension=0.
        assert step(601)[1][1]>.6 and len(c.magazine)==2


@pytest.mark.parametrize("side",[-1,1])
def test_treat_a_ferry_at_the_far_mouth_as_unavailable_before_entry(side):
    # Main 60, 31.5 s. Brake zone continued beyond the old offer check.
    e,d,p,s,prior,step=setup(side*1.625,check_mouth=True)
    p[1,:2]=np.array([side*2.82,-1.32])/8
    assert not step(315)[0] and not prior
    p[1,1]=-.50/8
    assert step(316)[0] and len(prior)==1
    p[1,1]=-1.32/8
    assert not step(317)[0] and e.fallback==1
    assert not step(318)[0] and len(prior)==1


def test_slow_mouth_check_preserves_normal_crossings_and_old_profiles():
    for enabled,v in [(False,0.),(True,1.)]:
        e,d,p,s,prior,step=setup(CENTER,check_mouth=enabled)
        p[1,:2]=[CENTER/8,-1.32/8]
        p[1,5]=v/4
        s[0].controller.container_extension=s[0].controller.intake_extension=0.
        assert step(10)[0] and len(prior)==1
        p[0,1]=-2.91/8
        p[1,5]=0
        held,cmd=step(15)
        assert held and cmd[1]==0 and cmd[4]<0 and not e.fallback
        p[1,1]=-.4/8
        held,cmd=step(16)
        assert held and cmd[1]>0 and len(prior)==1


def test_egress_decision_is_one_real_ppo_option():
    import torch
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update
    from frc_rebuilt.rl.team_play import Coordination,WIDTH
    torch.set_num_threads(1)
    team=TeamPolicy(WIDTH)
    coord=Coordination(team,None,3,True)
    coord.state=np.zeros((3,WIDTH),np.float32)
    original=coord.state.copy()
    coord.choose_exit(1,1.2,1.0,False)
    sample,_,elapsed=coord.rows[0]
    assert elapsed==0 and sample.mask.nonzero().tolist()==[[1,3]]
    assert sample.state[1,43:45].sum()==2.
    assert np.array_equal(coord.state,original)
    coord.rows.append((team.act(coord.state,mask=np.zeros((3,4))),np.ones(3),1))
    rec=update(team,torch.optim.Adam(team.parameters()),coord.rows,epochs=1)
    assert rec["samples"]==1 and rec["ratio"]==pytest.approx(1.)
    assert coord.decisions["trench"]["offered"]==1
    coord.explore=False
    assert coord.choose_exit(1,1.5,1.6,False)
    assert len(coord.rows)==2


def test_folded_approaches_clear_both_supports_with_swerve_limits():
    """Replay 120 approaches without contact, tire slip, traffic or FUEL."""
    from itertools import product
    import math
    from frc_rebuilt.competition_robot import (
        BLUE_TRENCH_CLEAR_X_MAX_M, BUMPER_CENTER_X_M, BUMPER_OUTER_HALF_M,
        CompetitionRobotController, DRIVER_CONTROL_DT_S as dt,
    )
    from frc_rebuilt.rl.team_trench import HOME, NEUTRAL, CLEARANCE

    def cross(x,y,theta):
        _,_,pose,slots,_,step=setup(x)
        pose[1:,0]=-math.copysign(2.7,x)/8
        pose[1:,1]=0.
        # Keep the normal field-centric acceleration and steering slew limits.
        robot=CompetitionRobotController.__new__(CompetitionRobotController)
        robot._driver_field_velocity=np.zeros(2,np.float32)
        robot._driver_omega=0.
        robot.chassis_yaw=lambda: theta
        robot.drive_swerve=lambda *args: None
        for tick in range(75):
            pose[0,:7]=(x/8,y/8,math.sin(theta),math.cos(theta),
                        *(robot._driver_field_velocity/4),robot._driver_omega/6)
            if tick>=7:
                slots[0].controller.container_extension=slots[0].controller.intake_extension=0.
            if y>=NEUTRAL+CLEARANCE:
                return
            active,cmd=step(tick)
            assert active and cmd[4]<0, (tick,x,y,theta)
            for _ in range(round(.1/dt)):
                robot.drive(cmd[0],cmd[2],cmd[1])
                x+=float(robot._driver_field_velocity[0])*dt
                y+=float(robot._driver_field_velocity[1])*dt
                theta+=robot._driver_omega*dt
                if HOME-CLEARANCE<=y<NEUTRAL+CLEARANCE:
                    # The bumper extends farther aft of the robot pose origin.
                    extent=(BUMPER_OUTER_HALF_M*abs(math.sin(theta))+
                            (BUMPER_OUTER_HALF_M+abs(BUMPER_CENTER_X_M))*abs(math.cos(theta)))
                    margin=BLUE_TRENCH_CLEAR_X_MAX_M-CENTER-abs(abs(x)-CENTER)-extent
                    assert tick>=7 and margin>.15, (tick,x,y,theta,margin)
        pytest.fail(f"Did not clear the roof at {(x,y,theta)}")

    for x,sign,y,ang in product((1.6,2.5,3.1,3.35),(1,-1),(-5.4,-6.2,-7.15),
                                (-2.8,-1.5,0.,1.57,2.5)):
        cross(sign*x,y,ang)
