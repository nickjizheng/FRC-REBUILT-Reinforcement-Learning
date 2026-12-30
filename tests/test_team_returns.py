"""Mirrored measured approach conflicts and PPO choice bookkeeping."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from frc_rebuilt.rl.team_play import Coordination, WIDTH
from frc_rebuilt.rl.team_ppo import TeamPolicy, update
from frc_rebuilt.rl.team_returns import ReturnTraffic
from frc_rebuilt.rl.team_tempo import Traffic, Profile
from frc_rebuilt.rl.team_windows import cycle_prior, CHANNELS


def scene(side=1, accept=True):
    xy=np.array([[1.48,-1.72],[.21,-1.46],[2.46,-1.99]])
    pose=np.zeros((3,WIDTH),np.float32)
    pose[:,:2]=xy/8
    pose[:,0]*=side
    pose[:,8]=np.array([10,30,17])/64
    pose[:,15]=1.
    d=[NS(phase="return",events=[],starts=1275,handoff_x=float(p[0])) for p in pose]
    s=[NS(dumping=False,controller=NS(_feed=False,magazine=range(10))) for _ in range(3)]
    ctrl=ReturnTraffic()
    a=np.array([[0.,-.62,.2,-1.,1.,-1.,-1.],[.7,-.3,.1,-1.,1.,-1.,-1.],
                [-.68,-.28,-.2,-1.,1.,-1.,-1.]],np.float32)
    a[:,0]*=side
    blocked=np.zeros(3,bool)
    requests=[]
    def choose(i, direction, cost):
        requests.append((i,direction,cost))
        return accept
    def step(tick=1275):
        sent=a.copy()
        mask=ctrl.apply(s,d,Traffic(pose,horizon=1.25),sent,tick,blocked,choose)
        assert not (mask & blocked).any()
        np.testing.assert_array_equal(sent[~mask],a[~mask])
        np.testing.assert_array_equal(sent[:,2:],a[:,2:])
        assert np.isfinite(sent).all() and abs(sent).max()<=1
        return mask,sent
    return step,ctrl,pose,d,s,a,blocked,requests


@pytest.mark.parametrize("side",[-1,1])
def test_131_aligned_robot_keeps_priority_and_inner_robot_can_choose_open_side(side):
    step,ctrl,p,d,s,a,b,requests=scene(side)
    mask,out=step()
    assert mask.tolist()==[False,True,True]
    assert out[1,0]*side<-.3 and out[1,1]>=0
    assert out[2,0]==0 and out[2,1]>=0
    assert len(requests)==1 and requests[0][:2]==(1,-side)
    assert ctrl.report()["offers"]==ctrl.report()["switched"]==ctrl.report()["yields"]==1
    p[0,1]=-3.5/8
    p[1,0]=-side*1.25/8
    mask,out=step(1276)
    assert mask.tolist()==[False,True,False] and ctrl.report()["cleared"]==1
    assert d[1].handoff_x==p[1,0] and out[1,0]*side<=0
    assert not step(1277)[0].any()


@pytest.mark.parametrize("reason",["trip","phase","override","timeout","obstacle","feed"])
def test_aborted_switch_never_retargets_a_return(reason):
    step,ctrl,p,d,s,a,b,requests=scene()
    assert step()[0][1]
    old=d[1].handoff_x
    p[1,0]=-1.10/8
    if reason=="trip":d[1].starts+=1
    if reason=="phase":d[1].phase="shoot"
    if reason=="override":b[1]=True
    if reason=="obstacle":p[0,0]=-.8/8
    if reason=="feed":s[1].controller._feed=True
    assert not step(1301 if reason=="timeout" else 1276)[0][1]
    assert d[1].handoff_x==old and ctrl.report()["cleared"]==0
    assert ctrl.switch is None


def test_option_is_rejectable_and_does_not_repeat_at_10hz():
    step,ctrl,p,d,s,a,b,requests=scene(accept=False)
    for t in range(1275,1300):
        mask,out=step(t)
        assert not mask[1]
    assert len(requests)==1
    assert ctrl.report()["switched"]==0


@pytest.mark.parametrize("why",["dump","feed","command","override","too_late","ramp","unloaded",
                               "convoy","approaching","opposite_busy","not_return"])
def test_no_lane_change_when_unsafe_or_unneeded(why):
    step,ctrl,p,d,s,a,b,requests=scene()
    if why=="dump":s[1].dumping=True
    if why=="feed":s[1].controller._feed=True
    if why=="command":a[1,5]=1
    if why=="override":b[1]=True
    if why=="ramp":p[1,1]=-2.25/8
    if why=="unloaded":s[1].controller.magazine=[0]
    if why=="convoy":p[[0,2],5]=-.32
    if why=="approaching":p[1,5]=-.42
    if why=="opposite_busy":p[0,0]=-1.48/8
    if why=="not_return":d[1].phase="collect"
    mask,_=step(1530 if why=="too_late" else 1275)
    assert not mask[1] and not requests


def test_do_not_cross_a_peer_and_cancel_on_new_obstacle_or_timeout():
    step,ctrl,p,d,s,a,b,requests=scene()
    assert step()[0][1]
    p[0,:2]=np.array([-.8,-1.55])/8
    assert not step(1276)[0][1]
    step,ctrl,p,d,s,a,b,requests=scene()
    assert step()[0][1]
    assert not step(1310)[0][1]
    assert len(requests)==1
    step,ctrl,p,d,s,a,b,requests=scene()
    p[0,:2]=np.array([.45,-1.6])/8
    assert not step()[0][1]


def test_no_yield_between_separated_returners_or_with_existing_override():
    for scenario in ("progress","behind","open","structure","protected","rear"):
        step,ctrl,p,d,s,a,b,requests=scene(accept=False)
        if scenario=="progress":p[0,1]=-3.5/8
        if scenario=="behind":p[2,1]=.25/8
        if scenario=="open":a[2,0]=.7
        if scenario=="structure":p[2,1]=-2.72/8
        if scenario=="protected":b[2]=True
        if scenario=="rear":p[1,:2]=np.array([2.5,-.9])/8
        assert not step()[0][2]


def test_return_option_trains_only_the_offered_robot_and_has_zero_elapsed_time():
    torch.manual_seed(1)
    model=TeamPolicy(WIDTH)
    coord=Coordination(model,None,3,True)
    coord.state=scene()[2]
    before=coord.state.copy()
    coord.choose_return(1,-1,.65)
    np.testing.assert_array_equal(before,coord.state)
    assert len(coord.rows)==1
    sample,_,elapsed=coord.rows[0]
    assert elapsed==0 and sample.mask[1].tolist()==[False,False,False,True]
    assert not sample.mask[[0,2]].any()
    assert sample.state[1,41:45].tolist()==[0,1,1,0]
    assert sample.state[1,45]==-1
    assert sample.prior_logits[1,2]>0
    assert coord.decisions["return_side"]["offered"]==1
    assert update(model,torch.optim.Adam(model.parameters()),coord.rows,epochs=1)["ratio"]==pytest.approx(1.)
    coord=Coordination(model,None,3,False)
    coord.state=before
    with torch.no_grad():
        model.options.bias[2]=-6.
    assert not coord.choose_return(1,-1,.65)
    assert not coord.rows


def test_busy_final_return_budget_never_changes_an_earlier_closed_window():
    features=np.zeros(len(CHANNELS),np.float32)
    for name,v in (("announced",1),("load",25/64),("return",.62)):
        features[CHANNELS.index(name)]=v
    p=scene()[2]
    p[1,:2]=(.18,0.)
    p[2,0]=-.2
    p[0,:2]=(.19,-.4)
    def prior(t,busy):
        return cycle_prior(-3.,"leave",p,1,features,t,"blue",True,traffic_budget=busy)
    assert prior(1430,True)>prior(1430,False)
    assert prior(900,True)==prior(900,False)
    p[0,15:17]=[0,1]
    p[0,1]=-.7
    assert prior(1440,True)>prior(1440,False)
    p[0,0]=-.22
    assert prior(1440,True)==prior(1440,False)


def test_return_trial_requires_real_traffic_and_clock_inputs():
    with pytest.raises(ValueError):
        Profile(139,.7,return_traffic=True)
    with pytest.raises(ValueError):
        Profile(139,.7,loaded_lip=True)
    valid=Profile(139,.7,return_traffic=True,spacing=True,window_advice=True,
                  cycle_budget=True,adaptive_cycle=True,yield_crossing=True,
                  loaded_lip=True,trench_escape=True)
    assert valid.record()["return_traffic"]
    assert "return_traffic" not in Profile(131,.7).record()


def _last_return(monkeypatch, side=1, accept=True, enabled=True):
    """Measured pre-action poses, velocities and loads at 142.0 s in half228-10344."""
    monkeypatch.setenv("FRC_RETURN_SPLIT", "1" if enabled else "0")
    ctrl=ReturnTraffic()
    xy=np.array([[1.90024,-1.86430],[.47807,-2.24714],[2.26949,-.35663]])
    vel=np.array([[-1.03164,-.22874],[.25266,.11581],[.96483,-.01417]])
    xy[:,0]*=side
    vel[:,0]*=side
    slots=[NS(controller=NS(magazine=range(load),_feed=False),dumping=False)
           for load in (48,48,24)]
    d=[NS(phase="return",starts=t,events=[],handoff_x=float(p[0]/8))
       for t,p in zip((1406,1415,1420),xy)]
    calls=[]
    blocked=np.zeros(3,bool)
    def step(tick=1420):
        before=np.array([[-.33,-.20,0.,-1.,1.,-1.,-1.],[.05,.04,.75,-1.,1.,-1.,-1.],
                         [-.67,-.76,.73,-1.,1.,-1.,-1.]])
        before[:,0]*=side
        n=len(slots)
        before=before[-n:]
        cmd=before.copy()
        mask=ctrl.apply(slots,d,NS(xy=xy[-n:],velocity=vel[-n:]),cmd,tick,blocked[-n:],
                        lambda *args:calls.append(args) or accept)
        np.testing.assert_array_equal(cmd[~mask],before[~mask])
        np.testing.assert_array_equal(cmd[:,2:],before[:,2:])
        return mask,cmd
    return ctrl,xy,vel,slots,d,calls,blocked,step


@pytest.mark.parametrize("side",[-1,1])
def test_wider_choice_for_last_loaded_return(monkeypatch,side):
    baseline=_last_return(monkeypatch,side,enabled=False)
    assert not baseline[-1]()[0].any() and not baseline[5]
    ctrl,xy,vel,slots,d,calls,blocked,step=_last_return(monkeypatch,side)
    mask,cmd=step()
    assert mask.tolist()==[False,False,True]
    assert calls==[(2,-side,pytest.approx((2.26949+1.15)/1.45))]
    assert cmd[2,0]*side<-.5 and cmd[2,1]>=0
    assert d[2].events[-1]["triple_split"]
    old=d[2].handoff_x
    # A short coast back out past the offer radius can precede reversal.
    xy[2,0]=side*2.64
    assert step(1423)[0][2] and d[2].handoff_x==old
    xy[2,0]=-1.08*side
    vel[2,0]=-side*.4
    assert step(1449)[0][2] and d[2].handoff_x==pytest.approx(-1.08*side/8)
    assert ctrl.switch is None and ctrl.report()["cleared"]==1


@pytest.mark.parametrize("why",["pair","collecting","separate","light","fast","opposite",
                                "no_gap","ramp","late","coast","blocked","crossing"])
def test_no_early_split_outside_loaded_merge(monkeypatch,why):
    ctrl,xy,vel,s,d,calls,b,step=_last_return(monkeypatch)
    if why=="pair":
        d.pop(0)
        s.pop(0)
    if why=="collecting": d[1].phase="collect"
    if why=="separate": d[0].starts=1370
    if why=="light": s[2].controller.magazine=range(4)
    if why=="fast": vel[:2,1]=-.8
    if why=="opposite": xy[1,0]*=-1
    if why=="no_gap": xy[0,1]=-.9
    if why=="ramp": xy[2,1]=-2.25
    if why=="late":
        for driver in d:driver.starts+=60
    if why=="coast":
        xy[2,0]=2.59
        vel[2,0]=1.6
    if why=="blocked": b[2]=True
    if why=="crossing": vel[0,1]=1.
    assert not step(1480 if why=="late" else 1420)[0].any() and not calls


@pytest.mark.parametrize("why",["reject","timeout","obstacle","feed"])
def test_wider_split_is_vetoable_and_aborts_on_conflict(monkeypatch,why):
    ctrl,xy,vel,s,d,calls,b,step=_last_return(monkeypatch,accept=why!="reject")
    old=d[2].handoff_x
    assert bool(step()[0][2])==(why!="reject")
    if why=="obstacle": xy[0]=[-.75,-1.5]
    if why=="feed": s[2].controller._feed=True
    assert not step(1452 if why=="timeout" else 1421)[0][2]
    assert ctrl.switch is None and d[2].handoff_x==old and len(calls)==1
