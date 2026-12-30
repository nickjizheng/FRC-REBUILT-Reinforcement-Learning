"""A released shooter must not obstruct incoming traffic on its way out."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl.exit_priority import ExitPriority


def case(side=1):
    pose=np.zeros((3,12))
    # At 133.5s of Credit 132, robot 0 has just released, 2 is coming home.
    pose[:,:2]=np.array([(1.62*side,-5.68),(-1.48*side,-1.1),(1.53*side,-3.7)])/8
    pose[:,2]=1
    pose[2,5]=-.16
    slots=[NS(dumping=False,controller=NS(_feed=False,magazine=[0]*n,
                chassis_pose=lambda: (None,(1.,0.,0.,0.)))) for n in [0,47,35]]
    drivers=[NS(phase=s,starts=1335,handoffs=1,events=[]) for s in ['exit','return','return']]
    active=ExitPriority(3)
    prior=np.zeros(3,bool)
    def step(t):
        cmd=np.array([[.08,.64,.32,-1.,1.,-1.,-1.],[.03,-.7,0.,-1.,1.,-1.,-1.],[.02,-.44,.2,-1.,1.,-1.,-1.]])
        cmd[0,0]=-.08*side
        old=cmd.copy()
        mask=active.apply(slots,drivers,pose,cmd,t,prior)
        assert not mask[1:].any() and np.array_equal(old[1:],cmd[1:])
        assert np.array_equal(old[:,3:],cmd[:,3:])
        return mask[0],cmd[0,:3]
    return pose,slots,drivers,active,prior,step


@pytest.mark.parametrize('side',[-1,1])
@pytest.mark.parametrize('n',[0,1,2,12])
def test_step_off_oncoming_bump_and_rejoin_when_clear(side,n):
    p,s,d,a,b,step=case(side)
    s[0].controller.magazine=[0]*n
    held,move=step(1335)
    assert held and move[0]*side>.4 and move[1]<=0 and move[2]==0
    p[0,0]=side*2.52/8
    assert step(1336)[0]
    p[0,0]=side*2.99/8
    assert step(1337)[0]  # Original command must not cut back in.
    p[2,1]=-5.6/8
    d[2].phase='shoot'
    assert step(1338)[0]
    p[2,0]=0.
    assert not step(1339)[0]
    assert a.report()['starts']==1


@pytest.mark.parametrize('mode',['busy','other_side','away','tilt','feed','dump','opening','on_ramp',
                                 'turning','guide','no_peer','departing'])
def test_yield_no_unsafe_crossing_or_interference(mode):
    p,s,d,a,b,step=case()
    if mode=='busy':p[1,:2]=(2.62/8,-5.7/8)
    if mode=='other_side':p[2,0]=-1.52/8
    if mode=='away':p[2,1]=0.
    if mode=='tilt':s[0].controller.chassis_pose=lambda: (None,(1.,.1,0.,0.))
    if mode=='feed':s[0].controller._feed=True
    if mode=='dump':s[0].dumping=True
    if mode=='opening':d[0].handoffs=0
    if mode=='on_ramp':p[0,1]=-.49
    if mode=='turning':d[0].phase='shoot'
    if mode=='guide':b[0]=True
    if mode=='no_peer':d[2].phase='exit'
    if mode=='departing':p[2,5]=.5
    held,m=step(1335)
    if mode=='busy':
        assert held and m[0]<=0 and m[1]<=0
    else:
        assert not held and np.allclose(m,[-.08,.64,.32])


def test_third_robot_entering_escape_line_cancels_slide():
    p,s,d,a,b,step=case()
    assert step(1335)[1][0]>.4
    p[1,:2]=(2.85/8,-3.65/8)
    p[1,5]=-.48
    held,m=step(1336)
    assert held and m[0]<=0 and m[1]<=0
    assert not step(1365)[0]


def test_no_sideways_push_across_teammate_already_alongside():
    p,s,d,a,b,step=case()
    p[2,:2]=(2.14/8,-4.65/8)
    held,m=step(1335)
    assert held and m[0]<0 and m[1]<=0


def test_newly_emptied_robot_makes_room_for_nearby_shooter():
    p,s,d,a,b,step=case()
    d[2].phase='shoot'
    p[2,1]=-5.24/8
    p[0,1]=-6.29/8
    assert step(1336)[1][0]>.4


@pytest.mark.parametrize("side",[-1,1])
def test_clear_outside_shoulder_allows_lane_choice_without_turning_back(side):
    p,s,d,a,b,step=case(side)
    assert step(1335)[0] and a.defer[0]
    p[0,0]=2.37*side/8
    assert step(1336)[0] and a.defer[0]
    p[0,0]=2.97*side/8
    held,cmd=step(1337)
    assert held and not a.defer[0] and cmd[0]*side>=0.
    p[1,:2]=(side*3.12/8,-5.04/8)
    assert step(1338)[0] and a.defer[0]
    p[2,0]=0.
    assert not step(1339)[0] and not a.defer[0]


def test_sprint_243_does_not_reenter_occupied_lane_on_timer():
    p,s,d,a,b,step=case()
    assert step(1335)[0]
    p[0,:4]=[2.91/8,-5.86/8,.8,.6]
    p[2,:2]=[1.31/8,-5.41/8]
    d[2].phase='shoot'
    for t in range(1336,1370):
        held,cmd=step(t)
        assert held and cmd[0]>=0. and 0.<cmd[2]<=.5
    assert a.report()['starts']==1 and a.report()['timeouts']==0
    d[2].phase='exit'
    assert not step(1370)[0]


def test_protection_requires_clearance_and_is_bounded():
    p,s,d,a,b,step=case()
    p[0,2:4]=[.8,.6]
    p[2,1]=-4.75/8
    assert step(1335)[1][2]==0.
    p[0,0]=2.95/8
    assert not step(1396)[0]


@pytest.mark.parametrize("phase,feed,tick,expected",[
    ("return",False,835,True), ("shoot",True,835,True), ("shoot",False,835,False),
    ("shoot",False,921,False), ("shoot",False,1045,True), ("shoot",False,1051,True)])
def test_sprint_244_yields_for_arrival_and_active_work_not_a_closed_window(phase,feed,tick,expected):
    p,s,d,a,b,step=case()
    s[2].stage_d_first_inactive="blue"
    p[2,1]=-5.18/8
    d[2].phase=phase
    s[2].controller._feed=feed
    held,_=step(tick)
    assert bool(held)==expected
