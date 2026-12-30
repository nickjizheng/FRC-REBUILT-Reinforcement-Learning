from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.late_pickup import LatePickup
from frc_rebuilt.rl.team_pickup import PICKUP_INPUTS
from frc_rebuilt.rl.team_tempo import Traffic


def scene(x=1.,y=2.57):
    p=np.zeros((3,35),np.float32)
    p[:,:2]=np.array([(x,y),(-2.8,-2.5),(2.,-3.)])/8
    p[:,2]=1.
    image=np.zeros((3,5,160,160),np.float32)
    image[:,4]=1.
    # Left and inward from an outward-facing intake.
    image[0,:,95:103,49:57]=np.array([.9,.8,.1,.12,1.])[:,None,None]
    trial=LatePickup(3)
    cmd=np.tile(np.array([0.,.18,.1,1.,1.,-1.,-1.],np.float32),(3,1))
    drivers=[NS(phase='collect' if i==0 else 'return',starts=900,
                shift=NS(target=False,blocked=False),retry=0,escape_until=0,
                clearance_start=None,events=[],path=[],motion=[],loads=[12]*13)
             for i in range(3)]
    c=NS(_feed=False,chassis_pose=lambda:(None,(1.,0.,0.,0.)))
    slots=[NS(controller=c,dumping=False)]*3
    blocked=np.zeros(3,bool)
    base=cmd[:,:3].copy()
    def step(t):
        a=cmd.copy()
        state=np.zeros((3,PICKUP_INPUTS.stop+2))
        trial.apply(slots,drivers,dict(proprio=p,surround=image),a,t,Traffic(p),blocked,base,state)
        np.testing.assert_array_equal(a[:,3:],cmd[:,3:])
        np.testing.assert_array_equal(a[1:],cmd[1:])
        assert abs(a[:,:3]-base).max()<=.431
        return a[0,:3],state[0,PICKUP_INPUTS]
    return trial,drivers[0],slots[0],p,image,cmd,base,blocked,step


def test_dry_far_edge_backs_clear_before_steering_and_stops_on_pickup():
    trial,d,slot,p,img,cmd,base,blocked,step=scene()
    a,state=step(1100)
    assert a[1]<-.1 and abs(a[0])+abs(a[2])<.001
    assert not state.any()
    p[0,1]=2.07/8.
    a,state=step(1101)
    assert a[0]<0 and a[1]<0 and a[2]>.2
    assert state[4]<0 and state[5]<0 and state[6]>0
    img[0,4]=0.
    a,state=step(1102)
    np.testing.assert_array_equal(a,base[0])
    assert not state.any()
    img[0,4]=1.
    d.loads[-1]+=3
    np.testing.assert_array_equal(step(1103)[0],base[0])
    assert trial.report()['starts']==1
    assert trial.report()['backoff_robot_s']==.1 and trial.report()['patch_robot_s']==.1


@pytest.mark.parametrize('mode',['early','horn','other','home','inside','toward_home','tilt',
                                'blocked','retry','yield','dump','shoot','disabled','fold','busy',
                                'gain','peer','oncoming','above','far','moving_back','sweep'])
def test_skip_productive_or_unsafe_control(mode):
    trial,d,slot,p,img,cmd,base,blocked,step=scene()
    if mode=='early':d.starts=350
    if mode=='other':d.phase='return'
    if mode=='home':p[0,1]=-2.6/8
    if mode=='inside':p[0,1]=0.
    if mode=='toward_home':p[0,2]=-1.
    if mode=='tilt':slot.controller.chassis_pose=lambda:(None,(1.,.1,0.,0.))
    if mode=='blocked':blocked[0]=True
    if mode=='retry':d.retry=1
    if mode=='yield':d.clearance_start=(0.,)
    if mode=='dump':slot.dumping=True
    if mode=='shoot':slot.controller._feed=True
    if mode=='disabled':cmd[0,3]=-1.
    if mode=='fold':cmd[0,4]=-1.
    if mode=='busy':d.shift.blocked=True
    if mode=='gain':d.loads[-5]=10
    if mode=='peer':p[1,:2]=np.array([1.,1.])/8
    if mode=='oncoming':
        p[1,:2]=np.array([1.,.1])/8
        p[1,5]=.62
    if mode=='above':p[0,1]=3.08/8.
    if mode=='far':p[0,0]=3.62/8.
    if mode=='moving_back':p[0,5]=-.4
    if mode=='sweep':d.shift.target=True
    a,state=step(500 if mode=='early' else 1540 if mode=='horn' else 1100)
    np.testing.assert_array_equal(a,base[0])
    assert not state.any() and not d.events


def test_inward_guide_requires_visible_reachable_unclaimed_camera_evidence():
    trial,d,slot,p,img,cmd,base,blocked,step=scene(y=2.09)
    img[0,4]=0.
    np.testing.assert_array_equal(step(1100)[0],base[0])
    img[0,4]=1.
    p[1,:2]=np.array([-1.09,1.02])/8.
    np.testing.assert_array_equal(step(1101)[0],base[0])
    p[1,:2]=np.array([-2.8,-2.5])/8.
    a,state=step(1102)
    assert a[0]<0 and a[1]<0 and a[2]>.2
    assert state[6]>0


def test_never_stacks_bias_and_times_out_on_frozen_pose():
    trial,d,slot,p,img,cmd,base,blocked,step=scene()
    cmd[0,1]=-.1  # existing route prior
    for t in range(1100,1124):
        a,state=step(t)
        assert abs(a-cmd[0,:3]).max()<=.431
    assert trial.report()['timeouts']==1
    np.testing.assert_array_equal(a,cmd[0,:3])


@pytest.mark.parametrize('mode',['clear','mirrored','early','late','claimed','hidden','occupied','thin','better'])
def test_only_assist_near_hub_if_competitive_and_unclaimed(mode):
    sign=-1 if mode=='mirrored' else 1
    trial,d,slot,p,img,cmd,base,blocked,step=scene(sign*1.55,-2.18)
    p[1:,:2]=[[-.4,.4],[.4,.4]]
    img[0,:4]=0.
    yellow=np.array([.9,.8,.1,.12,1.])[:,None,None]
    img[0,:,68:76,47:55]=yellow
    if mode=='mirrored':img[0]=img[0,:,:,::-1].copy()
    if mode=='claimed':p[1,:2]=np.array((-.8,-1.8))/8
    if mode=='hidden':img[0,4]=0
    if mode=='occupied':img[0,3,68:80,60:68]=.42
    if mode=='thin':img[0,4,70:76,47:55]=0.
    if mode=='better':img[0,:,45:56,70:81]=yellow
    a,state=step(1050 if mode=='early' else 1460 if mode=='late' else 1333)
    if mode in ('clear','mirrored'):
        assert sign*a[0]<-.1 and a[1]>0 and sign*a[2]>.2
        assert sign*state[4]<0 and state[6]>.4
        assert trial.report()['hub_robot_s']==.1 and d.events[-1]['hub']
        d.loads.append(14)
        np.testing.assert_array_equal(step(1334)[0],base[0])
        assert trial.report()['next_tick_gain']==2
    else:
        np.testing.assert_array_equal(a,base[0])
        assert not state.any()
