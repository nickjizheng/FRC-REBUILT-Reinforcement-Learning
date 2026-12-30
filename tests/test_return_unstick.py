from types import SimpleNamespace as NS
import math
import numpy as np
import pytest

from frc_rebuilt.rl.return_unstick import ReturnUnstick


def field(side=1, *, far=False):
    pose = np.zeros((3, 22))
    x, y, heading = (3.33*side, 3.33, 0.) if far else (1.31*side, -2.53, -.54*side)
    pose[:, :2] = np.array([(x, y), (-2.*side, 0.), (-3.*side, -5.)])/8.
    pose[0, 2:4] = math.cos(heading), math.sin(heading)
    pose[:, 8] = 28/8.
    drivers = [NS(phase="return" if i==0 else "collect", starts=0, path=[], events=[])
               for i in range(3)]
    slots = [NS(dumping=False,controller=NS(_feed=False,chassis_pose=lambda: (None,(1.,0.,0.,0.))))
             for _ in range(3)]
    cmd = np.tile(np.array([-.76*side if far else .24*side,-.72,-.60,-1.,1.,-1.,-1.]),(3,1))
    d = drivers[0]
    d.path = [[i, "return", x, y, 28, 0, 0, *cmd[0]] for i in range(40)]
    guard = ReturnUnstick(3)
    def step(tick, blocked=False):
        action = cmd.copy()
        mask = guard.apply(slots,drivers,pose,action,tick,np.array([blocked,False,False]))
        assert not mask[1:].any() and np.array_equal(action[1:],cmd[1:])
        assert np.array_equal(action[:,3:],cmd[:,3:])
        if not mask[0]:
            assert np.array_equal(action,cmd)
        return action[0,:3] if mask[0] else None
    return guard, d, slots[0], pose, cmd, step


@pytest.mark.parametrize("side",[-1,1])
def test_retry_backs_off_aligns_then_crosses_existing_lane(side):
    g,d,_,pose,_,step=field(side)
    a=step(40)
    assert a[1]>0 and a[2]==0
    pose[0,1]=-1.94/8.
    a=step(41)
    assert a[0]*side>0 and a[2]*side<0
    pose[0,0]=side*1.52/8.
    pose[0,2:4]=1.,0.
    assert step(42)[1]<0
    pose[0,1]=-3.73/8.
    assert step(43) is None
    assert g.report()["bump"]==1 and g.report()["cleared"]==1
    assert d.events[-1]["reason"]=="clear"


@pytest.mark.parametrize("side",[-1,1])
def test_far_trench_is_straight_no_turn_and_terminates(side):
    g,d,_,p,_,step=field(side,far=True)
    assert np.allclose(step(40),(0.,-.58,0.))
    p[0,1]=2.45/8.
    assert step(41) is None
    assert g.report()["trench"]==1


@pytest.mark.parametrize("far",[False,True])
@pytest.mark.parametrize("case",["safety","feeding","dumping","firing","low","moving","progress","gap",
                                 "idle","past_phase","phase","tilt","peer","closing","second_peer"])
def test_no_interference(far,case):
    g,d,slot,p,a,step=field(far=far)
    if case=="feeding": slot.controller._feed=True
    if case=="dumping": slot.dumping=True
    if case=="firing": a[0,5]=1.
    if case=="low": p[0,8]=2/8
    if case=="moving": p[0,5]=-.19
    if case=="progress": d.path[-5][3]+=.5
    if case=="gap": d.path[-5][0]-=1
    if case=="idle":
        for r in d.path:r[7:10]=[0.,0.,0.]
    if case=="past_phase": d.path[-2][1]="collect"
    if case=="phase": d.phase="exit"
    if case=="tilt": slot.controller.chassis_pose=lambda: (None,(.83,.55,0.,0.))
    if case=="peer": p[1,:2]=p[0,:2]+np.array([0.,1.20/8])
    if case=="closing":
        p[1,:2]=p[0,:2]+np.array([-2.4/8,0.])
        p[1,4]=.65
    if case=="second_peer":p[2,:2]=p[0,:2]+np.array([0.,-1.45/8])
    assert step(40,blocked=case=="safety") is None
    assert not d.events


@pytest.mark.parametrize("case",["peer","mask","time_gap","phase","trip","feed","tilt"])
def test_active_rechecks_all_safety_and_cannot_resume(case):
    g,d,slot,p,a,step=field()
    assert step(40) is not None
    if case=="peer": p[2,:2]=p[0,:2]+np.array([0.,1.1/8])
    if case=="phase": d.phase="collect"
    if case=="trip": d.starts=41
    if case=="feed": slot.controller._feed=True
    if case=="tilt": slot.controller.chassis_pose=lambda: (None,(.83,.55,0.,0.))
    assert step(42 if case=="time_gap" else 41,blocked=case=="mask") is None
    assert g.report()["aborted"]==1


@pytest.mark.parametrize("far",[False,True])
def test_timeout_never_rearms_during_same_return(far):
    g,d,s,p,cmd,step=field(far=far)
    count=0
    for t in range(40,142):
        count+=step(t) is not None
        d.path.append([t,"return",p[0,0]*8,p[0,1]*8,28,0,0,*cmd[0]])
    assert 0<count<=16
    assert g.report()["timeouts"]==1


def test_square_or_active_queue_keeps_its_command():
    _,d,_,p,_,step=field()
    d.events.append(dict(kind="ramp_assist",t=34))
    assert step(40) is None
    d.events.append(dict(kind="ramp_assist_end",t=40))
    p[0,2:4]=1.,0.
    assert step(40) is None
