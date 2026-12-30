"""Recreate the measured split opportunity between queue attempts on #227."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl.team_returns import ReturnTraffic
from frc_rebuilt.rl.team_ramp_queue import RampQueue


def conflict(side=1, *, accept=True):
    poses = np.zeros((3, 30))
    poses[:, :2] = np.array([[1.51, -.96], [1.64, -2.65], [-2., -7.05]])/8
    poses[:, 0] *= side
    poses[1, 4:6] = [-.10*side/4, -.30/4]
    poses[:, 8] = np.array([14, 40, 51])/8
    drivers = [NS(phase=phase, starts=900, events=[], path=[], handoff_x=p[0])
               for phase, p in zip(("return","return","shoot"), poses)]
    slots = [NS(controller=NS(_feed=False, magazine=range(round(p[8]*8))), dumping=False)
             for p in poses]
    cmd = np.array([[0.,-.24,0.,-1.,1.,-1.,-1.],
                    [-.27*side,.45,0.,-1.,1.,-1.,-1.],
                    [0.,0.,0.,-1.,1.,-1.,-1.]])
    queue = RampQueue(assist=True, reset_approach=True)
    queue.active = (1045, (1, 0))
    queue.assisting = True
    queue.previous = 1056
    ret = ReturnTraffic()
    offers = []
    blocked = np.zeros(3, bool)
    def step(tick=1057, *, enabled=True):
        sent = cmd.copy()
        changed = queue.apply(slots,drivers,poses,sent,tick,blocked)
        traffic = NS(xy=poses[:,:2]*8, velocity=poses[:,4:6]*4)
        result = ret.apply(slots, drivers, traffic, sent, tick, blocked|changed,
                           lambda *args: offers.append(args) or accept,
                           expired_pair=queue.expired_pair if enabled else None)
        np.testing.assert_array_equal(sent[:,3:],cmd[:,3:])
        np.testing.assert_array_equal(sent[~(result|changed)],cmd[~(result|changed)])
        return result, sent
    return poses, drivers, slots, cmd, queue, ret, offers, blocked, step


@pytest.mark.parametrize("side",[-1,1])
@pytest.mark.parametrize("accept",[False, True])
def test_timeout_gives_only_the_follower_a_rejectable_choice(side, accept):
    p,d,s,a,q,r,offers,b,step = conflict(side,accept=accept)
    mask,sent = step()
    assert q.expired_pair == (1,0)
    assert len(offers)==1 and offers[0][:2]==(0,-side)
    assert mask.tolist()==[accept,False,False]
    assert d[0].events[-1]["after_queue"] is True
    if accept:
        assert sent[0,0]*side < 0
        assert d[0].handoff_x == p[0,0]
    step(1058)
    assert q.expired_pair is None and len(offers)==1


@pytest.mark.parametrize("case", ["default","near","moving","forward","blocked","feed","empty",
                                  "not_return","occupied","expired","unsafe","late","opposite_exit"])
def test_queue_timeout_never_overrides_traffic_or_forces_a_switch(case):
    p,d,s,a,q,r,offers,b,step = conflict()
    if case=="near": p[0,1]=-1.37/8
    if case=="moving": p[1,5]=-.52/4
    if case=="forward": a[1,1]=-.4
    if case=="blocked": b[0]=True
    if case=="feed": s[1].controller._feed=True
    if case=="empty": s[0].controller.magazine=[1,2]
    if case=="not_return": d[1].phase="shoot"
    if case=="occupied": p[2,1]=-4./8
    if case=="expired": q.previous=1054
    if case=="unsafe":
        # An unrelated collecting robot invalidates the two-robot queue.
        # A third returner or shooter also enables the pre-existing route offer.
        d[2].phase="collect"
        p[2,:2]=[1.1/8,-3.80/8]
    if case=="opposite_exit": d[2].phase="exit"
    if case=="late": q.previous=1499; q.active=(1488,(1,0))
    mask,_=step(1500 if case=="late" else 1057, enabled=case!="default")
    assert not mask.any() and not offers
