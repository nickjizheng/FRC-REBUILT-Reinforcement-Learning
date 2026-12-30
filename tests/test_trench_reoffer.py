"""A blocked departure may revisit the existing policy once on flat carpet."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_egress import Egress, CENTER, Exit


def scene(monkeypatch,first=True,second=True,enabled=True,side=-1):
    if enabled:monkeypatch.setenv("FRC_TRENCH_REOFFER","1")
    else:monkeypatch.delenv("FRC_TRENCH_REOFFER",raising=False)
    e=Egress(3,check_mouth=True,check_fold=True,oncoming=True)
    d=[NS(phase="exit" if not i else "collect",handoffs=2,events=[],path=[],
          release_clock=object()) for i in range(3)]
    p=np.zeros((3,30),np.float32)
    p[:,2]=1.
    p[:,:2]=np.array([(side*2.52,-5.53),(0.,.5),(1.,-.5)])/8.
    c=NS(magazine=[27],_feed=False,compact_feeder_ready=True,
         container_extension=1.,intake_extension=1.)
    s=[NS(controller=c,dumping=False,cycle_v2=NS(phase=CyclePhase.LEAVE)) for _ in d]
    calls=[]
    def choose(*args):
        calls.append(args)
        return first if len(calls)==1 else second
    def step(t,*,defer=False):
        cmd=np.tile([.22,.45,.13,-1.,1.,-1.,-1.],(3,1))
        before=cmd.copy()
        mask=e.apply(NS(choose_exit=choose),s,d,p,cmd,t,defer=[defer,False,False])
        np.testing.assert_array_equal(cmd[~mask],before[~mask])
        return mask[0],cmd[0]
    def history(t):
        x,y=p[0,:2]*8
        d[0].path=[[j,"exit",x,y] for j in range(t-8,t)]
    assert bool(step(732)[0])==first
    p[0,:2]=[side*3.21/8,-5.50/8]
    if first:
        p[1,:2]=[side*2.92/8,-.65/8]
        assert not step(750)[0]
        assert d[0].events[-2]["kind"]=="trench_mouth_abort"
    p[0,:2]=[side*2.99/8,-5.54/8]
    p[1,:2]=[side*1.52/8,-5.28/8]
    history(788)
    return e,d,p,s,c,calls,step,history


@pytest.mark.parametrize("first,second",[(True,True),(True,False),(False,True),(False,False)])
@pytest.mark.parametrize("side",[-1,1])
def test_one_fresh_choice_after_stall(monkeypatch,first,second,side):
    e,d,p,s,c,calls,step,history=scene(monkeypatch,first,second,side=side)
    take,cmd=step(788)
    assert len(calls)==2 and bool(take)==second
    assert calls[1][0]==0 and calls[1][2]>0
    assert d[0].events[-1]["kind"]=="exit_choice" and d[0].events[-1]["reoffer"]
    if second:
        assert cmd[4]<0 and not e.active[0].crossing
        p[0,0]=side*CENTER/8
        c.container_extension=0.
        assert step(789)[0] and not e.active[0].crossing
        c.intake_extension=0.
        assert step(790)[1][1]>.6 and e.active[0].crossing
        p[0,1]=-2.35/8
    else:
        for t in range(789,910):
            history(t)
            assert not step(t)[0]
        assert len(calls)==2
        p[0,:2]=[side*1.52/8,-2.35/8]
    d[0].phase="collect"
    assert not step(915)[0]
    report=e.report()
    assert report["choices"]==2 and report["reoffers"]==1
    assert report["selected_trench"]==int(first)+int(second)
    assert report["completed_s"]["trench" if second else "bump"]==[18.3]


@pytest.mark.parametrize("why",["off","wait","deferred","feed","dump","heavy","not_compact",
    "near","crossing","mouth","occupied","roof","wall","inboard","turn","speed",
    "history","gap","first_trip","no_clock","end","wrong_phase","reserved"])
def test_no_invalid_reoffer(monkeypatch,why):
    e,d,p,s,c,calls,step,history=scene(monkeypatch,enabled=why!="off")
    t={"wait":771,"end":1550}.get(why,788)
    if why=="feed":c._feed=True
    if why=="dump":s[0].dumping=True
    if why=="heavy":c.magazine=[1,2,3]
    if why=="not_compact":c.compact_feeder_ready=False
    if why=="near":p[1,:2]=[-1.74/8,-5.54/8]
    if why=="crossing":
        p[1,:2]=[-1.5/8,-5.54/8]
        p[1,4]=-.55
    if why=="mouth":p[1,:2]=[-CENTER/8,-1.22/8]
    if why=="occupied":p[1,:2]=[-CENTER/8,-4.1/8]
    if why=="roof":p[0,1]=-4.61/8
    if why=="wall":p[0,0]=-3.47/8
    if why=="inboard":p[0,0]=-1.45/8
    if why=="turn":p[0,6]=.2
    if why=="speed":p[0,4]=.19
    if why=="first_trip":d[0].handoffs=0
    if why=="no_clock":d[0].release_clock=None
    if why=="wrong_phase":s[0].cycle_v2.phase=CyclePhase.COLLECT
    if why=="reserved":e.active[1]=Exit(t-4,True,-CENTER)
    history(t)
    if why=="history":d[0].path[0][2]+=.4
    if why=="gap":d[0].path[-2][0]-=1
    assert not step(t,defer=why=="deferred")[0] and len(calls)==1
    if why=="off":assert "reoffers" not in e.report()


def test_no_third_choice_after_second_abort(monkeypatch):
    e,d,p,s,c,calls,step,history=scene(monkeypatch)
    assert step(788)[0]
    p[1,:2]=[-CENTER/8,-1.3/8]
    assert not step(789)[0]
    p[1,:2]=[0.,0.]
    history(900)
    assert not step(900)[0] and len(calls)==2 and e.report()["fallbacks"]==2


def test_a_blocked_reoffer_is_not_sampled_and_can_wait_for_clearance(monkeypatch):
    e,d,p,s,c,calls,step,history=scene(monkeypatch)
    p[1,:2]=[-CENTER/8,-1.3/8]
    assert not step(788)[0] and len(calls)==1
    p[1,:2]=[0.,0.]
    history(789)
    assert step(789)[0] and len(calls)==2
    # The servo gets the normal 4.2 seconds even though the previous
    # decision happened more than that long ago.
    assert step(830)[0] and not step(831)[0]
    history(890)
    assert not step(890)[0] and len(calls)==2


@pytest.mark.parametrize("reason",["fold","timeout"])
def test_does_not_reoffer_a_failed_fold_or_expired_approach(monkeypatch,reason):
    e,d,p,s,c,calls,step,history=scene(monkeypatch,first=False)
    # Model the first acceptance followed by an obstruction other than
    # a mouth abort. Neither is a reason to try the same maneuver again.
    e.active[0].choice=True
    if reason=="fold":
        c.compact_feeder_ready=False
        for tick in range(733,739):
            step(tick)
        c.compact_feeder_ready=True
    else:
        step(774)
    assert e.active[0].fallback
    history(884)
    assert not step(884)[0] and len(calls)==1
