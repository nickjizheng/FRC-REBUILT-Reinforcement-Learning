"""Field-relative intake clearance near the far trench upright."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_post_clearance import PostClearance
from frc_rebuilt.rl.team_tempo import Profile, split_controls


def field(side=1, *, protect_corner=False):
    positions=np.zeros((3,30),np.float32)
    positions[:,:2]=np.array([(side*2.98,2.75),(1.,-3.),(-1.,-4.)])/8
    positions[0,2:4]=(.72,-side*.694)
    positions[0,8]=28/8
    bots=[NS(phase="collect",path=[],events=[]) for _ in positions]
    slots=[NS(dumping=False,controller=NS(_feed=False,container_extension=1.)) for _ in positions]
    guard=PostClearance(3,protect_corner=protect_corner)
    held=np.zeros(3,bool)
    def step(t,turn=.61,feed=False):
        cmd=np.tile(np.array([.20,.15,turn,1.,1.,1. if feed else -1.,-1.]),(3,1))
        old=cmd.copy()
        mask=guard.apply(slots,bots,positions,cmd,t,held)
        np.testing.assert_array_equal(old[~mask],cmd[~mask])
        assert not mask[1:].any()
        bots[0].path.append([t,bots[0].phase,0.,0.,round(8*float(positions[0,8])),0,0,*cmd[0]])
        return bool(mask[0]),cmd[0]
    return positions,bots,slots,guard,held,step


def approach(side=1, *, protect_corner=True):
    # Credit 119, 75.1 s. The other collector is alongside, too close
    # for the usual retreat. Mirror lateral position, speed and yaw rate.
    p,b,s,g,held,step=field(side,protect_corner=protect_corner)
    p[0,:7]=[side*2.066/8,2.314/8,.88,side*.47,side*.73/4,1.08/4,-side*.84/6]
    p[1,:2]=[side*1.001/8,2.817/8]
    s[0].controller.container_extension=1.
    return p,b,s,g,held,step


@pytest.mark.parametrize("side",[-1,1])
def test_corner_brake_once_per_approach_preserves_mechanisms(side):
    p,b,s,g,held,step=approach(side)
    for t in range(3):
        active,cmd=step(t)
        assert active
        np.testing.assert_array_equal(cmd,[0.,0.,0.,1.,1.,-1.,-1.])
    for t in range(3,12):
        assert not step(t)[0]
    assert g.report()["corner_starts"]==1 and g.report()["corner_robot_s"]==.3
    assert [e["kind"] for e in b[0].events]==["corner_brake","corner_brake_end"]
    p[0,1]=1./8
    assert not step(12)[0]
    p[0,1]=2.314/8
    assert step(13)[0]


@pytest.mark.parametrize("mode",["disabled","home","trench","straight","slow","miss",
                                  "folded","phase","dump","feed","feed_cmd","held"])
def test_corner_brake_requires_predicted_collection_strike(mode):
    p,b,s,g,held,step=approach(protect_corner=mode!="disabled")
    if mode=="home": p[0,1]*=-1
    if mode=="trench": p[0,0]=3.36/8
    if mode=="straight": p[0,6]=0.
    if mode=="slow": p[0,4:6]*=.25
    if mode=="miss": p[0,0]=1.35/8
    if mode=="folded": s[0].controller.container_extension=0.
    if mode=="phase": b[0].phase="return"
    if mode=="dump": s[0].dumping=True
    if mode=="feed": s[0].controller._feed=True
    if mode=="held": held[0]=True
    assert not step(0,feed=mode=="feed_cmd")[0]
    assert not b[0].events


@pytest.mark.parametrize("mode",["clock","held","backing","phase","feed"])
def test_corner_brake_yields_immediately(mode):
    p,b,s,g,held,step=approach()
    assert step(0)[0]
    if mode=="held": held[0]=True
    if mode=="backing": p[0,5]=-.2
    if mode=="phase": b[0].phase="return"
    assert not step(2 if mode=="clock" else 1,feed=mode=="feed")[0]
    assert b[0].events[-1]["ticks"]==1


@pytest.mark.parametrize("side",[-1,1])
def test_zero_turn_until_clear(side):
    p,b,_,g,_,step=field(side)
    for k in range(5):
        assert not step(k)[0]
    for k in range(5,9):
        active,cmd=step(k)
        assert active and cmd[0]==cmd[2]==0 and cmd[1]<0 and max(cmd[3:])<0
    p[0,1]=2.17/8
    assert not step(9)[0]
    assert [v["kind"] for v in b[0].events]==["post_clear","post_clear_end"]
    assert g.report()==dict(starts=1,robot_s=.4,timeouts=0)


@pytest.mark.parametrize("mode",["feed","phase","idle","clear","heading","peer","approach",
                                  "override","load","dump","home","clock","backing"])
def test_no_false_start(mode):
    p,b,s,_,held,step=field()
    for t in range(5):
        assert not step(t,turn=.01 if mode=="idle" else .6)[0]
    if mode=="phase": b[0].phase="return"
    if mode=="dump": s[0].dumping=True
    if mode=="clear": p[0,0]=1.54/8
    if mode=="heading": p[0,2:4]=(-1.,0.)
    if mode=="peer": p[1,:2]=(3/8,1.5/8)
    if mode=="approach": p[1,:2]=(3/8,-.1/8);p[1,5]=.43
    if mode=="backing": p[0,5]=-.35
    if mode=="override": held[0]=True
    if mode=="load": p[0,8]+=1/8
    if mode=="home": p[0,1]*=-1
    assert not step(7 if mode=="clock" else 5,feed=mode=="feed")[0]


@pytest.mark.parametrize("mode",["timeout","peer","phase","prior","feed","load","tick"])
def test_stops_and_does_not_restart_immediately(mode):
    p,b,s,g,held,step=field()
    for k in range(6):
        active,_=step(k)
    assert active
    if mode=="timeout":
        for k in range(6,17):
            assert step(k)[0]
        assert not step(17)[0]
        assert not step(18)[0]
        assert g.report()["timeouts"]==1
        return
    if mode=="phase": b[0].phase="ferry"
    if mode=="peer": p[1,:2]=(3/8,1.5/8)
    if mode=="prior": held[0]=True
    if mode=="feed": s[0].controller._feed=True
    if mode=="load": p[0,8]+=1/8
    assert not step(8 if mode=="tick" else 6)[0]


def test_guarded_clock_keeps_original_drive_and_reward_path():
    p=Profile(75,.70,guarded_clock=True,window_advice=True,post_clearance=True,keep_crossing=True)
    assert split_controls(p)==(None,True)
    assert split_controls(Profile(**p.record(),ramp_queue=True))==(None,True)
    assert "trench_return" not in p.record()
    assert split_controls(Profile(**p.record(),ramp_queue=True,trench_return=True))==(None,True)
    assert split_controls(Profile(**p.record(),ramp_queue=True,trench_return=True,clear_exit=True))==(None,True)
    assert split_controls(Profile(**p.record(),trench_return=True,protect_lip=True))==(None,True)
    with pytest.raises(ValueError):
        Profile(**p.record(),protect_lip=True)
    with pytest.raises(ValueError):
        Profile(83,.70,clear_exit=True)
    with pytest.raises(ValueError):
        Profile(**p.record(),clear_exit=1)
    with pytest.raises(ValueError):
        Profile(83,.70,trench_return=True)
    with pytest.raises(ValueError):
        Profile(**p.record(),trench_return=1)
    with pytest.raises(ValueError):
        Profile(67,.70,window_advice=True,clock_only=True,ramp_queue=True)
    for bad in (dict(clock_only=True),dict(yield_crossing=True),dict(peak_translation=.88),
                dict(window_advice=False),dict(post_clearance=False),dict(keep_crossing=False)):
        with pytest.raises(ValueError):
            Profile(**{**p.record(),**bad})
    with pytest.raises(ValueError):
        Profile(75,.70,clock_only=True,window_advice=True,post_clearance=True)
