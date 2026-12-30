"""Moving pickup and turn-in must not bypass the ramp or fire guards."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_motion import Motion
from frc_rebuilt.rl.team_tempo import Profile, Traffic
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def setup(phase="collect", *, brake=False):
    pose=np.zeros((3,30),np.float32)
    pose[:,3]=1.
    pose[0,4]=.25
    pose[0,8]=4.
    pose[1:,:2]=[[-.35,.38],[.35,.38]]
    im=np.zeros((3,5,160,160),np.float32)
    im[:,4]=1.
    im[0,:,44:60,54:70]=np.array([.95,.8,.15,.12,1.])[:,None,None]
    obs=dict(proprio=pose,surround=im)
    drivers=[NS(phase=phase if i==0 else "exit",starts=385,loads=[32]*10,retry=0,
                escape_until=0,clearance_start=None,shift=NS(blocked=False,target=None,
                topup_target=None,after_pause=True,parity="blue"),events=[])
             for i in range(3)]
    slots=[NS(dumping=False,controller=NS(_feed=False,
        chassis_pose=lambda:(None,(1.,0.,0.,0.)))) for _ in drivers]
    cmd=np.tile(np.array([.52,0.,0.,1.,1.,-1.,-1.],np.float32),(3,1))
    if phase!="collect":
        cmd[0]=[.05,-.65,.04,-1.,1.,-1.,-1.]
    override=np.zeros(3,bool)
    m=Motion(3,turn_brake=True) if brake else Motion(3)
    def step(tick=400):
        traffic=Traffic(pose,horizon=1.25)
        m.apply(slots,drivers,obs,cmd,tick,traffic,override)
        return cmd[0]
    return m,pose,drivers[0],slots[0],obs,cmd,override,step


def test_profile_is_explicit():
    assert "agile" not in Profile(147,.7).record()
    for value in (True,1):
        with pytest.raises(ValueError):
            Profile(147,.85,agile=value)
    assert Profile(147,.85,agile=True,spacing=True,camera_pickup=True,yield_crossing=True)


def test_brake_is_scoped_to_the_agile_block():
    cfg=dict(spacing=True,camera_pickup=True,yield_crossing=True)
    assert "turn_brake" not in Profile(147,.85,agile=True,**cfg).record()
    for agile,brake in ((False,True),(True,1)):
        with pytest.raises(ValueError):
            Profile(147,.85,agile=agile,turn_brake=brake,**cfg)
    assert Profile(147,.85,agile=True,turn_brake=True,**cfg).record()["turn_brake"] is True


@pytest.mark.parametrize("case",["left","right","no_turn","expired","peer","tilt","recovery",
                                  "ramp","outbound","crossing","still_returning","feeder","cancelled"])
def test_coast_down_only_on_short_latched_home_return(case):
    m,p,d,s,o,c,over,step=setup("return",brake=True)
    s.cycle_v2=NS(phase=CyclePhase.SCORE)
    side=1 if case=="right" else -1
    p[0,:6]=[side*1.53/8,-4.4/8,1.,0.,0.,-.31]
    if case!="no_turn":
        step()
        assert m.started[0]==400
    if case=="cancelled":
        over[0]=True
        step(402)
        over[0]=False
    p[0,1]=-5.21/8
    p[0,5]=-.095
    c[0,:3]=[.03,-.14,.68]
    if case=="peer": p[1,:2]=[-2.9/8,-5.15/8]
    if case=="tilt": s.controller.chassis_pose=lambda:(None,(.998,.066,0.,0.))
    if case=="recovery": over[0]=True
    if case=="ramp": p[0,1]=-5.01/8
    if case=="outbound": c[0,1]=.18
    if case=="crossing": c[0,1]=-.44
    if case=="still_returning": s.cycle_v2.phase=CyclePhase.RETURN
    if case=="feeder": s.controller._feed=True
    before=c.copy()
    cmd=step(418 if case=="expired" else 406)
    if case in ("left","right"):
        np.testing.assert_array_equal(cmd[:3],0.)
        assert m.report()["turn_brake_s"]==.1
    else:
        np.testing.assert_array_equal(cmd[:2],before[0,:2])
        assert not m.report()["turn_brake_s"]
    np.testing.assert_array_equal(c[:,3:],before[:,3:])
    assert d.phase=="return"


@pytest.mark.parametrize("side",[1,-1])
def test_curved_pursuit_tracks_current_pile_while_translating(side):
    m,p,d,s,o,c,over,step=setup()
    if side<0:
        o["surround"]=o["surround"][:,:,:,::-1].copy()
    before=c.copy()
    cmd=step()
    assert cmd[0]>.35 and cmd[1]*side>0 and cmd[2]*side>.12
    assert abs(before-c).max()<=.39
    np.testing.assert_array_equal(c[:,3:],before[:,3:])
    assert m.report()["arc_s"]==.1
    # Losing the patch cancels the bias immediately.
    o["surround"][:]=0
    c[:]=before
    step(401)
    np.testing.assert_array_equal(c,before)


@pytest.mark.parametrize("case",["returning","over","feed","fire","empty","wall","peer","oncoming","retry","escape","blocked","intake_off","straight"])
def test_no_arc_without_clearance_and_camera_support(case):
    m,p,d,s,o,c,over,step=setup()
    if case=="returning": d.phase="shoot"
    if case=="over": over[0]=True
    if case=="feed": s.controller._feed=True
    if case=="fire": c[0,5]=1.
    if case=="empty":o["surround"][:]=0.
    if case=="wall": p[0,0]=3.25/8
    if case=="peer": p[1,:2]=[1./8,0.]
    if case=="oncoming": p[1,:2]=[2.5/8,0.];p[1,4]=-.5
    if case=="retry": d.retry=1
    if case=="escape": d.escape_until=450
    if case=="blocked": d.shift.blocked=True
    if case=="intake_off": c[0,3]=-1.
    if case=="straight": o["surround"][0]=np.roll(o["surround"][0],18,axis=-1)
    before=c.copy()
    step()
    np.testing.assert_array_equal(c,before)


def test_return_continues_intake_only_on_neutral_carpet():
    m,p,d,s,o,c,over,step=setup("return")
    before=c.copy()
    d.starts=400
    p[0,1]=.1
    c[0,:2]=[.65,-.3]
    assert step()[3]==1
    assert c[0,5]==-1 and c[0,6]==-1
    p[0,1]=-1.55/8
    c[:]=before
    np.testing.assert_array_equal(step(411),before[0])


@pytest.mark.parametrize("side",[1,-1])
def test_short_rear_alignment_preserves_translation_and_brakes_before_settle(side):
    m,p,d,s,o,c,over,step=setup("return")
    p[0,:6]=[side*1.53/8,-4.4/8,1.,0.,0.,-.31]
    before=c.copy()
    for tick in range(400,415):
        c[:]=before
        if tick>403:
            p[0,1]=-5.05/8
            p[0,5]=-.04
            c[0,2]=.45*side  # old driver would unwind the turn
        cmd=step(tick)
        if tick==400: assert cmd[2]*side < -.4
        if tick>=405: assert cmd[2]==0.
        np.testing.assert_array_equal(cmd[[0,1,3,4,5,6]],before[0,[0,1,3,4,5,6]])
    assert m.report()["turn_ins"]==1
    d.phase="shoot"
    c[:]=before
    np.testing.assert_array_equal(step(415),before[0])


@pytest.mark.parametrize("case",["over","peer","tilt","crest","trench","hub","firing","escape","slow"])
def test_skip_turn_in_outside_clear_ramp_exit(case):
    m,p,d,s,o,c,over,step=setup("return")
    p[0,:6]=[1.53/8,-4.4/8,1.,0.,0.,-.3]
    if case=="over": over[0]=True
    if case=="peer": p[1,:2]=[2.95/8,-4.9/8]
    if case=="tilt": s.controller.chassis_pose=lambda:(None,(.96,.25,0.,0.))
    if case=="crest": p[0,1]=-3.7/8
    if case=="trench": p[0,0]=3.3/8
    if case=="hub": p[0,0]=.9/8
    if case=="firing": c[0,5]=1.
    if case=="escape": d.escape_until=450
    if case=="slow": p[0,5]=-.04
    before=c.copy()
    step()
    np.testing.assert_array_equal(c,before)


def test_open_cruise_requires_a_clear_braking_line_and_no_sharp_turn():
    m,p,d,s,o,c,over,step=setup()
    c[0,0]=.85
    def scale():
        return Traffic(p).translation(0,"collect",c[0],over[0],.85,agile=True)
    assert scale()==pytest.approx(.85)
    assert Traffic(p).translation(0,"collect",c[0],False,.85)==.70
    for col,x in [(2,.6),(3,-1.),(5,1.)]:
        old=c[0,col]
        c[0,col]=x
        assert scale()==.70
        c[0,col]=old
    p[0,0]=2.84/8
    assert scale()==.70
    p[0,0]=0.
    p[1,:2]=[2.65/8,0.]
    assert scale()==.70
    over[0]=True
    assert scale()==.70
