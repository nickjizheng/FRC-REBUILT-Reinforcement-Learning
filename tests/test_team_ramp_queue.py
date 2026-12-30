"""Bounded separation for actual same-lane return stalls."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_ramp_queue import RampQueue


def scene(side=1, *, assist=False, reset_approach=False, **options):
    # Ferry 71, immediately before two simultaneous solo escape decisions.
    p=np.zeros((3,30),np.float32)
    p[:,:2]=np.array([(1.69*side,-1.87),(1.18*side,-2.86),(1.53*side,-.61)])/8
    p[:,8]=np.array([59,10,41])/8
    d=[NS(phase="return",path=[],events=[]) for _ in p]
    s=[NS(controller=NS(_feed=False),dumping=False) for _ in p]
    other=np.zeros(3,bool)
    guard=RampQueue(assist=assist,reset_approach=reset_approach,**options)
    def step(tick, *, idle=False):
        a=np.array([[-.35,-.12,.2,1,1,-1,-1],[.55,.82,.4,-1,1,-1,-1],
                    [0.,-.8,0.,-1,1,-1,-1]])
        if idle:
            a[:,:3]=0.
        a[:,0]*=side
        before=a.copy()
        mask=guard.apply(s,d,p,a,tick,other)
        np.testing.assert_array_equal(a[:,3:],before[:,3:])
        np.testing.assert_array_equal(a[~mask],before[~mask])
        for i,b in enumerate(d):
            b.path.append([tick,b.phase,*list(p[i,:2]*8),0,0,0,*a[i]])
        return mask,a
    return p,d,s,guard,other,step


def jammed(side=-1, *, reset=True):
    # Main 116: 58 onboard and the chassis diagonal to the BUMP.
    p,d,s,g,o,step=scene(side,assist=True,reset_approach=reset)
    p[[0,2],0]=-2*side/8
    d[0].phase=d[2].phase="collect"
    p[1,:2]=np.array([1.255*side,-3.05])/8
    p[1,2:4]=[.574,-.819*side]
    p[1,8]=58/8
    for t in range(63):
        mask,a=step(t)
        if mask.any():
            assert mask.tolist()==[False,True,False]
            assert a[1,1]<0 and a[1,2]==0
    assert g.starts==g.timeouts==2
    return p,d,s,g,o,step


@pytest.mark.parametrize("side",[-1,1])
def test_realign_only_after_two_failed_isolated_assists(side):
    p,d,s,g,o,step=jammed(side)
    mask,a=step(63)
    assert mask[1] and a[1,1]>0 and a[1,0]*side>0 and a[1,2]*side<0
    assert d[1].events[-1]["kind"]=="ramp_reset"
    p[1,:4]=[1.51*side/8,-2.70/8,.96,-.28*side]
    for t in range(64,70):
        mask,a=step(t)
        assert mask[1] and a[1,1]<0 and a[1,2]==0
        p[1,1]-=.23/8
    assert not step(70)[0].any()
    assert g.report()["resets"]==1 and g.timeouts==2


def test_failed_realign_is_bounded_until_real_progress():
    p,d,s,g,o,step=jammed()
    for t in range(63,73): assert step(t)[0][1]
    for t in range(73,145): assert not step(t)[0].any()
    assert g.starts==3 and g.timeouts==3
    p[1,1]=-.45
    for t in range(145,160): assert not step(t)[0].any()
    assert step(160)[0][1] and d[1].events[-1]["kind"]=="ramp_assist"


def stalled_return(x,y, *, trial=True, heading=(1.,0.)):
    p,d,s,g,o,step=scene(assist=True,reset_approach=True,feedback_reset=trial)
    p[[0,2],0]=-2*np.sign(x)/8
    d[0].phase=d[2].phase="collect"
    p[1,:4]=[x/8,y/8,*heading]
    p[1,8]=50/8
    for t in range(63):
        mask,a=step(t)
        if mask[1]: assert a[1,1]<0
    assert g.starts==g.timeouts==2
    return p,d,s,g,o,step


@pytest.mark.parametrize("side",[-1,1])
def test_feedback_reset_waits_for_clearance_not_the_first_six_ticks(side):
    p,d,s,g,o,step=stalled_return(side*1.78,-3.084,heading=(.7,.714*side))
    for t in range(63,72):
        p[1,1]+=.014/8
        mask,a=step(t)
        assert mask.tolist()==[False,True,False] and a[1,1]>0
    p[1,:4]=[side*1.52/8,-2.735/8,1.,0.]
    mask,a=step(72)
    assert mask[1] and a[1,1]<0 and a[1,2]==0
    p[1,1]=-4.11/8
    assert not step(73)[0].any() and g.resets==1


@pytest.mark.parametrize("x,y,axis,trial,expected",[
    (-1.56,-3.539,1.,True,True),(1.56,-3.55,-1.,True,True),
    (-1.56,-3.539,1.,False,False),(1.58,-3.70,1.,True,False),
    (1.58,-3.55,.82,True,False),(1.86,-3.55,1.,True,False)])
def test_return_reset_near_crest_is_straight_and_square_only(x,y,axis,trial,expected):
    p,d,s,g,o,step=stalled_return(x,y,trial=trial,heading=(axis,np.sqrt(1-axis*axis)))
    mask,a=step(63)
    assert mask[1]==expected
    if expected:
        assert a[1,1]>0 and a[1,2]==0
        p[0,:2]=[x/8,(y+1.94)/8]
        assert not step(64)[0].any()


def test_feedback_reset_timeout_and_yield():
    p,d,s,g,o,step=stalled_return(2.08,-2.645,heading=(.96,.28))
    for t in range(63,83):
        mask,a=step(t)
        assert mask[1] and a[1,2]==0
    for t in range(83,130): assert not step(t)[0].any()
    assert g.resets==1 and g.timeouts==3
    for why in ("override","feed","empty","new_phase"):
        p,d,s,g,o,step=stalled_return(1.78,-3.084,heading=(.7,.714))
        for t in range(63,71): assert step(t)[0][1]
        if why=="override":o[1]=True
        if why=="feed":s[1].controller._feed=True
        if why=="empty":p[1,8]=2/8
        if why=="new_phase":d[1].phase="exit"
        assert not step(71)[0].any()


@pytest.mark.parametrize("side",[-1,1])
def test_competition_drive_with_a_delayed_release(side):
    """A delayed response under drive limits, without simulating contact forces."""
    from frc_rebuilt.competition_robot import CompetitionRobotController, DRIVER_CONTROL_DT_S as dt
    p,d,s,g,o,step=stalled_return(side*1.56,-3.539)
    c=CompetitionRobotController.__new__(CompetitionRobotController)
    c._driver_field_velocity=np.zeros(2,np.float32)
    c._driver_omega=0.
    c.chassis_yaw=lambda:np.pi/2
    c.drive_swerve=lambda *args: None
    peak=p[1,1]*8
    for t in range(63,96):
        active,a=step(t)
        if not active[1]:
            break
        assert abs(a[1,2])<1e-6
        for _ in range(round(.1/dt)):
            c.drive(a[1,0],a[1,2],a[1,1])
            if t>=69:
                p[1,:2]+=c._driver_field_velocity*(dt/8)
                p[1,4:6]=c._driver_field_velocity/4
                peak=max(peak,p[1,1]*8)
    assert peak>=-3.219 and p[1,1]*8 < -4.05 and not active[1]
    assert g.resets==1 and g.timeouts==2


def test_old_assist_remains_unchanged_when_reset_disabled():
    p,d,s,g,o,step=jammed(reset=False)
    mask,a=step(63)
    assert mask[1] and a[1,1]<0 and a[1,2]==0 and "resets" not in g.report()


def test_reset_does_not_sweep_rear_corner_into_hub():
    p,d,s,g,o,step=jammed()
    p[1,3]*=-1
    mask,a=step(63)
    assert mask[1] and a[1,0]<0 and a[1,1]>0 and a[1,2]==0
    p[1,0]=-1.48/8
    assert step(64)[1][1,2]<0


@pytest.mark.parametrize("why",["rear","ahead","override","feed","jump","phase","load"])
def test_abort_reset_immediately_on_conflict(why):
    p,d,s,g,o,step=jammed()
    assert step(63)[0][1]
    if why=="rear": p[0,:2]=[-1.50/8,-1.05/8]  # clear now, not during retreat
    if why=="ahead": p[0,:2]=[-1.50/8,-4.53/8]
    if why=="override": o[1]=True
    if why=="feed": s[1].controller._feed=True
    if why=="phase": d[1].phase="collect"
    if why=="load": p[1,8]=2/8
    assert not step(65 if why=="jump" else 64)[0].any()
    assert d[1].events[-1]["kind"]=="ramp_reset_end"


@pytest.mark.parametrize("side",[-1,1])
@pytest.mark.parametrize("pair",[False,True])
def test_short_assist_for_loaded_returners(side,pair):
    p,d,s,g,o,step=scene(side,assist=True)
    p[2,0]=-2*side/8
    p[1,:2]=np.array([1.85*side,-2.40 if pair else -2.88])/8
    p[0,:2]=np.array([1.74*side if pair else -2*side,-1.27])/8
    if not pair: d[0].phase=d[2].phase="collect"
    for t in range(15):
        assert not step(t)[0].any()
    mask,a=step(15)
    assert mask.tolist()==[pair,True,False]
    assert a[1,0]*side<0 and a[1,1]<0 and a[1,2]==0
    assert not pair or a[0,1]>=0
    assert d[1].events[-1]["kind"]=="ramp_assist"
    for t in range(16,27): assert step(t)[0][1]
    assert not step(27)[0].any() and g.timeouts==1


@pytest.mark.parametrize("why",["off","progress","blocked","override","empty","idle","gap"])
def test_assist_exclusions(why):
    p,d,s,g,o,step=scene(assist=why!="off")
    d[0].phase=d[2].phase="collect"
    p[[0,2],0]=-2/8
    if why=="blocked": p[0,:2]=np.array([1.6,-4.5])/8
    if why=="override": o[1]=True
    if why=="empty": p[1,8]=2/8
    for t in range(19):
        if why=="progress": p[1,1]-=.025/8
        assert not step(t*(2 if why=="gap" else 1),idle=why=="idle")[0].any()


@pytest.mark.parametrize('side',[-1,1])
def test_leader_crosses_first_and_tail_releases_pressure(side):
    p,d,s,g,o,step=scene(side)
    for t in range(8):
        assert not step(t)[0].any()
    mask,a=step(8)
    assert mask.all() and np.all(a[:,2]==0)
    assert a[1,1]<0 and 0<a[1,0]*side<.3
    assert a[2,1]>0 and a[0,1]==0.
    assert d[1].events[-1]['kind']=='ramp_queue'
    p[2,1]=.35/8
    mask,a=step(9)
    assert a[0,1]>0 and a[2,1]==0.
    p[1,1]=-4.11/8
    assert not step(10)[0].any()
    assert d[1].events[-1]['kind']=='ramp_queue_end'
    assert g.report()['starts']==1 and not g.report()['timeouts']


@pytest.mark.parametrize('why',['exit','collect','shoot','phase','ahead','peer','idle','moving',
                                 'dump','feed','override','other_side','flat','jump','trench'])
def test_no_interference(why):
    p,d,s,g,o,step=scene()
    if why in ('exit','collect','shoot'):
        d[1].phase=why
    if why=='phase': d[0].phase='collect'
    if why=='other_side': p[0,0]*=-1
    if why=='ahead': p[2,:2]=np.array((1.6,-4.4))/8
    if why=='peer': d[2].phase='shoot'
    if why=='dump': s[0].dumping=True
    if why=='feed': s[1].controller._feed=True
    if why=='flat': p[:,1]+=.2
    if why=='trench': p[:,0]+=.23
    if why=='override': o[0]=True
    for t in range(15):
        if why=='moving': p[:,1]-=.04/8
        assert not step(t*(2 if why=='jump' else 1),idle=why=='idle')[0].any()
    assert not g.report()['starts']


@pytest.mark.parametrize('why',['feed','other','crowd','shoot','clock','timeout'])
def test_release_on_interrupt_and_finite_deadline(why):
    p,d,s,g,o,step=scene()
    for t in range(9):
        active,_=step(t)
    assert active.all()
    if why=='feed': s[2].controller._feed=True
    if why=='other': o[2]=True
    if why=='crowd': p[2,1]=-4.3/8
    if why=='shoot': d[1].phase='shoot'
    if why=='timeout':
        for t in range(9,26):
            assert step(t)[0].all()
        assert not step(26)[0].any()
        assert not step(27)[0].any() and g.report()['timeouts']==1
    else:
        assert not step(11 if why=='clock' else 9)[0].any()
        assert not g.report()['timeouts']


@pytest.mark.parametrize("side",[-1,1])
def test_motion_with_swerve_limits_clears_the_ramp_before_timeout(side):
    """No contact solver or slope forces in this kinematic check."""
    from frc_rebuilt.competition_robot import CompetitionRobotController, DRIVER_CONTROL_DT_S as dt
    p,d,s,g,o,step=scene(side)
    robots=[]
    for _ in d:
        c=CompetitionRobotController.__new__(CompetitionRobotController)
        c._driver_field_velocity=np.zeros(2,np.float32)
        c._driver_omega=0.
        c.chassis_yaw=lambda:0.
        c.drive_swerve=lambda *args: None
        robots.append(c)
    for k in range(8):
        step(k)
    initial=np.linalg.norm(p[1,:2]-p[0,:2])*8
    for k in range(8,27):
        mask,cmd=step(k)
        if not mask.any():
            break
        for _ in range(round(.1/dt)):
            for i in np.flatnonzero(mask):
                c=robots[i]
                c.drive(cmd[i,0],cmd[i,2],cmd[i,1])
                p[i,:2]+=c._driver_field_velocity*(dt/8)
                p[i,4:6]=c._driver_field_velocity/4
        assert np.linalg.norm(p[1,:2]-p[0,:2])*8 >= initial-.02
        assert np.linalg.norm(p[2,:2]-p[0,:2])*8 >= 1.22
    assert not g.report()['timeouts']
    assert -4.22 < p[1,1]*8 < -4.
    assert abs(p[1,0]*8-side*1.52)<.15
    assert np.linalg.norm(p[1,:2]-p[0,:2])*8>1.9
