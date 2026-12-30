"""Visible outside piles, residual authority, and one-time side FUEL credit."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl import team_pickup as pickup
from frc_rebuilt.rl.home_fuel import HomeTarget, home_drive, visible_targets
from frc_rebuilt.rl.team_tempo import Profile


def scene(side=1,loads=7):
    state=np.zeros((3,30),np.float32)
    state[:,3]=side
    state[0,0]=side*1.7/8.
    state[1:,:2]=[[-.3,.4],[.2,-.42]]
    image=np.zeros((3,5,160,160),np.float32)
    image[:,4]=1.
    image[0,:,48:56,76:84]=np.array([.95,.80,.15,.12,1.])[:,None,None]
    obs=dict(proprio=state,surround=image)
    ds=[NS(phase="collect" if i==0 else "return",loads=[3]*loads,retry=0,path=[],
           motion=[],events=[],clearance_start=None,escape_until=0,shift=NS(target=None,blocked=False))
        for i in range(3)]
    slots=[NS(dumping=False,controller=NS(_feed=False,magazine=[]),match_scored_this_step=[]) for _ in ds]
    cmd=np.tile(np.array([-.42*side,0.,0.,1.,1.,-1.,-1.],np.float32),(3,1))
    return slots,ds,obs,cmd


def trial():
    return pickup.Pickup(3,memory=True,adaptive=True,side_pickup=True)


@pytest.mark.parametrize("side",[-1,1])
def test_early_live_cue_can_be_rejected_by_ppo(side):
    slots,ds,obs,cmd=scene(side)
    orig=cmd.copy()
    pickup.Pickup(3,memory=True,adaptive=True).apply(slots,ds,obs,cmd,600)
    np.testing.assert_array_equal(orig,cmd)
    g=trial()
    g.apply(slots,ds,obs,cmd,600)
    assert .25 < side*(cmd[0,0]-orig[0,0]) < .45
    assert g.inputs[0,4]*side>.23 and g.inputs[0,6]>.32
    np.testing.assert_array_equal(orig[:,3:],cmd[:,3:])
    np.testing.assert_array_equal(orig[1:],cmd[1:])
    assert g.report()["side_cue_robot_s"]==.1
    assert g.report()["side_visible_robot_s"]==.1


@pytest.mark.parametrize("case",["busy","invisible","peer","barrier","weak","recovery","early","corner","feeder"])
def test_no_side_attraction_without_safe_camera_evidence(case):
    slots,d,o,c=scene()
    if case=="busy":d[0].loads[-1]+=3
    if case=="invisible":o["surround"][0,4]=0
    if case=="peer":o["proprio"][1,:2]=[2.9/8,0.]
    if case=="barrier":o["surround"][0,3,63:67,73:87]=.8
    if case=="weak":o["surround"][0,:,50:56,76:84]=0
    if case=="recovery":d[0].retry=1
    if case=="corner":o["proprio"][0,1]=2.8/8
    if case=="feeder":slots[0].controller._feed=True
    before=c.copy()
    g=trial()
    g.apply(slots,d,o,c,205 if case=="early" else 660)
    np.testing.assert_array_equal(c,before)
    assert not g.report()["side_cue_robot_s"]


def test_advice_survives_one_pickup_if_patch_stays_visible_but_never_drives_blind():
    slots,d,o,c=scene()
    g=trial()
    for t in range(600,616):
        if t==608:d[0].loads[-1]+=1
        d[0].loads.append(d[0].loads[-1])
        x=c.copy()
        g.apply(slots,d,o,x,t)
        assert x[0,0]>c[0,0]
    assert g.report()["tracked_robot_s"]>1
    o["surround"][0,4]=0
    x=c.copy()
    g.apply(slots,d,o,x,616)
    np.testing.assert_array_equal(x,c)
    assert not g.inputs[0,4:].any()


def test_side_weight_breaks_a_close_tie_but_does_not_outvote_a_full_center(monkeypatch):
    _,_,obs,_=scene()
    p=obs["proprio"][0]
    side=HomeTarget(3.35,0.,8,1.65,0.)
    center=HomeTarget(.08,0.,9,1.62,3.14)
    choices=[(side,6.),(center,6.)]
    monkeypatch.setattr(pickup,"visible_targets",lambda *a,**k:choices)
    assert pickup.best_patch(p,None,[]) is None
    assert pickup.best_patch(p,None,[],side_pickup=True)==side
    choices[1]=(center,19.)
    assert pickup.best_patch(p,None,[],side_pickup=True,preferred=side)==center


@pytest.mark.parametrize("side",[-1,1])
def test_wall_target_never_moves_chassis_past_turn_clearance(side):
    _,_,obs,_=scene(side)
    p=obs["proprio"][0]
    p[0]=2.6*side/8
    image=obs["surround"][0]
    assert not list(visible_targets(p,image,neutral=True))
    targets=list(visible_targets(p,image,neutral=True,wall_reach=True))
    assert targets and max(abs(t.x) for t,_ in targets)>3.81
    patch=targets[0][0]
    assert home_drive(p,patch,neutral=True) is None
    assert home_drive(p,patch,neutral=True,wall_reach=True)[0]*side>0
    p[0]=3.25*side/8
    p[4]=.3*side
    assert home_drive(p,patch,neutral=True,wall_reach=True)[0]*side<=0
    p[0]=3.42*side/8
    assert home_drive(p,patch,neutral=True,wall_reach=True) is None
    assert home_drive(p,patch,wall_reach=True) is None


def test_side_credit_requires_controlled_neutral_capture_and_pays_once_on_verified_score():
    slots,d,o,c=scene()
    credit=pickup.SideCredit(3)
    p=o["proprio"]
    active=np.ones(3,bool)
    p[0,0]=2.47/8
    seen={2}
    def step(final=False):
        credit.prepare(p,c,d,active)
        delta=credit.observe(slots,seen,.99,final=final)
        seen.update(slots[0].controller.magazine)
        return delta
    assert not step().any()
    slots[0].controller.magazine=[1,2,3]
    a=step()
    assert a[0]>0 and not a[1:].any()
    slots[0].controller.magazine=[]
    b=step()
    assert a[0]+.99*b[0]==pytest.approx(0,abs=1.e-6)
    slots[0].controller.magazine=[1,3]
    assert not step().any()
    slots[0].controller.magazine=[]
    slots[1].match_scored_this_step=[3,2]
    assert step()[0]==pytest.approx(.05)
    assert not step().any()
    assert credit.report()["side_first"]==2 and credit.report()["side_scored"]==1
    slots[1].match_scored_this_step=[]
    active[0]=False
    slots[0].controller.magazine=[6]
    assert not step().any()
    active[0]=True
    p[0,1]=3./8
    slots[0].controller.magazine=[7]
    assert not step().any()
    p[0,1]=0.
    p[0,0]=.12
    slots[0].controller.magazine=[9]
    assert not step().any()
    p[0,0]=3./8
    slots[0].controller.magazine=[10]
    assert not step(final=True).any()


def test_side_trial_requires_camera_memory():
    assert "side_pickup" not in Profile(139,.7).record()
    with pytest.raises(ValueError):
        Profile(139,.7,side_pickup=True)
    with pytest.raises(ValueError):
        pickup.Pickup(3,side_pickup=True)
