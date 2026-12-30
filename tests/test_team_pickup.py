from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.team_pickup import Pickup, best_patch


def frame(reverse=False):
    result = np.zeros((5,160,160),np.float32)
    result[4] = 1.
    result[:,48:56,76:84] = np.array([.95,.80,.15,.12,1.])[:,None,None]
    if reverse:
        result[:,104:112,76:84] = np.array([.95,.80,.15,.12,1.])[:,None,None]
    return result


def setup():
    pose=np.zeros((3,30),np.float32)
    pose[:,3]=1.
    pose[1:,:2]=[[-.3,.4],[.2,-.42]]
    obs=dict(proprio=pose,surround=np.stack([frame()]*3))
    drivers=[NS(phase="collect" if i==0 else "return",loads=[3]*13,retry=0,
                clearance_start=None,escape_until=0,events=[],shift=NS(target=None,blocked=False))
             for i in range(3)]
    slots=[NS(dumping=False,controller=NS(_feed=False)) for _ in drivers]
    cmd=np.tile(np.array([-.4,.1,0.,1.,1.,-1.,-1.],np.float32),(3,1))
    return slots,drivers,obs,cmd


def test_tied_or_claimed_piles_are_not_used():
    _,_,obs,_=setup()
    p=obs["proprio"][0]
    assert best_patch(p,frame(),[]) is not None
    # Left and right have the same motion cost, forward and behind do not.
    assert best_patch(p,frame(True).transpose(0,2,1),[]) is None
    assert best_patch(p,frame(),[(1.,0.,0.,0.)]) is None
    assert best_patch(p,frame(),[(1.,1.8,0.,-2.)]) is None
    unseen=frame()
    unseen[4]=0.
    assert best_patch(p,unseen,[]) is None


def test_cue_is_small_and_only_changes_the_steering_prior():
    slots,drivers,obs,cmd=setup()
    trial=Pickup(3)
    before=cmd.copy()
    trial.apply(slots,drivers,obs,cmd,634)
    delta=cmd-before
    assert .1<delta[0,0]<=.271 and abs(delta).max()<=.271
    np.testing.assert_array_equal(cmd[:,3:],before[:,3:])
    np.testing.assert_array_equal(cmd[1:],before[1:])
    assert trial.report()==dict(cue_events=1,cue_robot_s=.1)
    assert drivers[0].events[0]["kind"]=="camera_pickup"


@pytest.mark.parametrize("case",["recent","retry","blocked","firing","turn","far","initial","off","sweep"])
def test_defer_to_existing_active_controls_and_good_collection(case):
    slots,d,obs,cmd=setup()
    if case=="recent":d[0].loads[-5]=2
    if case=="retry":d[0].retry=1
    if case=="blocked":d[0].shift.blocked=True
    if case=="firing":slots[0].controller._feed=True
    if case=="turn":d[0].escape_until=750
    if case=="far":obs["proprio"][0,1]=3.1/8
    if case=="off":cmd[0,3]=-1.
    if case=="sweep":d[0].shift.target=True
    before=cmd.copy()
    Pickup(3).apply(slots,d,obs,cmd,250 if case=="initial" else 635)
    np.testing.assert_array_equal(cmd,before)


def test_pickup_memory_is_scoped_to_a_phase_and_excludes_the_present_tick():
    from frc_rebuilt.rl.team_pickup import recent_pickup
    s=np.zeros(30)
    s[0]=1/8
    d=NS(loads=[8]*35,motion=[[0.,1.]]*34,
         path=[[i,"collect",.1,0.,8,0,0,0,0,0,1.] for i in range(34)])
    features,dry=recent_pickup(d,s,34)
    np.testing.assert_allclose(features,[0.,1.,.45,0.])
    assert len(dry)==30 and dry[-1]==pytest.approx((.63,0.))
    d.loads[-1]=10
    features,dry=recent_pickup(d,s,34)
    assert not dry and features[0]==pytest.approx(2/12) and features[1]==0
    d.loads=[10]
    features,dry=recent_pickup(d,s,34)
    assert not dry and not features.any()
    d.loads=[10]*12
    assert not recent_pickup(d,s,36)[1]  # no cross-gap pose history
    d.path[-1][10]=-1.
    assert len(recent_pickup(d,s,34)[1])==10


def test_feedback_resolves_tie_only_with_live_visible_alternative():
    _,_,obs,_=setup()
    p=obs["proprio"][0]
    image=frame(True).transpose(0,2,1)
    assert best_patch(p,image,[]) is None
    from frc_rebuilt.rl.home_fuel import visible_targets
    patch=next(t for t,v in visible_targets(p,image,neutral=True) if t.y>0)
    history=[(patch.x,patch.y)]*6
    other=best_patch(p,image,[],history=history)
    assert other.y<0
    image[4]=0
    assert best_patch(p,image,[],history=history) is None


def test_drive_feedback_can_point_inward_at_far_lip_only():
    from frc_rebuilt.rl.team_play import PASS_FIELDS
    from frc_rebuilt.rl.team_pickup import PICKUP_INPUTS
    from frc_rebuilt.rl.team_tempo import DRIVE_INPUTS, Profile
    assert PICKUP_INPUTS.start==DRIVE_INPUTS.stop
    assert PICKUP_INPUTS.stop==min(PASS_FIELDS)
    with pytest.raises(ValueError):
        Profile(107,.70,pickup_memory=True)
    assert "pickup_memory" not in Profile(107,.70,camera_pickup=True).record()
    slots,d,obs,cmd=setup()
    s=obs["proprio"][0]
    s[1],s[2],s[3]=2.51/8,-1.,0.
    obs["proprio"][1,:2]=[-.4,-.4]
    d[0].motion=[[-1.,0.]]*12
    d[0].path=[[t,"collect",0.,2.51,3,0,0,0,0,0,1.] for t in range(622,634)]
    before=cmd.copy()
    Pickup(3).apply(slots,d,obs,cmd,634)
    np.testing.assert_array_equal(cmd,before)
    trial=Pickup(3,memory=True)
    trial.apply(slots,d,obs,cmd,634)
    assert cmd[0,1]<before[0,1] and trial.inputs[0,5]<0
    assert trial.report()["far_cue_robot_s"]==.1
    np.testing.assert_array_equal(cmd[:,3:],before[:,3:])
    assert not trial.inputs[1:].any()
    d[0].phase="exit"
    trial.apply(slots,d,obs,cmd,635)
    assert not trial.inputs.any()
    d[0].phase="collect"
    s[1],s[2]=-2.51/8,1.
    cmd[:]=before
    trial.apply(slots,d,obs,cmd,636)
    np.testing.assert_array_equal(cmd,before)


def _side_view(right_width=0):
    """Two separated patches on opposite sides of the intake."""
    image = frame().transpose(0,2,1).copy()
    image[:,76:84,104:104+right_width] = np.array([.95,.8,.15,.12,1.])[:,None,None]
    return image


def _collector():
    slots,drivers,obs,cmd = setup()
    drivers[0].motion = []
    drivers[0].path = []
    obs["surround"][0] = _side_view()
    return slots,drivers,obs,cmd


def test_visible_patch_survives_brief_competing_peak_then_loses_preference():
    slots,d,obs,cmd = _collector()
    prior = cmd.copy()
    trial = Pickup(3,memory=True,adaptive=True)
    trial.apply(slots,d,obs,cmd,635)
    assert cmd[0,2]>0 and trial.inputs[0,5]>0
    # A second patch on the right is slightly brighter. Maintain a left
    # turn for a short approach, but never latch it for an entire dry spell.
    obs["surround"][0] = _side_view(9)
    cmd = prior.copy()
    trial.apply(slots,d,obs,cmd,636)
    assert cmd[0,2]>0 and trial.inputs[0,5]>0
    for tick in range(637,650):
        cmd = prior.copy()
        trial.apply(slots,d,obs,cmd,tick)
    np.testing.assert_array_equal(cmd,prior)
    assert not trial.inputs[0,4:].any()


@pytest.mark.parametrize("misses",[1,2,4])
def test_reacquisition_requires_camera_confirmation_after_a_brief_occlusion(misses):
    slots,d,obs,cmd = _collector()
    trial = Pickup(3,memory=True,adaptive=True)
    trial.apply(slots,d,obs,cmd.copy(),635)
    obs["surround"][0,4]=0.
    for tick in range(636,636+misses):
        blind = cmd.copy()
        trial.apply(slots,d,obs,blind,tick)
        np.testing.assert_array_equal(blind,cmd)
        assert not trial.inputs[0,4:].any()
    obs["surround"][0] = _side_view(8)
    updated = cmd.copy()
    trial.apply(slots,d,obs,updated,636+misses)
    if misses<=2:
        assert updated[0,2]>0 and trial.inputs[0,5]>0
        assert trial.report()["tracked_robot_s"]==.1
    else:
        np.testing.assert_array_equal(updated,cmd)


@pytest.mark.parametrize("reason",["better","blind","claimed","entered","gap","productive"])
def test_target_preference_cannot_override_fresh_evidence_or_cross_a_phase(reason):
    slots,d,obs,cmd = _collector()
    trial = Pickup(3,memory=True,adaptive=True)
    trial.apply(slots,d,obs,cmd.copy(),635)
    obs["surround"][0] = _side_view(14 if reason=="better" else 8)
    if reason=="blind": obs["surround"][0,4]=0.
    if reason=="claimed": obs["proprio"][1,:2]=[0.,1.9/8]
    if reason=="productive": d[0].loads[-1]=5
    if reason=="entered":
        d[0].phase="return"
        trial.apply(slots,d,obs,cmd.copy(),636)
        d[0].phase="collect"
    updated = cmd.copy()
    tick = 645 if reason=="gap" else 637 if reason=="entered" else 636
    trial.apply(slots,d,obs,updated,tick)
    if reason in ("better","claimed"):
        assert updated[0,2]<0 and trial.inputs[0,5]<0
    else:
        np.testing.assert_array_equal(updated,cmd)
        assert not trial.inputs[0,4:].any()


def test_dense_patch_can_reverse_opposing_prior_after_sustained_dry_spell():
    slots,d,obs,cmd = _collector()
    obs["surround"][0] = frame()
    d[0].loads = [3]*35
    ordinary = cmd.copy()
    Pickup(3,memory=True).apply(slots,d,obs,ordinary,635)
    assert ordinary[0,0]<0
    updated = cmd.copy()
    trial = Pickup(3,memory=True,adaptive=True)
    trial.apply(slots,d,obs,updated,635)
    assert updated[0,0]>0
    assert trial.report()["dense_cue_robot_s"]==.1
    # Team PPO retains a residual range of +/-0.45 per axis.
    assert abs(updated-cmd).max()<.45
    np.testing.assert_array_equal(updated[:,3:],cmd[:,3:])
    np.testing.assert_array_equal(updated[1:],cmd[1:])
    d[0].loads = [3]*12
    updated = cmd.copy()
    trial.apply(slots,d,obs,updated,636)
    np.testing.assert_array_equal(updated,ordinary)


def test_repeated_unsuccessful_sweeps_do_not_get_a_stronger_prior():
    slots,d,obs,cmd = _collector()
    obs["surround"][0] = frame()
    d[0].loads = [3]*35
    d[0].path = [[i,"collect",.77,0.,3,0,0,0,0,0,1.] for i in range(625,635)]
    d[0].motion = [[0.,1.]]*10
    trial = Pickup(3,memory=True,adaptive=True)
    trial.apply(slots,d,obs,cmd,635)
    assert trial.inputs[0,7]>.5 and cmd[0,0]<0
    assert trial.report()["dense_cue_robot_s"]==0
