"""Camera-based side sweep with two-way geometry and no privileged FUEL data."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl import team_pickup as pickup
from frc_rebuilt.rl.team_play import WIDTH
from frc_rebuilt.rl.team_tempo import Traffic


def scene(side=1, along=1, *, x=3.26):
    state=np.zeros((3,WIDTH),np.float32)
    state[0,0]=side*x/8
    state[0,3]=side
    state[1:,:2]=[(-.12,-.38),(.15,.38)]
    image=np.zeros((3,5,160,160),np.float32)
    image[:,4]=1.
    # Facing the wall, patch centred ~0.6 m forward, ~1.1 m downfield.
    j=58 if side*along==1 else 102
    image[0,:,64:72,j-4:j+4]=np.array([.92,.82,.1,.11,1.])[:,None,None]
    obs=dict(proprio=state[:,:13].copy(),surround=image)
    drivers=[NS(phase="collect",starts=400,loads=[8]*12,retry=False,events=[],motion=[],path=[],
                clearance_start=None,escape_until=0,shift=NS(blocked=False,target=None)) for _ in state]
    slots=[NS(controller=NS(_feed=False),dumping=False) for _ in state]
    cmd=np.tile(np.array([side*.35,0.,0.,1.,1.,-1.,-1.],np.float32),(3,1))
    block=np.zeros(3,bool)
    return slots,drivers,obs,cmd,state,block


def apply(sweep,batch,tick=480):
    slots,d,obs,cmd,state,blocked=batch
    sweep.apply(slots,d,obs,cmd,tick,Traffic(state,horizon=1.25),blocked,cmd[:,:3].copy(),state)


@pytest.mark.parametrize("side",[-1,1])
@pytest.mark.parametrize("along",[-1,1])
def test_visible_wall_row_turns_and_slides_both_ways(side,along):
    batch=scene(side,along)
    slots,d,obs,cmd,state,blocked=batch
    before=cmd.copy()
    sweep=pickup.WallSweep(3)
    apply(sweep,batch)
    assert cmd[0,0]*side < .20 and cmd[0,1]*along > .2
    assert cmd[0,2]*side*along>0
    assert np.max(abs(cmd-before))<.45
    np.testing.assert_array_equal(cmd[:,3:],before[:,3:])
    np.testing.assert_array_equal(cmd[1:],before[1:])
    assert state[0,pickup.PICKUP_INPUTS][5]*along>0
    assert sweep.report()["cue_robot_s"]==.1
    d[0].loads.append(11)
    obs["surround"][0,4]=0.
    cmd[:]=before
    apply(sweep,batch,481)
    np.testing.assert_array_equal(cmd,before)
    assert sweep.report()["next_tick_gain"]==3


def test_camera_sweep_backs_off_when_pinned_instead_of_turning_against_wall():
    batch=scene(x=3.47)
    _,_,obs,cmd,state,_=batch
    obs["surround"][0]=np.roll(obs["surround"][0],4,axis=1)
    cmd[0,0]=.12
    apply(pickup.WallSweep(3),batch)
    assert cmd[0,0]<0 and cmd[0,1]>0
    assert abs(cmd[0,2])<.12


@pytest.mark.parametrize("reason",["auto","inside","corner","peer","blind","blocked","feed","stowing","retry","return","flow","ferry","outbound","backwards"])
def test_no_boundary_cue_during_busy_intake_or_unsafe_or_unseen_pass(reason):
    batch=scene()
    slots,d,obs,cmd,state,blocked=batch
    if reason=="inside":state[0,0]=obs["proprio"][0,0]=1./8
    if reason=="corner":state[0,1]=obs["proprio"][0,1]=1.98/8
    if reason=="peer":state[1,:2]=obs["proprio"][1,:2]=[3.1/8,1.45/8]
    if reason=="blind":obs["surround"][0,4]=0.
    if reason=="blocked":blocked[0]=True
    if reason=="feed":slots[0].controller._feed=True
    if reason=="stowing":cmd[0,4]=-1.
    if reason=="retry":d[0].retry=True
    if reason=="return":d[0].phase="return"
    if reason=="flow":d[0].loads[-1]=15
    if reason=="ferry":d[0].shift.target=True
    if reason=="outbound":cmd[0,0]=-.75
    if reason=="backwards":state[0,5]=obs["proprio"][0,5]=-.4
    before=cmd.copy()
    apply(pickup.WallSweep(3),batch,100 if reason=="auto" else 550)
    np.testing.assert_array_equal(cmd,before)
    assert not state[:,pickup.PICKUP_INPUTS].any()
