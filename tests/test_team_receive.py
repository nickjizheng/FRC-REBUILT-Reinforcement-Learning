from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl.team_receive import TeamRadio
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from scripts.rl.shift_play import ShiftPlay
from scripts.rl.train_team import step_reward


def scene(*patches):
    s=np.zeros(30,np.float32)
    s[:4]=[-1.6/8,-5.7/8,0.,1.]
    im=np.zeros((5,160,160),np.float32)
    im[4]=1.
    for f,l in patches:
        i,j=(4*round((3.9-v)/.2) for v in (f,l))
        im[:,i:i+3,j:j+3]=np.array([.92,.80,.17,.13,1.])[:,None,None]
    return s,im


def test_preserve_both_senders_do_not_echo_or_count_twice():
    radio=TeamRadio()
    for t,n in [(300,2),(301,3),(301,3)]:
        radio.send(1,(-2.3,-5.5),n,t)
    radio.send(2,(2.3,-5.5),4,301)
    assert sorted(m.count for m in radio.messages.values())==[4,5]
    assert radio.sent==9
    radio.send(1,(-2.3,-5.5),2,400)
    assert radio.messages[1,False].count==2
    radio.send(2,(2.3,-5.5),9,298)
    assert radio.sent==11
    assert TeamRadio().messages=={}


def test_camera_point_instead_of_blind_lane_and_no_peer_pileup():
    radio=TeamRadio()
    radio.send(1,(-2.3,-5.5),20,300)
    s,im=scene((-1.3,-.3))
    target,cue,look=radio.select(0,550,s,im,empty=True)
    assert (target.x,target.y)==pytest.approx((-2.9,-6.0))
    assert cue.sender==1 and look is None
    assert radio.select(1,550,s,im,empty=True)[1] is None
    radio.claim(0,550,target)
    assert radio.select(2,551,s,im,empty=True)==(None,None,None)
    assert radio.select(2,591,s,im,empty=True)[0] is not None
    assert radio.select(2,800,s,im,empty=True)[1] is None


def test_only_one_recent_look_when_empty():
    s,im=scene()
    radio=TeamRadio()
    radio.send(2,(2.3,-5.5),20,300)
    assert radio.select(0,320,s,im,empty=False)==(None,None,None)
    assert radio.select(0,320,s,im,empty=True)[2] is not None
    assert radio.select(0,321,s,im,empty=True)==(None,None,None)
    assert radio.select(1,500,s,im,empty=True)==(None,None,None)


def test_releases_after_hub_standby_keep_the_ferry_command_briefly():
    radio=TeamRadio()
    controller=NS(last_aim_solution={"mode":"score","target_xy":(0.,-3.6)},
                  last_ferry_feed_xy=(-2.1,-5.7),_ferry_release_until=40.5)
    slot=NS(clock_s=40.6,controller=controller,match_ferry_fired_this_step={7,8})
    radio.transmit([slot],406)
    assert radio.messages[0,False].bank==((-2.1,-5.7),2,406)
    slot.clock_s=40.7
    radio.transmit([slot],407)
    assert radio.sent==radio.report()["late_announced"]==2


@pytest.mark.parametrize("choose",[0,1])
def test_actor_retains_camera_decision(choose):
    shift=ShiftPlay(anticipate=True)
    shift.parity="blue"
    shift.team_radio=TeamRadio()
    shift.team_radio.send(1,(-2.3,-5.5),20,300)
    slot=NS(controller=NS(magazine=[]),dumping=False,
            cycle_v2=NS(phase=CyclePhase.LEAVE),clock_s=60.)
    decisions=[]
    def decide(kind,*args):
        decisions.append(kind)
        return choose
    d=NS(index=0,phase="shoot",actor=NS(sweep_exit=True),decide=decide,events=[])
    d.enter=lambda phase,t:d.events.append(dict(phase=phase,t=t))
    assert bool(shift.offer_home(d,slot,600,*scene((-1.3,-.3))))==bool(choose)
    assert decisions==["home"]
    assert bool(shift.team_radio.claims)==bool(choose)


def test_transfer_bonus_only_paid_once():
    slots=[NS(controller=NS(magazine=[]),match_scored_this_step=set(),
              cycle_v2=NS(phase=CyclePhase.RETURN)) for i in range(3)]
    tracker=NS(observe=lambda s:np.array([.5,0.,.5]))
    secondary=NS(observe=lambda s:np.array([.5,.5,0.]))
    actual=step_reward(slots,tracker,[1,1,1],set(),80,transfers=secondary)
    np.testing.assert_allclose(actual,[.2,.2,0.])
