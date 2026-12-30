"""Ferry coordination should depend on a receiver, the clock and camera evidence."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl.shift_timing import CHANNELS
from frc_rebuilt.rl.team_receive import Relay
from frc_rebuilt.rl.team_tempo import Profile
from frc_rebuilt.rl.home_fuel import HomeTarget
from scripts.rl.shift_play import ShiftPlay, PARK


def setup():
    relay = Relay()
    state = np.zeros((3,63),np.float32)
    state[:,0] = [1.5/8, 1.6/8, -1.7/8]
    state[:,1] = [0., -4/8, -5/8]
    state[:,8] = [54/64, 38/64, 31/64]
    state[0,14] = state[1,15] = state[2,16] = 1.
    timing = np.zeros(len(CHANNELS))
    timing[CHANNELS.index("announced")] = 1
    timing[CHANNELS.index("return")] = .6
    timing[CHANNELS.index("load")] = 54/64
    return relay,state,timing


def test_require_consistent_profile():
    assert "strategic_ferry" not in Profile(147,.7).record()
    with pytest.raises(ValueError):
        Profile(147,.7,strategic_ferry=True)
    with pytest.raises(ValueError):
        Profile(147,.7,closed_topup=True,window_advice=True,strategic_ferry=1)
    assert Profile(147,.7,closed_topup=True,window_advice=True,strategic_ferry=True)


def test_prior_is_for_a_short_feasible_teammate_pass_not_another_burst():
    r,p,f=setup()
    def prior(t=330,kind="ferry"):
        return r.adjustment(kind,p,0,f,t,"blue",True)
    assert prior()>0 and prior(kind="leave")>0
    assert prior(255,"leave")==0
    assert prior(490)<=0
    assert prior(180)==0
    f[CHANNELS.index("sent")]=12/64
    assert prior()<=0
    f[CHANNELS.index("sent")]=0
    p[1,8]=62/64
    assert prior()<0
    p[1,8]=30/64
    p[1,15]=0
    p[1,13]=1
    assert prior()<0
    p[1,13]=0
    p[1,16]=1
    assert prior()>0
    r.send(2,(2.3,-5.5),12,322)
    assert prior()<=0
    assert prior(kind="home")==0


def test_deep_landing_cue_requires_lateral_agreement_and_fresh_peer():
    r,p,f=setup()
    t=HomeTarget(2.2,-7.75,6.,2.,0.)
    r.send(1,(2.3,-5.5),14,330)
    assert r.support(0,350,t)>.5
    assert r.support(0,350,HomeTarget(-2.2,-7.75,6.,2.,0.))==0
    assert r.support(0,320,t)==r.support(0,900,t)==r.support(1,350,t)==0


def blocked():
    r,p,f=setup()
    s=p[0].copy()
    s[:2]=[.1/8,-1.4/8]
    s[3]=-1.
    sh=ShiftPlay(anticipate=True)
    sh.team_radio=r
    sh.parity="blue"
    sh.after_pause=True
    sh.last_release=340
    sh.next_review=12
    d=NS(events=[],index=0,starts=340,topup_peers=[(2.,-5.),(-1.,1.)])
    c=NS(magazine=[1,2,3],_feed=False,solve_ferry=lambda side:dict(valid=False,
        yaw_error_deg=0.,blocked_reason="HUB blocks the return lob - move to a side lane"))
    return sh,d,NS(controller=c,clock_s=34.),s


@pytest.mark.parametrize("staging",[False,True])
def test_blocked_under_hub_slide_never_requests_feed(staging):
    sh,d,slot,s=blocked()
    for sign in (1,-1):
        s[0]=sign*.30/8
        cmd=sh.prepare(d,slot,342,s,staging)
        assert cmd[0]*sign>0 and cmd[6]<0
    d.topup_peers=[(-2.,-5.),(-1.7,-1.4)]
    assert np.array_equal(sh.prepare(d,slot,343,s,staging),PARK)
    d.topup_peers=[(-2.,-5.),(-1.7,.5)]
    slot.controller._feed=True
    assert np.array_equal(sh.prepare(d,slot,344,s,staging),PARK)


def test_stalled_lob_gives_control_back_even_during_staging():
    sh,d,slot,s=blocked()
    sh.prep_until=380
    d.enter=lambda phase,tick:setattr(d,"phase",phase)
    sh.pass_command(d,slot,340,s)
    assert sh.pass_command(d,slot,356,s) is None
    assert d.phase=="collect" and sh.retry_after>356


def test_valid_lob_uses_unmodified_feed_gate():
    sh,d,slot,s=blocked()
    slot.controller.solve_ferry=lambda side:dict(valid=True,yaw_error_deg=0.,blocked_reason="")
    assert sh.prepare(d,slot,342,s,True)[6]<0
    assert sh.prepare(d,slot,343,s,False)[6]==1


def test_closed_sweep_uses_only_camera_and_announced_lane_and_releases_claim():
    from test_closed_topup import setup_shooter
    d,slot,s,im,step=setup_shooter()
    d.closed_topup=True
    r=d.shift.team_radio=Relay()
    r.send(1,(-2.3,-5.5),12,337)
    s[:4]=[-1.5/8,-6.8/8,-1.,0.]
    im[:]=0.
    np.testing.assert_array_equal(step(340),PARK)
    assert not r.claims
    im[4]=1.
    im[:,56:59,104:107]=np.array([.92,.8,.17,.13,1.])[:,None,None]
    cmd=step(346)
    assert cmd[0]<0 and cmd[3]>0 and max(cmd[5:])<0
    assert r.claims[0][1].y==pytest.approx(-7.9)
    assert d.events[-1]["lane_support"]>.5
    d.topup_peers.append((-2.4,-7.5))
    np.testing.assert_array_equal(step(347),PARK)
    assert not r.claims


def test_new_prior_is_recorded_by_ppo_without_changing_head_or_sampling_twice():
    from frc_rebuilt.rl import team_play as play
    from frc_rebuilt.rl.team_ppo import TeamPolicy
    from frc_rebuilt.rl.score_ppo import CollectionScorePolicy
    from scripts.rl.match_diagnostic import actor_for
    r,p,f=setup()
    solo=CollectionScorePolicy(piles=True)
    solo.enable_strategy()
    solo.strategy.enable_anticipation()
    solo.eval().requires_grad_(False)
    frozen=actor_for(solo,False,True)
    policy=TeamPolicy(play.WIDTH)
    x=np.zeros(96+len(f),np.float32)
    x[96:]=f
    logits=[]
    for radio in (None,r):
        coord=play.Coordination(policy,solo,3,True,radio=radio)
        coord.state=p
        coord.window_clock=(330,"blue",True)
        coord.wrap(frozen,0)(x,"ferry")
        assert len(coord.rows)==1
        choice=coord.rows[0][0]
        assert choice.mask.nonzero().tolist()==[[0,1]]
        logits.append(float(choice.prior_logits[0,0]))
    assert logits[1]-logits[0]==pytest.approx(1.5)
