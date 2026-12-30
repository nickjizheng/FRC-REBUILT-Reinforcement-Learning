"""Replay real timing choices with no simulator, score rewards, or privileged FUEL state."""
from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl.shift_timing import Timing
from frc_rebuilt.rl.team_play import Coordination, WIDTH
from frc_rebuilt.rl.team_tempo import Profile
from frc_rebuilt.rl import team_windows as windows


def adjusted(t, kind="leave", *, load=25, mass=0., dist=1., turn=0., y=.5, busy=False,
             base=0., gain=0, blocked=False, first="blue", visible=0., after_pause=True):
    state=np.zeros((3,WIDTH),np.float32)
    state[0,0:2] = (1.5/8, y/8)
    state[0,19] = visible / (visible+5.)
    if busy:
        state[1,[0,1,15]] = (1.4/8,-2/8,1.)
    f=Timing().observe(t, first, y, load, gain, blocked, NS(mass=mass,distance=dist,turn=turn),
                       after_pause=after_pause)
    return windows.cycle_prior(base,kind,state,0,f,t,first,after_pause)


def test_home_sweep_competes_with_a_full_trip_before_a_long_opening():
    # Main 115's three small home reloads delayed crossing until 82-85 s.
    assert adjusted(612,"home",load=0,mass=4.9,dist=1.9,turn=1.5)<0
    assert adjusted(1133,"home",load=0,mass=9.,dist=1.39,turn=.3)==0
    assert adjusted(1154,"home",load=7,mass=2.4,dist=.76,turn=1.2)<0
    assert adjusted(1154,"home",load=7,mass=2.4)<adjusted(1154,"home",load=0,mass=2.4)
    assert adjusted(1450,"home",load=2,mass=2.4)>0
    assert adjusted(1570,"home",load=0,mass=3,dist=3)==0
    assert adjusted(1450,"seek",load=0,mass=0)<=0


def test_spare_blackout_time_values_pickup_but_never_blocks_a_return():
    # A robot with 39 onboard at 40.6 s could still gather more before 55 s.
    empty=adjusted(406,load=39)
    assert adjusted(406,load=39,gain=1)<empty<=0
    assert adjusted(406,load=39,visible=9)<empty
    assert adjusted(406,load=39,blocked=True)==0
    assert adjusted(406,load=65)==0
    assert adjusted(490,load=39,visible=9)>=0
    assert adjusted(406,kind="ferry",load=39)==0
    assert adjusted(406,kind="home",load=39,mass=4)==0


def test_cannot_finish_before_close_can_keep_collecting():
    # At 23 s, 8.5 s of legal feed remains. A crowded, distant return
    # would spend much of the next blackout parked at home.
    assert adjusted(230,load=30,visible=5,busy=True,y=2.5)<0
    assert adjusted(230,load=30,visible=5,busy=True,y=2.5,blocked=True)==0
    assert adjusted(230,load=30,visible=5,busy=True,y=2.5,first="red")==0


def test_deadline_estimate_includes_congestion_and_travel_from_far_side():
    quiet=adjusted(1430,load=30,base=-4.)
    assert adjusted(1430,load=30,base=-4.,busy=True)>quiet
    assert adjusted(1430,load=30,base=-4.,y=2.7)>quiet
    assert adjusted(1460,load=30,base=-4.,busy=True)>0
    assert adjusted(1100,load=24,base=-4.)==-4.
    assert adjusted(1440,load=1,base=-4.)==-4.
    assert adjusted(1440,load=28,base=4.)==4.
    assert adjusted(1460,load=40,base=-4.,first=None)==-4.
    assert adjusted(220,load=30,base=1.,after_pause=False)==1.


def test_advice_reaches_ppo_with_original_action_mask_and_actor_control():
    import torch
    from frc_rebuilt.rl.team_ppo import TeamPolicy,update
    torch.set_num_threads(1)
    model=TeamPolicy(WIDTH)
    def frozen(*args,**kw):
        return 0,NS(state=None)
    frozen.strategy=frozen.piles=True
    solo=NS(distribution=lambda *args:(NS(logits=torch.tensor(-5.)),None))
    def choose(enabled, training):
        coord=Coordination(model,solo,3,training)
        coord.state=np.zeros((3,WIDTH),np.float32)
        coord.state[0,0]=.18
        coord.state[1,[0,1,15]]=(.16,-.2,1.)
        coord.window_clock=(1450,"blue",True)
        coord.adaptive_cycle=enabled
        f=Timing().observe(1450,"blue",1.,28,0,False,after_pause=True)
        a,_=coord.wrap(frozen,0)(np.r_[np.zeros(96),f],"leave")
        return a,coord
    assert choose(False,False)[0]==0
    assert choose(True,False)[0]==1
    with torch.no_grad():
        model.options.bias[1]=-5.
    assert choose(True,False)[0]==0
    _,coord=choose(True,True)
    row=coord.rows[0][0]
    assert row.prior_logits[0,1]>0
    assert coord.decisions["leave"]["earlier_offers"]==1
    assert row.mask[0].tolist()==[False,False,True,False]
    assert not row.mask[1:].any()
    assert update(model,torch.optim.Adam(model.parameters()),coord.rows,epochs=1)["ratio"]==pytest.approx(1.)


def test_opt_in_respects_existing_profiles():
    assert "adaptive_cycle" not in Profile(123,.7,window_advice=True).record()
    assert Profile(123,.7,window_advice=True,cycle_budget=True,adaptive_cycle=True).record()["adaptive_cycle"]
    for kw in ({},dict(window_advice=True),dict(window_advice=True,cycle_budget=True,adaptive_cycle=1)):
        with pytest.raises(ValueError):
            Profile(123,.7,**{"adaptive_cycle":True,**kw})


@pytest.mark.parametrize("flag,requires",[
    ("adaptive_pickup",dict(camera_pickup=True,pickup_memory=True)),
    ("efficient_exit",dict(keep_crossing=True)),
    ("reset_approach",dict(ramp_queue=True,keep_crossing=True)),
])
def test_optional_controls_require_live_inputs(tmp_path,flag,requires):
    import json
    from frc_rebuilt.rl.team_tempo import profile_for
    with pytest.raises(ValueError):
        Profile(123,.7,**{flag:True})
    with pytest.raises(ValueError):
        Profile(123,.7,**requires,**{flag:1})
    old=Profile(115,.7,**requires).record()
    assert flag not in old
    (tmp_path/"team_tempo_0115.json").write_text(json.dumps(old))
    new=Profile(123,.7,**requires,**{flag:True}).record()
    (tmp_path/"team_tempo_0123.json").write_text(json.dumps(new))
    assert profile_for(tmp_path,122).record()==old
    assert profile_for(tmp_path,123).record()==new
    assert profile_for(tmp_path,130).record()==new
    assert profile_for(tmp_path,131) is None
