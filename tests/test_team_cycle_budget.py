"""Check local sweep tradeoffs and exactly what PPO trains on."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.rl.shift_timing import Timing
from frc_rebuilt.rl.team_play import Coordination, WIDTH
from frc_rebuilt.rl.team_tempo import Profile
from frc_rebuilt.rl.team_windows import option_prior, sweep_adjustment


def features(t, mass, load=0, distance=1., parity="blue"):
    target = NS(mass=mass, distance=distance, turn=.3)
    return Timing().observe(t, parity, -5.4, load, 0, False, target, after_pause=True)


def adjustment(t, mass, kind="home", parity="blue", **kw):
    return sweep_adjustment(kind, features(t, mass, parity=parity, **kw), t, parity, True)


def test_sparse_home_while_full_trip_fits_even_across_an_inactive_window():
    assert adjustment(636, 1.9) < adjustment(636, 3.5) < 0
    assert adjustment(636, 6) == 0
    assert adjustment(636, 1, load=2) == 0
    assert adjustment(636, 1, kind="seek") < 0
    assert adjustment(636, 1, parity="red") == 0
    assert adjustment(636, 1, parity=None) == 0
    assert adjustment(900, 1) == 0
    assert adjustment(150, 1) == 0
    for kind in ("leave", "ferry", "refill"):
        assert adjustment(636, 1, kind=kind) == 0


def test_near_buzzer_reward_only_a_visible_feasible_local_offer():
    assert adjustment(1490, 2) > adjustment(1490, .5) > 0
    assert adjustment(1490, 0) == 0
    assert adjustment(1490, 2, kind="seek") == 0
    assert adjustment(1490, 2, load=2) == 0
    assert adjustment(1550, 4, distance=.7) > 0
    assert adjustment(1550, 4, distance=3.) == 0
    assert adjustment(1590, 4) == 0


def test_opt_in_compatibility():
    assert "cycle_budget" not in Profile(99,.7,window_advice=True).record()
    assert Profile(99,.7,window_advice=True,cycle_budget=True).record()["cycle_budget"]
    for kw in ({},dict(window_advice=True,clock_only=True),dict(window_advice=True,cycle_budget=1)):
        with pytest.raises(ValueError):
            Profile(99,.7,**{"cycle_budget":True,**kw})


def test_closing_margin_is_bounded_and_preserves_final_window_and_jam_response():
    state=np.zeros((3,WIDTH),np.float32)
    def change(t,load,blocked=False,kind="leave",parity="blue"):
        f=Timing().observe(t,parity,0.,load,0,blocked,after_pause=True)
        args=(-6.,kind,state,0,f,t,parity,True)
        return option_prior(*args,close_margin=True)-option_prior(*args)
    assert -2.201<=change(733,26)<-1.
    assert change(733,56)==change(733,26,True)==0
    assert change(733,26,kind="home")==change(733,26,kind="ferry")==0
    assert change(733,26,parity="red")==0
    assert change(630,26)==change(950,26)==change(1500,26)==0
    with pytest.raises(ValueError):
        Profile(115,.7,close_margin=True)
    assert Profile(115,.7,window_advice=True,close_margin=True).record()["close_margin"]


def test_ppo_receives_actual_prior_and_can_override_it():
    import torch
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update
    torch.set_num_threads(1)
    model=TeamPolicy(WIDTH)
    def frozen(*args,**kw):
        return 0, NS(state=None)
    frozen.strategy=frozen.piles=True
    solo=NS(distribution=lambda *args:(NS(logits=torch.tensor(1.5)),None))
    f=features(636,1.9)
    state=np.zeros((3,WIDTH),np.float32)
    clock=(636,"blue",True)
    old=option_prior(1.5,"home",state,0,f,*clock)
    assert old>0
    def choose(enabled,training):
        c=Coordination(model,solo,3,training)
        c.state=state
        c.cycle_budget=enabled
        c.window_clock=clock
        a,_=c.wrap(frozen,0)(np.r_[np.zeros(96),f],"home")
        return a,c
    assert choose(False,False)[0]==1
    assert choose(True,False)[0]==0
    with torch.no_grad():
        model.options.bias[2]=4.
    assert choose(True,False)[0]==1
    _,c=choose(True,True)
    sample=c.rows[0][0]
    assert c.decisions["home"]["sparse_offers"]==1
    assert sample.prior_logits[0,2].item()==pytest.approx(old+adjustment(636,1.9))
    assert sample.mask[0].tolist()==[False,False,False,True]
    assert not sample.mask[1:].any()
    assert update(model,torch.optim.Adam(model.parameters()),c.rows,epochs=1)["ratio"]==pytest.approx(1.)
