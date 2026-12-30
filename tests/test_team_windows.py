import numpy as np
import pytest

from frc_rebuilt.rl.team_windows import option_prior, REVIEW
from frc_rebuilt.rl.shift_timing import Timing, CHANNELS
from frc_rebuilt.rl.team_play import WIDTH


def prior(tick, *, load=38, sent=0, base=-6., kind="leave", gain=0,
          parity="blue", after_pause=True, patch=0., distance=0.):
    f = Timing().observe(tick,parity,1.,load,gain,False,after_pause=after_pause)
    f[CHANNELS.index("sent")] = sent/64.
    f[CHANNELS.index("patch")] = patch/12.
    f[CHANNELS.index("distance")] = distance/4.
    return option_prior(base,kind,np.zeros((3,WIDTH)),0,f,tick,parity,after_pause)


def test_announcement_before_using_clock():
    for tick in (100,199,200,225):
        for parity in ("blue","red",None):
            assert prior(tick,base=.3,parity=parity,after_pause=False)==.3
    assert prior(300,base=-1.,parity=None)==-1.


def test_carry_full_or_continue_collecting_until_ready():
    assert prior(360,load=9,base=1.) < 0
    assert prior(360,load=59) > prior(360,load=9)
    assert prior(475) > 0 and prior(475,load=3) < 0
    assert prior(475,gain=5) < prior(475,gain=0)
    # At 47.5 s red-first can still make a partial dump, at 49 it cannot.
    assert prior(475,parity="red") > 0
    assert prior(490,parity="red") < 0 < prior(490,parity="blue")
    assert prior(265,load=22,base=1.) < 0 < prior(265,load=56,base=1.)
    assert prior(975) > 0 and prior(1050) > 0
    assert prior(1270,load=13) < 0
    assert prior(1490,load=13) > 0
    assert prior(700,parity="red") > prior(680,parity="red")


def test_short_ferry_reassessed_using_actual_volley_and_refill_time():
    assert REVIEW==12
    def ferry(t,load=55,sent=0):
        return prior(t,kind="ferry",base=.1,load=load,sent=sent)
    assert ferry(345)>0 and ferry(345,load=6)<0
    assert ferry(350,load=44,sent=12)<0
    assert ferry(450,load=55)<0
    assert ferry(280)>0
    assert ferry(910)<ferry(850)


def test_visible_home_fuel_matters_and_respects_time():
    def home(t,patch=10,distance=1.):
        return prior(t,kind="home",base=0.,load=0,patch=patch,distance=distance)
    assert home(400)>home(400,1.)
    assert home(1100)>0 and home(1100,1.)<0
    assert home(1570,10,2.)<0


def test_adjusted_prior_stays_in_actual_ppo_samples():
    from types import SimpleNamespace as NS
    import torch
    from frc_rebuilt.rl.team_play import Coordination
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update
    torch.set_num_threads(1)
    def frozen(*args,**kwargs):
        return 0, NS(state=None)
    frozen.strategy = frozen.piles = True
    solo = NS(distribution=lambda *args:(NS(logits=torch.tensor(-8.)), None))
    team=TeamPolicy(WIDTH)
    coord=Coordination(team,solo,3,True)
    coord.state=np.zeros((3,WIDTH),np.float32)
    coord.window_clock=(475,"blue",True)
    actor=coord.wrap(frozen,0)
    f=Timing().observe(475,"blue",1.,38,0,False,after_pause=True)
    actor(np.r_[np.zeros(96),f],"leave")
    sample=coord.rows[0][0]
    assert sample.prior_logits[0,1].item() == pytest.approx(prior(475))
    assert coord.decisions["leave"]["clock_changes"]==1
    assert coord.decisions["leave"]["changed"]==0
    metrics=update(team,torch.optim.Adam(team.parameters()),coord.rows,epochs=1)
    assert metrics["ratio"]==pytest.approx(1.)
