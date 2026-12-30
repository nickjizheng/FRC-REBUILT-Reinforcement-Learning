from types import SimpleNamespace as NS
import numpy as np
import pytest

from frc_rebuilt.rl.team_tempo import Traffic, Profile
from frc_rebuilt.rl.team_crossing import Crossing
from frc_rebuilt.rl.team_play import WIDTH, refresh_phases, Coordination


def fixture(xy, vel, phases):
    n = len(xy)
    actors = [NS(phase=name,events=[]) for name in phases]
    slots = [NS(controller=NS(_feed=False),dumping=False) for _ in actors]
    state = np.zeros((n,WIDTH),np.float32)
    state[:,:2] = np.array(xy)/8
    state[:,4:6] = np.array(vel)/4
    refresh_phases(state,actors)
    cmd = np.tile(np.array([.1,-.77,.3,-1,1,-1,-1],np.float32),(n,1))
    cmd[1,1] = .75
    return slots,actors,state,cmd


def head_on(sign=1):
    # Approximate neutral approach at 61 s in the first opening pilot.
    return fixture([(2.15*sign,.49),(1.4*sign,-3.24),(3.1*sign,2.8)],
                   [(-.44*sign,-1.4),(0,1.5),(0,0)],["return","exit","collect"])


def apply(guard, scene, tick=609, blocked=None):
    slots,actors,state,cmd = scene
    blocked = np.zeros(len(actors),bool) if blocked is None else blocked
    return guard.apply(slots,actors,Traffic(state,horizon=1.25),cmd,tick,blocked)


@pytest.mark.parametrize("sign", [-1,1])
def test_earlier_warning_only_on_neutral_carpet(sign):
    scene = head_on(sign)
    slots,actors,state,cmd = scene
    assert Traffic(state).predicted[0,1] > 1.33
    before = cmd.copy()
    guard = Crossing(3)
    assert apply(guard, scene).tolist() == [True,False,False]
    assert sign*cmd[0,0] > .6 and cmd[0,1] > -.3
    np.testing.assert_array_equal(cmd[1:],before[1:])
    np.testing.assert_array_equal(cmd[:,2:],before[:,2:])
    assert actors[0].events[0]["peer"] == 1
    assert guard.report()["yield_robot_s"] == .1
    assert not apply(guard, scene,624).any()
    assert guard.report()["yield_timeouts"] == 1
    # Cooldown prevents an indefinite override on noisy odometry.
    cmd[:] = before
    assert not apply(guard, scene,625).any()


def test_collector_yields_to_loaded_approach_and_preserves_intake():
    scene = fixture([(2.46,-1.99),(.72,-.47),(1.9,2.0)],
                    [(-.54,-.1),(.69,-1.4),(0,-1.3)],["collect","return","return"])
    slots,actors,state,cmd = scene
    cmd[0,3] = 1.
    assert apply(Crossing(3),scene).tolist() == [True,False,False]
    assert cmd[0,0] > 0 and cmd[0,1] > 0 and cmd[0,3] == 1.
    assert actors[0].events[0]["reason"] == "blocked_approach"


@pytest.mark.parametrize("case",["following","ramp","feed","dump","other_lane","override","ferry","diverging"])
def test_protected_actions_and_unrelated_drivers_do_not_change(case):
    scene = head_on()
    slots,actors,state,cmd = scene
    blocked = np.zeros(3,bool)
    if case=="following":
        actors[1].phase = "return"
    elif case=="ramp":
        state[0,1] = -2.55/8
    elif case=="feed":
        slots[0].controller._feed = True
    elif case=="dump":
        slots[0].dumping = True
    elif case=="other_lane":
        state[1,0] *= -1
    elif case=="override":
        blocked[0] = True
    elif case=="ferry":
        cmd[0,6] = 1.
    elif case=="diverging":
        state[1,5] *= -1
    before = cmd.copy()
    assert not apply(Crossing(3),scene,blocked=blocked).any()
    np.testing.assert_array_equal(cmd,before)


def test_yield_uses_no_steering_gradient_and_updates_changed_phase():
    from frc_rebuilt.rl.team_ppo import TeamPolicy
    scene = head_on()
    slots,actors,state,cmd = scene
    actors[1].phase = "collect"
    state[:,45:] = .42
    refresh_phases(state,actors)
    assert state[1,14] == 1 and state[1,13] == 0
    assert state[:,39].tolist() == [0,.5,.5]
    assert np.all(state[:,45:] == .42)
    overrides = apply(Crossing(3),scene)
    coord = Coordination(TeamPolicy(WIDTH),None,3,True)
    coord.state = state
    before = cmd.copy()
    sample = coord.drive(cmd,actors,overridden=overrides,traffic=Traffic(state,horizon=1.25))
    assert sample.mask[:,0].tolist() == [False,True,True]
    np.testing.assert_array_equal(cmd[0],before[0])


def test_exact_old_profile_contract_and_flag_validation():
    old = dict(first_index=51,peak_translation=.9,version=1)
    assert Profile(**old).record() == old
    for key in ("yield_crossing","trench_escape","closed_topup","window_advice","spacing","trench_option"):
        assert Profile(**old,**{key:True}).record()[key] is True
        with pytest.raises(ValueError):
            Profile(**old,**{key:"false"})
