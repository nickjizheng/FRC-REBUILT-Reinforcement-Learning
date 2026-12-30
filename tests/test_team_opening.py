"""The programmed prefix must never be an actor or critic training sample."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from scripts.rl import overnight, team_opening as opening
from frc_rebuilt.rl.cycle_v2 import CyclePhase as Phase


def profile(tmp_path):
    route = Path(opening.__file__).parent/'routes'/'8011_early_unwind.json'
    cfg = dict(version=1, first_index=55, route=route.name,
               route_sha256=sha256(route.read_bytes()).hexdigest(),
               controller_sha256=sha256(Path(opening.alliance_opening.__file__).read_bytes()).hexdigest())
    (tmp_path/'team_opening.json').write_text(json.dumps(cfg))
    return cfg


def test_profile_is_opt_in_pinned_and_continues(tmp_path):
    assert opening.profile_for(tmp_path, 55) is None
    cfg = profile(tmp_path)
    assert opening.profile_for(tmp_path, 54) is None
    main = opening.profile_for(tmp_path, 55)
    assert main == opening.profile_for(tmp_path, 67)
    assert min(opening.preflight(main).values()) >= .08
    cfg["route_sha256"] = "bad"
    (tmp_path/'team_opening.json').write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="route changed"):
        opening.profile_for(tmp_path, 56)


def make_robot(i, router):
    machine = NS(last_feed_time=16.,feed_times=[15.,16.], set_continuous=lambda _:None,
                 finish_single=lambda:None)
    controller = NS(magazine=set(range(i*8, i*8+8)), shots_fired=0,
                    state_machine=machine, pickup_clear_request=False,
                    last_shot_time=16., _single_started_s=None, _ferry_release_until=-1.)
    slot = NS(index=i,controller=controller, dumping=False,router=router,
              stage_d_first_inactive='blue', clock_s=0.,
              custody=NS(fresh_score=0,recycled_score=0,ever_scored=set()),
              cycle_v2=NS(phase=Phase.COLLECT))
    slot.cycle_v2._set_phase=lambda phase:setattr(slot.cycle_v2,"phase",phase)
    d = overnight.Driver(slot, NS(strategy=True), i, "official", False, 99)
    return d, slot


def test_203_migration_only_on_authenticated_block_boundary(tmp_path):
    profile(tmp_path)
    old = opening.profile_for(tmp_path,114)
    marker = tmp_path/"team_opening_203.json"
    ticket = opening.upgrade_profile(old, 115)
    marker.write_text(json.dumps(ticket))
    assert opening.profile_for(tmp_path,114) == old
    upgraded = opening.profile_for(tmp_path,115)
    assert upgraded == opening.profile_for(tmp_path,116)
    assert opening.transition_allowed(old, upgraded, 115)
    assert not opening.transition_allowed(old, upgraded, 116)
    assert not opening.transition_allowed(dict(old, route_sha256='wrong'), upgraded, 115)
    assert min(opening.preflight(upgraded).values()) >= .08
    assert opening.build_opening(upgraded, False)[2].cfg['center_load'] == 76
    marker.write_text(json.dumps(dict(ticket, controller_sha256="wrong")))
    with pytest.raises(ValueError):
        opening.profile_for(tmp_path,115)
    with pytest.raises(ValueError):
        opening.upgrade_profile(old,114)


def test_qualified_parameters_are_pinned_separately_from_the_original_203(tmp_path):
    profile(tmp_path)
    previous = opening.profile_for(tmp_path, 122)
    tune = tmp_path/"validated_auto.json"
    base = Path(opening.__file__).parent/"routes"/"auto203.json"
    params = dict(json.loads(base.read_bytes()), prespin=True, inward_speed=1.12)
    tune.write_text(json.dumps(params))
    ticket = opening.upgrade_profile(previous, 123, tuned=tune)
    (tmp_path/"team_opening_203.json").write_text(json.dumps(ticket))
    assert opening.profile_for(tmp_path,122) == previous
    upgraded = opening.profile_for(tmp_path,123)
    assert upgraded["params"] == params and opening.transition_allowed(previous,upgraded,123)
    tune.write_text(json.dumps(dict(params,inward_speed=1.01)))
    with pytest.raises(ValueError):
        opening.profile_for(tmp_path,123)


@pytest.mark.parametrize("large", [False, True])
def test_center_auto_uses_the_larger_hopper_inside_the_sweep_only(tmp_path, large):
    profile(tmp_path)
    planned = opening.profile_for(tmp_path, 99)
    _, slots = zip(*(make_robot(i,None) for i in range(3)))
    for slot in slots:
        slot.controller.large_hopper = large
    slots[2].controller.magazine = set(range(65))
    scripts = opening.build_opening(planned, large)
    center = scripts[2]
    center.released = True
    center.phase = "collect"
    state = np.zeros((3, 30), np.float32)
    state[2, 8] = 65/8
    state[2, 2] = 1.
    state[2, 1] = -.1/8
    center.command(76, state[2])
    assert center.phase == ("collect" if large else "return")
    # Time bound remains in force regardless of capacity.
    center.command(95, state[2])
    assert center.phase == "return"
    cmd = opening.request(opening.alliance_opening, scripts, slots, 96, state)
    assert (cmd[2, 3] > 0) == large
    state[2, 1] = -1.1/8
    assert opening.request(opening.alliance_opening, scripts, slots, 97, state)[2, 3] < 0
    assert "center_load" not in planned["params"]


def test_handoff_reconciles_physical_state_including_a_delayed_return():
    drivers, slots = zip(*(make_robot(i, None) for i in range(3)))
    drivers[0].phase = "exit"
    drivers[1].phase = "return"
    drivers[2].phase = "shoot"
    slots[1].cycle_v2.phase = slots[2].cycle_v2.phase = Phase.SCORE
    drivers[2].launches = 15
    phases = opening.handoff(drivers, slots, np.zeros((3,30)))
    assert phases == ["collect","return","shoot"]
    assert all(d.shift.after_pause and d.starts == 200 for d in drivers)
    assert drivers[2].launches == 15
    assert all(s.controller.keyboard_translation_scale == .7 for s in slots)
    slots[1].cycle_v2.phase = Phase.LEAVE
    state = np.zeros((3,30))
    state[1,0] = -.35
    assert opening.handoff(drivers, slots, state)[1] == "exit"
    assert drivers[1].exit_lane < 0


def test_brake_latched_volley_before_horn_and_keep_driving():
    _, slots = zip(*(make_robot(i, None) for i in range(3)))
    drivers = [NS(center=False, phase="shoot", again=False, gain=.75) for _ in slots]
    stops = []
    slots[0].dumping = True
    slots[0].custody.launches = NS(finish_dump=lambda: stops.append("dump"))
    slots[0].controller.state_machine.set_continuous = lambda value: stops.append(value)
    cmd = np.array([[0.,0.,0.,1.,1.,1.,-1.], [0.,0.,0.,1.,1.,-1.,1.],
                    [.6,.3,0.,1.,1.,-1.,-1.]], np.float32)
    routine = NS(commands=lambda *args:cmd.copy())
    def step(t):
        return opening.request(routine, drivers, slots, t, np.zeros((3,30)))
    np.testing.assert_array_equal(step(197),cmd)
    assert slots[0].dumping
    for t in [198,199]:
        action = step(t)
        assert not slots[0].dumping and np.all(action[:,5:] < 0)
        np.testing.assert_array_equal(action[:,:5],cmd[:,:5])
    assert stops.count("dump")==1 and False in stops
    np.testing.assert_array_equal(step(200),np.tile(opening.HOLD,(3,1)))


def test_horn_counts_only_already_crossed_fuel_and_delivers_event_once():
    from frc_rebuilt.competition_robot import CompetitionRobotController, MUZZLE
    c = CompetitionRobotController()
    c.chassis_pose = lambda: (np.zeros(3),np.array([1.,0.,0.,0.]))
    c.chassis_yaw = lambda: 0.
    c.chassis_velocity = lambda: (np.zeros(3),0.)
    c._command_rollers = lambda: pytest.fail("No motor commands when polling at the horn")
    c._wheel_mps = 6.
    c._wheel_mode = "score"
    plane = MUZZLE[2] + .055
    balls = np.array([[-.31, y, plane-.06] for y in (-.24,-.08,.08,.24)])
    fuel = NS(get_world_poses=lambda: (balls, None))
    slot = NS(controller=c, fuel=fuel, router=NS(pending={2},scored={"blue":0}),
              cycle_v2_reserved_ids={3}, custody=NS(fresh_score=0,recycled_score=0))
    c.sync_magazine(fuel)
    balls[[0,2,3],2] = plane+.04
    prior = balls.copy()
    reading = opening.horn_reading([slot])
    assert reading == dict(load=[1], shots=[1], goals=[0], sensor=0)
    np.testing.assert_array_equal(balls, prior)
    # Normal polling during the pause must not duplicate the first event.
    c.sync_magazine(fuel,{2,3})
    assert c.shots_fired == 1 and c._shot_events == [0]
    balls[1,2] = plane+.04
    c.sync_magazine(fuel,{2,3})
    assert c.shots_fired == 2 and c._shot_events == [0,1]


@pytest.mark.parametrize("late_launch", [False,True])
def test_real_time_pause_preserves_world_and_settled_goal(monkeypatch,tmp_path,late_launch):
    profile(tmp_path)
    router = NS(scored={"blue":0},match_first_inactive="blue",pending={},exit_free_at={})
    drivers, slots = zip(*(make_robot(i, router) for i in range(3)))
    state = np.zeros((3,30),np.float32)
    state[:,2]=1
    state[:,8]=1.
    obs=dict(proprio=state)
    actions, frames, observed, vision = [],[],[],[]
    def step(cmd):
        t=len(actions)
        actions.append(cmd)
        for s in slots:
            s.clock_s += .1
            s.match_scored_this_step=[]
        if t==199:
            slots[0].controller.shots_fired=1
            slots[0].controller.magazine.remove(0)
        if t==208:
            # A pre-horn launch lands in the pause. No new control input.
            slots[0].custody.fresh_score=1
            slots[0].match_scored_this_step=[0]
            router.scored["blue"]=1
            if late_launch:
                slots[0].controller.shots_fired+=1
        state[:,0]+=.0001
        return obs,np.zeros(3),np.zeros(3,bool),dict(unhealthy=False)
    def commands(script,t,p):
        for d in script:
            d.phase="collect" if t<100 else "exit"
        return np.tile(np.array([.3,0,0,1,1,-1,-1],np.float32),(3,1))
    monkeypatch.setattr(opening.alliance_opening, "commands", commands)
    env=NS(slots=slots,cameras=range(12),fuel_per_env=504,step=step,cfg=NS(episode_len_s=160))
    capture=NS(save=lambda t,*args:frames.append(t))
    def run():
        return opening.run_prefix(opening.profile_for(tmp_path,55),env,drivers,obs,capture,
                                  seed=9956,sense=vision.append,observe=observed.append,
                                  progress=lambda *_:None)
    if late_launch:
        with pytest.raises(RuntimeError,match="disabled release"):
            run()
        return
    current, data=run()
    assert current is obs and data["auto_horn"]["sensor"]==0 and data["auto_score"]==1
    assert data["handoff_phase"]==["collect"]*3 and data["handoff_load"]==[7,8,8]
    assert frames==list(range(230)) and len(vision)==len(observed)==230
    assert all(len(d.path)==200 and not d.tape.rows for d in drivers)
    assert np.all(np.array(actions[200:])==opening.HOLD)
    np.testing.assert_allclose(state[:,0],.023,atol=.00001)
    assert all(s.clock_s==20 for s in slots)
    assert slots[0].controller.last_shot_time==13.
    assert slots[0].controller.shots_fired==1
