import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.competition_robot import (CompetitionRobotController, DRIVER_SPEED_RATE,
    KEYBOARD_TRANSLATION_SCALE, MAX_WHEEL_SPEED_MPS)
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_play import WIDTH, PASS_FIELDS, Coordination
from frc_rebuilt.rl.team_tempo import Traffic, Metrics, Profile, profile_for, DRIVE_INPUTS
from scripts.rl.overnight import Driver


def state(xy, velocity):
    s = np.zeros((len(xy), WIDTH), np.float32)
    s[:, :2] = np.array(xy)/8
    s[:, 4:6] = np.array(velocity)/4
    s[:, PASS_FIELDS] = .5
    return s


def test_block_is_opt_in_and_cannot_spill_into_the_next_eval():
    with pytest.raises(ValueError):
        Profile(42, .85)
    with pytest.raises(ValueError):
        Profile(43, 1.01)


def test_clock_only_keeps_control_driving_and_reward_paths(tmp_path):
    from frc_rebuilt.rl.team_tempo import split_controls
    from scripts.rl.team_morning_report import experiment
    clock=Profile(59,.70,window_advice=True,clock_only=True)
    filename=tmp_path/"team_tempo_0059.json"
    filename.write_text(json.dumps(clock.record()))
    assert split_controls(profile_for(tmp_path,58))==(None,False)
    for i in range(59,67):
        assert split_controls(profile_for(tmp_path,i))==(None,True)
    assert split_controls(profile_for(tmp_path,67))==(None,False)
    label=experiment(dict(index=59,branch="ferry"),dict(pause_ticks=30,tempo=clock.record()))
    assert label=="Ferry AUTO + timing only"
    main=Profile(59,.70,window_advice=True,spacing=True)
    assert split_controls(main)==(main,True)
    assert "clock_only" not in main.record()
    older=Profile(43,.90)
    assert split_controls(older)==(older,False)


@pytest.mark.parametrize("override",[
    dict(peak_translation=.9),dict(window_advice=False),
    dict(spacing=True),dict(closed_topup=True),dict(trench_escape=True),dict(yield_crossing=True),
    dict(camera_pickup=True),dict(trench_option=True),dict(clock_only=1)])
def test_no_hidden_changes_in_timing_only_profile(override):
    args=dict(first_index=59,peak_translation=.70,window_advice=True,clock_only=True)
    with pytest.raises(ValueError):
        Profile(**{**args,**override})


def test_only_named_block(tmp_path):
    config = Profile(43, .9)
    assert profile_for(tmp_path, 43) is None
    file = tmp_path/"team_tempo_0043.json"
    file.write_text(json.dumps(config.record()))
    assert profile_for(tmp_path, 42) is None
    for i in range(43, 51):
        assert profile_for(tmp_path, i) == config
    assert profile_for(tmp_path, 51) is None
    file.write_text(json.dumps(Profile(51, .9).record()))
    with pytest.raises(ValueError):
        profile_for(tmp_path, 44)


def test_conflict_cost_tracks_driver_not_passive_target():
    s = state([(0.,0.), (1.7,0.), (0.,4.)], [(1.4,0.), (0.,0.), (0.,0.)])
    t = Traffic(s)
    assert t.closest[0] == pytest.approx(.93)
    cmd = np.zeros((3,7), np.float32)
    cmd[0,0] = .9
    active = np.ones(3, bool)
    cost = t.pressure_cost(cmd, active)
    assert 0 < cost[0] <= .025 and not cost[1:].any()
    assert not t.pressure_cost(cmd, ~active).any()
    for cmd[0,:2] in [(0.,1.), (-1.,0.), (0.,0.)]:
        assert not t.pressure_cost(cmd, active).any()
    view = t.drive_state(s)
    assert view[0,DRIVE_INPUTS].any()
    assert not s[:,DRIVE_INPUTS].any() and not view[2,DRIVE_INPUTS].any()
    np.testing.assert_array_equal(view[:, PASS_FIELDS], s[:, PASS_FIELDS])
    order = [2,0,1]
    np.testing.assert_array_equal(Traffic(s[order]).drive_state(s[order]), view[order])
    s[0,4] *= -1
    assert Traffic(s).closest[0] == pytest.approx(1.7)


def test_speed_is_limited_to_clear_transit():
    cmd = np.array([0., .85, 0., -1., 1., -1., -1.])
    t = Traffic(state([(0.,0.), (3.,1.)], [(0.,1.), (0.,0.)]))
    for phase in ("exit","return"):
        assert t.translation(0,phase,cmd,False,.9) == pytest.approx(.9)
        assert t.translation(0,phase,cmd,True,.9) == .7
    for phase in ("shoot","collect","ferry","home"):
        assert t.translation(0,phase,cmd,False,.9) == .7
    for i,v in [(1,.21),(2,.81),(3,1.),(5,1.),(6,1.)]:
        altered = cmd.copy()
        altered[i] = v
        assert t.translation(0,"exit",altered,False,.9) == .7
    for pos in ([(0.,0.),(0.,1.85)], [(0.,7.2),(3.,2.)]):
        risk = Traffic(state(pos, [(0.,1.), (0.,0.)]))
        assert risk.translation(0,"exit",cmd,False,.9) == .7
    blocked = Traffic(state([(0.,-5.), (3.,1.)], [(0.,-1.),(0.,0.)]))
    assert blocked.translation(0,"return",cmd,False,.9) == .7


def test_only_translation_changes_and_acceleration_is_retained():
    def drive(gain):
        c = CompetitionRobotController.__new__(CompetitionRobotController)
        c._driver_field_velocity = np.zeros(2,np.float32)
        c._driver_omega = 0.
        c.chassis_yaw = lambda: 0.
        c.drive_swerve = lambda *args: None
        if gain is not None:
            c.keyboard_translation_scale = gain
        path = []
        for _ in range(50):
            c.drive(1.,.3)
            path.append((float(c._driver_field_velocity[0]), c._driver_omega))
        return np.array(path)
    old, trial = drive(None), drive(.9)
    full = DRIVER_SPEED_RATE * MAX_WHEEL_SPEED_MPS
    assert old[-1,0] == pytest.approx(full*KEYBOARD_TRANSLATION_SCALE)
    assert trial[-1,0] == pytest.approx(full*.9)
    np.testing.assert_array_equal(old[:,1],trial[:,1])
    np.testing.assert_array_equal(old[:15],trial[:15])


@pytest.mark.parametrize("choice,feed,expected", [(1,False,"exit"),(0,False,"shoot"),(1,True,"shoot")])
def test_clear_muzzle_keeps_airborne_credit_and_respects_choice(choice,feed,expected):
    c = NS(magazine=[],shots_fired=2,_feed=feed)
    ledger = NS(fresh_score=1,recycled_score=0,ever_scored={7},launches=NS(airborne={9}))
    slot = NS(controller=c,cycle_v2=NS(phase=CyclePhase.LEAVE),clock_s=17.,
              dumping=False,stage_d_first_inactive=None,custody=ledger,router=NS(scored={"blue":1}))
    d = Driver(slot,None,0,"official",False,99,pace="test")
    d.phase, d.handoffs, d.trip = "shoot", 1, NS(lane=1.52)
    d.decide = lambda kind,*args: choice
    d.release_on_clear = True
    for t in range(1,4):
        assert d.phase=="shoot"
        d.act(slot,np.zeros(30,np.float32),None,t,None)
    assert d.phase == expected
    assert ledger.launches.airborne == {9} and ledger.fresh_score == 1
    assert sum(e.get("kind")=="exit_in_flight" for e in d.events) == int(expected=="exit")


def test_learning_uses_only_valid_actions_and_keeps_radio():
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update
    import torch
    torch.set_num_threads(1)
    model = TeamPolicy(WIDTH)
    coord = Coordination(model, None, 3, True)
    actors = [NS(phase=v) for v in ("return","exit","shoot")]
    slots = [NS(controller=NS()) for _ in actors]
    coord.state = state([(0.,0.), (2.3,0.), (0.,4.)], [(1.5,0.),(-1.,0.),(0.,0.)])
    cmd = np.zeros((3,7), np.float32)
    cmd[0,0] = .6
    overridden = np.array([False,True,False])
    t = Traffic(coord.state)
    sample = coord.drive(cmd,actors,overridden=overridden,traffic=t)
    assert sample.mask.nonzero().tolist()==[[0,0]]
    assert sample.state[0,DRIVE_INPUTS].abs().sum() > 0
    np.testing.assert_array_equal(sample.state[:,PASS_FIELDS].numpy(),coord.state[:,PASS_FIELDS])
    m = Metrics()
    cost = m.step(t,actors,slots,cmd,overridden,sample.mask[:,0].numpy(),.9)
    assert not cost[1:].any()
    assert slots[0].controller.keyboard_translation_scale == .70
    for tick,score in [(300,100),(1050,250),(1300,340)]:
        m.scores(tick, score)
    assert m.report(425)['last_30']==85
    rec = update(model,torch.optim.Adam(model.parameters()),[(sample, -cost, 1)])
    assert rec["samples"]==1 and np.isfinite(rec["loss"])
