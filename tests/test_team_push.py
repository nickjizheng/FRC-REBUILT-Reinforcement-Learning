"""Motion trial integrity and bounds. No Isaac launch required."""
import json
from types import SimpleNamespace as NS
import numpy as np
import pytest
from frc_rebuilt.rl.team_push import LaunchClock, Push, profile_for, require_same_block
from frc_rebuilt.rl.team_tempo import Traffic


def test_unfired_auto_deadline_and_first_real_launch():
    # Local159 #165 the robot entered shooting at 11.5 s with zero releases.
    c = LaunchClock()
    for tick in range(115, 200):
        assert c.update(tick, 67, 0, True) is None
    assert c.started is None and c.last_launch is None
    for tick in range(200, 204):
        assert c.update(tick, 67, 0, False) is None
    for tick in range(204, 264):
        assert c.update(tick, 67-(tick-204), tick-203, True) is None
    assert c.started == 204
    assert c.update(264, 7, 61, True) == "deadline"


def test_preload_does_not_start_the_next_volley():
    c = LaunchClock()
    for tick in range(128, 191):
        assert c.update(tick, 54, 8, True) is None
    assert c.update(191, 52, 10, True) is None
    assert c.started == 191
    assert c.update(192, 0, 10, True) == "empty"
    c.reset()
    for t in range(4):
        assert c.update(t, 2, 8, True) is None
    assert c.update(4, 1, 8, True) == "tail"


def test_motion_plan_isolated_at_boundaries(tmp_path):
    plan = dict(first_index=171, version=1, stage=1)
    p = tmp_path/"team_push_0171.json"
    p.write_text(json.dumps(plan))
    assert profile_for(tmp_path, 170) is None
    for i in range(171,179):
        assert profile_for(tmp_path,i) == plan
    assert profile_for(tmp_path,179) is None
    require_same_block(plan,{},171)
    require_same_block(plan,{"motion_plan":plan},174)
    with pytest.raises(ValueError):
        require_same_block(plan,{},174)
    with pytest.raises(ValueError):
        require_same_block(None,{"motion_plan":plan},174)
    for invalid in [dict(stage=3),dict(stage=True),dict(first_index=172),dict(other=True)]:
        p.write_text(json.dumps({**plan, **invalid}))
        with pytest.raises(ValueError):
            profile_for(tmp_path,172)


def exercise(stage, *, case="", yaw=0., monkeypatch=None, turn=None):
    p = np.zeros((3,30),np.float32)
    p[:,3] = 1.
    p[0,4] = .25
    p[1:,:2] = [[-.35,.38],[.35,.38]]
    obs = dict(proprio=p,surround=np.zeros((3,5,160,160),np.float32))
    blocked = np.array([case=="blocked",True,True])
    c = NS(magazine=set(),_feed=case=="feed", chassis_pose=lambda:(None,(1.,0.,0.,0.)))
    slots = [NS(controller=c,dumping=case=="dump")]*3
    d = NS(phase="collect",retry=0,escape_until=0,loads=[9]*7,clearance_start=None,
           shift=NS(target=None,blocked=False),path=[],motion=[])
    cmd = np.tile(np.array([.53,0.,yaw,1.,1.,-1.,-1.],np.float32),(3,1))
    if case=="return":
        d.phase="return"
        cmd[0]=[0,-.55,0,-1,1,-1,-1]
    if case=="wall":p[0,0]=3.1/8.
    if case=="peer":p[1,:2]=[1.4/8.,0]
    if case=="rear":p[0,3]=-1.
    if case=="stop":cmd[0,:2]=0.
    if case=="turn":cmd[0,2]=.6
    if case=="blocked_shot":cmd[0,5]=1.
    if case=="reverse":p[0,4]=-.3
    if case=="recovery":d.escape_until=411
    if case=="tilt":c.chassis_pose=lambda:(None,(.96,.2,0.,0.))
    if case=="loaded":
        d.phase="exit"
        c.magazine=set(range(45))
    a=cmd.copy()
    trial=Push(stage)
    if turn is not None:
        from frc_rebuilt.rl import team_pickup
        monkeypatch.setattr(team_pickup,'best_patch',lambda *x,**kw:
                            NS(x=1.8,y=0.,distance=1.8,turn=turn,mass=8))
    trial.apply(slots,[d]*3,obs,cmd,400,Traffic(p,horizon=1.25),blocked,
                a[:,:3].copy(),NS(last=[-1]*3))
    assert np.array_equal(cmd[:,3:],a[:,3:])
    assert np.array_equal(cmd[1:],a[1:])
    assert abs(cmd-a).max() <= .431
    return cmd[0]-a[0],trial.report()


@pytest.mark.parametrize("case",["wall","peer","rear","stop","turn","blocked_shot",
                                 "reverse","recovery","tilt","blocked","feed","dump"])
def test_no_extra_demand_if_unsafe(case):
    change,_=exercise(1,case=case)
    assert not change.any()


def test_stage_gain_and_return_clearance():
    assert not exercise(0)[0].any()
    assert exercise(1)[0][0]==pytest.approx(.16)
    assert exercise(2)[0][0]==pytest.approx(.24)
    assert exercise(1,case="return")[0][1] < 0
    # All three test robots share the loaded fixture, including masked drivers.
    assert exercise(1,case="loaded")[1]["loaded_exit_robot_s"] == .3


@pytest.mark.parametrize("turn",[0.,.5,-.5])
def test_fresh_dry_target_arc(monkeypatch,turn):
    delta,metrics=exercise(2,monkeypatch=monkeypatch,turn=turn)
    assert delta[0]>0
    if turn:
        assert delta[2]*turn>0 and metrics["bend_robot_s"] == .1
    else:
        assert delta[2]==0 and metrics["aligned_robot_s"] == .1



def write_block(out, first, tele, stage=None):
    plan = None
    if stage is not None:
        plan = dict(version=1, first_index=first, stage=stage)
        (out / f"team_push_{first:04}.json").write_text(json.dumps(plan))
    for j in range(8):
        row = dict(index=first+j, explore=j < 6, physical_s=162.9, elapsed_s=159.9, cameras=12,
                   robots=3, fuel=504, pause_ticks=30, layout="official", auto_score=190,
                   sensor=190+tele, team_score=190+tele, teleop_score=tele, verified=[190,200,tele-200],
                   recovery_ticks=[150,180,120], tempo_metrics=dict(close_slow_robot_s=7),
                   actor_delta=2. if j<6 else 0., ppo_ticks=1399 if j<6 else 0)
        if plan:
            row.update(motion_plan=plan, motion_stage=dict(stage=stage, loaded_exit_robot_s=0))
        (out / f"{first+j:04}_result.json").write_text(json.dumps(row))


def test_schedule_opt_in_and_restart(tmp_path):
    from frc_rebuilt.rl.team_push import schedule_stage
    schedule_stage(tmp_path,171)
    assert profile_for(tmp_path,171) is None
    config = tmp_path / "motion_schedule.json"
    config.write_text(json.dumps(dict(version=1,first_index=171,role="trial")))
    schedule_stage(tmp_path,163)
    schedule_stage(tmp_path,172)
    assert profile_for(tmp_path,163) is profile_for(tmp_path,172) is None
    schedule_stage(tmp_path,171)
    assert profile_for(tmp_path,178)["stage"] == 1
    config.write_text(json.dumps(dict(version=1,first_index=171,role="control")))
    schedule_stage(tmp_path,171)
    assert profile_for(tmp_path,171)["stage"] == 1
    schedule_stage(tmp_path,179)
    assert profile_for(tmp_path,179)["stage"] == 0


def test_promotion_and_rollback_compare_lower_stage(tmp_path):
    from frc_rebuilt.rl.team_push import schedule_stage
    (tmp_path/"motion_schedule.json").write_text(json.dumps(dict(version=1,first_index=171,role="trial")))
    write_block(tmp_path,163,380)
    write_block(tmp_path,171,420,1)
    schedule_stage(tmp_path,179)
    assert profile_for(tmp_path,179)["stage"] == 2
    write_block(tmp_path,179,424,2)
    schedule_stage(tmp_path,187)
    assert profile_for(tmp_path,187)["stage"] == 2
    write_block(tmp_path,187,390,2)
    schedule_stage(tmp_path,195)
    assert profile_for(tmp_path,195)["stage"] == 1
    write_block(tmp_path,195,382,1)
    schedule_stage(tmp_path,203)
    assert profile_for(tmp_path,203)["stage"] == 1
    write_block(tmp_path,203,340,1)
    schedule_stage(tmp_path,211)
    assert profile_for(tmp_path,211)["stage"] == 0
    write_block(tmp_path,211,390,0)
    schedule_stage(tmp_path,219)
    assert profile_for(tmp_path,219)["stage"] == 1


@pytest.mark.parametrize("field,value", [("layout","random"),("sensor",10),("verified",[600]),
                         ("rollout_only",True),("ppo_ticks",0),("motion_plan",{}),("actor_delta",0.)])
def test_unverified_results_cannot_raise_speed(tmp_path,field,value):
    from frc_rebuilt.rl.team_push import schedule_stage
    (tmp_path/"motion_schedule.json").write_text(json.dumps(dict(version=1,first_index=171,role="trial")))
    write_block(tmp_path,163,380)
    write_block(tmp_path,171,420,1)
    path=tmp_path/"0174_result.json"
    row=json.loads(path.read_bytes())
    row[field]=value
    path.write_text(json.dumps(row))
    schedule_stage(tmp_path,179)
    assert profile_for(tmp_path,179)["stage"] == 0
    assert json.loads((tmp_path/"motion_decision_0179.json").read_bytes())["reason"] == "incomplete"


@pytest.mark.parametrize("metric,value,expected", [("train",406,1),("evaluation",395,1),
                         ("blocked",9,1),("blocked",14,0),("recovery",56,0),("loaded",16,0),
                         ("typical",390,1),("score",570,1),("evaluation",361,0)])
def test_drive_promotion_gates(metric,value,expected):
    from frc_rebuilt.rl.team_push import next_stage
    base=dict(train=400, typical=400, evaluation=400, score=580, blocked=6, recovery=45, loaded=0)
    row=dict(base, train=412, typical=410, score=590, stage=1)
    assert next_stage(row,base)[0]==2
    row[metric]=value
    assert next_stage(row,base)[0]==expected



def test_selected_by_probes_uses_original_reference(tmp_path):
    from frc_rebuilt.rl.team_push import schedule_stage
    config = tmp_path/"motion_schedule.json"
    config.write_text(json.dumps(dict(version=1,first_index=171,role="trial",initial_stage=2)))
    write_block(tmp_path,163,400)
    schedule_stage(tmp_path,171)
    assert profile_for(tmp_path,171)["stage"] == 2
    write_block(tmp_path,171,406,2)
    schedule_stage(tmp_path,179)
    assert profile_for(tmp_path,179)["stage"] == 2
    write_block(tmp_path,179,370,2)
    schedule_stage(tmp_path,187)
    assert profile_for(tmp_path,187)["stage"] == 0
    assert json.loads((tmp_path/"motion_decision_0187.json").read_bytes())["reason"]=="regression"
    for value in [True, 0, 3, 1.5]:
        config.write_text(json.dumps(dict(version=1,first_index=171,role="trial",initial_stage=value)))
        with pytest.raises(ValueError):
            schedule_stage(tmp_path,195)
