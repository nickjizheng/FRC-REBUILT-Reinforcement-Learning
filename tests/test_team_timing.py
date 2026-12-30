"""Clock and 163-second continuous capture checks without starting Isaac."""
from pathlib import Path
from types import SimpleNamespace as NS
import json

import numpy as np
import pytest

from frc_rebuilt.rl import team_timing
from scripts.rl import team_capture, team_highlights, team_pace_report, export_team_video
from scripts.rl.render_team_record import validate
from scripts.rl.watch_team_physics import confirmed_depth_loss


def field(parity="red"):
    router=NS(scored={"blue":1}, score_events=[("blue",4)], match_first_inactive=parity,
              pending={4:(25.5,"blue",2,.5)}, exit_free_at={("blue",2):23.15})
    cfg=NS(episode_len_s=160,stage_d_first_inactive="rules",stage_d_synthetic_red_auto=(0,0))
    fuel=NS(get_world_poses=lambda:(np.zeros((504,3)),None))
    slots=[]
    for i in range(3):
        sm=NS(last_feed_time=19.7,feed_times=[12.5,19.7])
        controller=NS(state_machine=sm,last_shot_time=19.8,_ferry_release_until=-1.,
            _single_started_s=None, magazine=list(range(8)), shots_fired=0,
            chassis_pose=lambda:([.5,-2.,.01],[1.,0.,0.,0.]), _np=np.asarray,
            articulation=NS(get_joint_positions=lambda:[0.]*4),
            _mechanism_indices=dict(intake_fold=0,horizontal_retract=1,vertical_lower=2,shooter_lower=3))
        slots.append(NS(clock_s=23.-1e-11,router=router,stage_d_first_inactive=parity,
            stage_d_episode_seed=10,controller=controller,fuel=fuel,index=i,
            match_ferry_fired_this_step=set(),match_ferry_landed_this_step=set(),
            match_scored_this_step=[],custody=NS(fresh_score=0,recycled_score=0)))
    return NS(slots=slots,cfg=cfg,fuel_per_env=504)


@pytest.mark.parametrize("prior,expected",[("red","red"),(None,"blue")])
def test_clock_preserves_custody_and_rebases_shared_queue_once(prior,expected):
    env=field(prior)
    state=np.zeros((3,30),np.float32)
    obs=dict(proprio=state,privileged=np.zeros((3,21),np.float32))
    team_capture.resume_clock(env,obs)
    for s in env.slots:
        assert s.clock_s==20 and s.stage_d_first_inactive==expected
        assert s.router.match_first_inactive==expected
        assert s.router.pending=={4:(22.5,"blue",2,.5)}
        assert s.router.exit_free_at[("blue",2)]==pytest.approx(20.15)
        assert s.router.scored=={"blue":1} and s.router.score_events==[("blue",4)]
        assert s.controller.last_shot_time==pytest.approx(16.8)
        assert s.controller.state_machine.feed_times==pytest.approx([9.5,16.7])
        assert s.controller.state_machine.last_feed_time==pytest.approx(16.7)
    np.testing.assert_allclose(state[:,[7,12,-1]],[[.125,1.,.875]]*3)
    np.testing.assert_allclose(obs["privileged"][:,-1],.125)
    with pytest.raises(RuntimeError,match="clocks"):
        team_capture.resume_clock(env,obs)
    assert s.router.pending[4][0]==22.5


def test_clock_rejects_unsynchronized_slots():
    env=field()
    env.slots[2].clock_s=22.9
    with pytest.raises(RuntimeError,match="clocks"):
        team_capture.resume_clock(env,{})
    assert env.slots[0].router.pending[4][0]==25.5


def test_active_clock_and_legacy_horizon():
    ticks=[0,199,200,229,230,231,330,1629]
    assert [team_timing.active_tick(t,30) for t in ticks]==[0,199,200,200,200,201,300,1599]
    assert [team_timing.active_tick(t,0) for t in ticks]==ticks
    for value in (1,29,31,30.,True):
        with pytest.raises(ValueError):
            team_timing.frame_count(value)


def test_camera_retry_uses_most_recent_control_owner(tmp_path):
    err=tmp_path/"worker.err"
    message=b"frc_rebuilt.rl.camera.EmptyDepthFrameError: No usable depth for 0:shooter at stride 4, finite=0/230400, in_range=0"
    context=json.dumps(dict(attempt=4,slot=0,camera="shooter",positive_inf=230400))
    log=err.with_suffix(".log")
    log.write_text("TEAM_TICK 51 1599\nTEAM_AUTO 52 210\nSURROUND_DEPTH_CONTEXT "+context)
    assert confirmed_depth_loss(err,message,52)
    assert not confirmed_depth_loss(err,message,51)
    log.write_text("TEAM_AUTO 52 210\nTEAM_TICK 53 70\nSURROUND_DEPTH_CONTEXT "+context)
    assert not confirmed_depth_loss(err,message,52)
    assert confirmed_depth_loss(err,message,53)


def test_pause_and_final_frame_are_real_samples_and_keep_sensor_timing(tmp_path):
    env=field()
    root=tmp_path/"run"
    root.mkdir()
    (tmp_path/"run-audit"/"full_physics").mkdir(parents=True)
    capture=team_capture.start(root,env,9944,55,pause_ticks=30)
    drivers=[NS(phase="exit") for s in env.slots]
    cmd=np.array([[0,0,0,-1,1,-1,-1]]*3)
    state=np.zeros((3,30))
    s=env.slots[0]
    s.router.score_events=[]
    s.router.scored["blue"]=0
    for t in range(1630):
        if t==100:
            for d in drivers:
                d.phase="return"
        s.match_scored_this_step=[]
        if t in (199,310,1080,1331):
            s.controller.shots_fired+=1
        if t in (210,325,1090,1340):
            ball=t//10
            s.match_scored_this_step=[ball]
            s.router.score_events.append(("blue",ball))
            s.router.scored["blue"]+=1
            s.custody.fresh_score+=1
        if t==230:
            for d in drivers:
                d.phase="collect"
        capture.save(t,drivers,state,None if t==1629 else cmd)
    data=capture.trace.frames
    validate(data)
    assert data.shape==(1630,3)
    assert np.all(data[200:230]["phase"]=="disabled")
    assert np.all(data[230]["phase"]=="collect") and np.isnan(data[-1]["action"]).all()
    for key,t,j,k in (("shots",230,0,None),("action",200,1,5),("action",229,2,2),("phase",211,1,None)):
        tag=(t,j,k) if k is not None else (t,j)
        old=data[key][tag]
        data[key][tag]="exit" if key=="phase" else 9
        with pytest.raises(ValueError):
            validate(data)
        data[key][tag]=old
    data.flush()
    result=dict(index=55,stage="match",robots=3,fuel=504,cameras=12,layout="official",
                seed=9944,elapsed_s=159.9,pause_ticks=30,explore=True,team_score=4,sensor=4,
                verified=[4,0,0],auto_score=1,auto_goals=[1,0,0],parity="blue")
    team_highlights.publish(root/"0055_result.json",result)
    out=tmp_path/"out"
    row=team_highlights.verify(root,"main",55,out)
    dest=Path(row["out"])
    assert row["pause_ticks"]==30 and row["mode"]=="PPO"
    team_highlights.write_index(out,[row],{})
    assert "AUTO (1) + PPO" in (out/"matches.md").read_text(encoding="utf8")
    rows,focus,screen,res=export_team_video.read(root,55,dest)
    assert res["seconds"]==163 and res["verified_goal_events"]==4
    assert res["frames"]==1630
    captions=export_team_video.field_scoreboard(rows,"blue")
    assert "0:00:20.00,0:00:23.00" in captions and "DISABLED" in captions
    assert "0:00:23.00,0:00:33.00" in captions
    assert "0:02:42.90,0:02:43.00" in captions and "2:39.9" in captions
    camera=export_team_video.overlays(rows,focus,screen,"AUTO + PPO")
    assert "Disabled" in camera and "2:39.9" in camera
    paths=[dict(path=[],events=[]) for _ in drivers]
    (root/"0055_paths.json").write_text(json.dumps(paths))
    pace=team_pace_report.measure(row)
    assert (pace["first30"],pace["last55"],pace["last30"])==(2,2,1)
    result["auto_goals"]=[0,0,0]
    team_highlights.publish(root/"0055_result.json",result)
    with pytest.raises(ValueError,match="AUTO score"):
        export_team_video.read(root,55,dest)
