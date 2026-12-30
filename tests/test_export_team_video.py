"""Reject truncated captures, wrong runs and mismatches with the shared HUB."""
import json
import numpy as np
import pytest
from scripts.rl.export_team_video import read, overlays, field_scoreboard, hub_label, rapid_return
from scripts.rl.render_team_record import prepare
from scripts.rl.step_trace import start_trace
from types import SimpleNamespace as NS


def test_three_shared_robots_and_one_hub(tmp_path):
    root=tmp_path/"demo"
    frames=tmp_path/"demo-audit"/"full_physics"
    frames.mkdir(parents=True)
    root.mkdir()
    a=start_trace(root,NS(slots=[None]*3,fuel_per_env=504),1).frames
    a["tick"]=np.arange(1600)[:,None]
    a["phase"]="collect"
    a["chassis_wxyz"][:,:,0]=1.
    a["goals"][3:,2]=1
    a["shots"][1:,2]=1
    a["fuel"][3:,:,2,:]=[9.5,0.,-2.]
    a.flush()
    out=tmp_path/"video"
    prepare(frames/next(frames.iterdir()).name,out)
    (root/"0017_result.json").write_text(json.dumps(dict(index=17,team_score=1,sensor=1,verified=[0,0,1])))
    data=dict(archive=str(a.filename),sensor=1,frames=1600,events=[dict(tick=3,robot=2,goal=[2])])
    manifest=root/"0017_capture.json"
    manifest.write_text(json.dumps(data))
    rows,focus,screen,result=read(root,17,out)
    assert result["verified_goal_events"]==result["all_queue_entries"]==1
    subs=overlays(rows,focus,screen,"POLICY 17")
    assert "0:02:39.90,0:02:40.00" in subs and "R3   HUB" in subs
    clean=field_scoreboard(rows,"blue")
    assert "PlayResY: 648" in clean and "ENDGAME" in clean
    assert "0:02:39.90,0:02:40.00" in clean and "2:39.9" in clean
    assert all(k not in clean for k in ("R1", "R2", "R3", "CAMERA", "SHOOTER", "INTAKE"))
    data["sensor_events"]=[[3,2]]
    manifest.write_text(json.dumps(data))
    assert read(root,17,out)[-1]["raw_triggers_checked"]
    for wrong in ([[3,3]],[[4,2]],[[3,2],[3,2]],[]):
        data["sensor_events"]=wrong
        manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError,match="trigger IDs"):
            read(root,17,out)
    del data["sensor_events"]
    data["events"][0]["goal"]=[3]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="unique physical FUEL"):
        read(root,17,out)
    data["events"][0]["goal"]=[2]
    data["events"][0]["tick"]=2
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="credited goal"):
        read(root,17,out)


def test_field_status_uses_hub_sensor_grace_not_feeder_cutoff():
    for t in (299,550,799,1050,1599):
        assert hub_label(t,"blue")[0]=="HUB ACTIVE"
    for t in (300,330,800,830):
        assert hub_label(t,"blue")[0]=="SCORING GRACE"
    for t in (331,549,831,1049):
        assert hub_label(t,"blue")[0]=="HUB INACTIVE"
    assert hub_label(331,"red")[0]=="HUB ACTIVE"
    assert hub_label(550,"red")[0]=="SCORING GRACE"


def test_short_queue_visit_needs_both_crossings_and_a_blue_exit():
    # Measured run 33, FUEL 184. No pen position survived to the next 10 Hz tick.
    p=np.array([[-.05074,-3.76462,1.87740],[-.15078,-3.57658,1.40559],
                [.44651,-2.92364,.85937]],dtype=np.float32)
    assert rapid_return(p,2)
    assert not rapid_return(p,1)
    for row,axis,value in [(0,2,1.78),(1,2,1.56),(0,0,1.),(1,0,.37),(2,2,.18),(2,0,.7),(2,1,-3.57)]:
        altered=p.copy()
        altered[row,axis]=value
        assert not rapid_return(altered,2)
    p[:,1]*=-1
    assert not rapid_return(p,2)


def test_fuel_overlapping_throat_before_fast_release():
    p=np.array([[-.27995,-3.55654,1.84867],[-.13834,-3.47437,1.46535],
                [-.12482,-2.91643,.86357]],dtype=np.float32)
    assert rapid_return(p,2)
    p[1,0]=-.41
    assert not rapid_return(p,2)
