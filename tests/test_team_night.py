import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from scripts.rl import team_highlights as clips, team_night as night


def new_run(tmp):
    p=tmp/"experiment"
    p.mkdir()
    (p/"0034_team.pt").write_bytes(b"good")
    (p/"latest_team.pt").write_bytes(b"good")
    clips.publish(p/"0034_result.json",dict(index=34,elapsed_s=159.9))
    clips.publish(p/"progress.json",dict(index=35))
    return p


def test_continuation_is_fail_closed(tmp_path):
    run=new_run(tmp_path)
    err=run/"test.err"
    assert night.continuation(run,err,{})[0] is None
    err.write_text("RuntimeError: Rejected simulator step seed=1 tick=1 unhealthy=[2] resets={2: ('shoot', 'unhealthy')} nonfinite_rewards=[]\n")
    assert night.continuation(run,err,{})==(35,"retry")
    assert night.continuation(run,err,{"35":2})[0] is None
    clips.publish(run/"complete.json",dict(episodes=35))
    assert night.continuation(run,err,{})==(35,"continue")
    (run/"latest_team.pt").write_bytes(b"partial")
    with pytest.raises(ValueError):
        night.continuation(run,err,{})
    (run/"STOP").touch()
    assert night.continuation(run,err,{})==(None,"STOP")


def test_memory_cutoff_retries_only_explicit_interrupted_rollout(tmp_path):
    run=new_run(tmp_path)
    err=run/"test.err"
    message="RuntimeError: Stopping optional simulator to protect training. Windows commit available 1328 MiB, need 1536 MiB."
    err.write_text(message+"\n")
    assert night.continuation(run,err,{})==(35,"retry")
    assert night.continuation(run,err,{"35":2})[0] is None
    for bad in (message+" (other failure)", message.replace("1536","14720"),
                message.replace("1328","2000"),message+"\nRuntimeError: unsafe"):
        err.write_text(bad)
        assert night.continuation(run,err,{})[0] is None
    err.write_text(message)
    clips.publish(run/"progress.json",dict(index=34))
    assert night.continuation(run,err,{})[0] is None


def test_physics_hang_requires_a_valid_receipt_and_retry_budget(tmp_path,monkeypatch):
    run=new_run(tmp_path)
    err=run/"frozen.err"
    err.write_text("Timeout (0:00:35)!\n")
    assert night.continuation(run,err,{})[0] is None
    monkeypatch.setattr(night.team_hang,"retriable",lambda d,e,n: d==run and e==err and n==35)
    assert night.continuation(run,err,{})==(35,"retry")
    assert night.continuation(run,err,{"35":2})[0] is None
    (run/"STOP").touch()
    assert night.continuation(run,err,{})==(None,"STOP")


def test_depth_loss_retries_only_matching_exhausted_match(tmp_path):
    run=new_run(tmp_path)
    err=run/"test.err"
    msg="frc_rebuilt.rl.camera.EmptyDepthFrameError: No usable depth for 0:shooter at stride 4, finite=0/230400, in_range=0"
    err.write_text(msg)
    ctx=dict(slot=0,camera="shooter",attempt=4,positive_inf=230400)
    def record(i=35,**fields):
        err.with_suffix(".log").write_text(f"TEAM_TICK {i} 1220\nSURROUND_DEPTH_CONTEXT "+json.dumps({**ctx,**fields}))
        return night.continuation(run,err,{})[0]
    assert night.continuation(run,err,{})[0] is None
    assert record()==35 and night.resume_index(run,err) is None
    assert night.continuation(run,err,{"35":2})[0] is None
    for bad in [dict(i=34),dict(slot=1),dict(camera="right"),dict(attempt=3),dict(positive_inf=230399)]:
        assert record(**bad) is None
    err.write_text(msg+"\nRuntimeError: unrelated")
    assert record() is None


def test_serve_the_longest_waiting_worker_when_only_one_slot_is_free():
    jobs={"main":dict(age_s=2),"ferry":dict(age_s=1755)}
    ready={"main":(51,"continue"),"ferry":(40,"retry")}
    assert night.next_worker(ready,jobs)=="ferry"
    jobs["main"]["age_s"]=2000
    assert night.next_worker(ready,jobs)=="main"
    assert night.next_worker({"main":ready["main"]},jobs)=="main"


def test_waits_for_training_and_evaluation_boundaries():
    for n in (27,28,33,34):
        assert night.boundary(n)==35
    assert night.boundary(35)==43
    assert night.boundary(43)==51


def test_a_new_opening_can_start_before_queued_video(tmp_path):
    run=new_run(tmp_path)
    runs={"main":run}
    ready={"main":(55,"continue")}
    assert night.opening_due(runs,ready) is None
    clips.publish(run/"team_opening.json",dict(first_index=55))
    assert night.opening_due(runs,ready)=="main"
    assert night.opening_due(runs,{}) is None
    assert night.opening_due(runs,{"main":(59,"continue")}) is None


def test_launch_preserves_source_optimizer_lineage_and_stop(tmp_path,monkeypatch):
    run=new_run(tmp_path)
    clips.publish(run/"complete.json",dict(episodes=35))
    cfg=dict(source="123.pt",parent="0024_team.pt")
    log=[]
    def start(cmd,**kw):
        log.append(cmd)
        return NS(pid=12)
    monkeypatch.setattr(night.subprocess,"Popen",start)
    monkeypatch.setattr(night.subprocess,"CREATE_NO_WINDOW",0,raising=False)
    monkeypatch.setattr(night,"processes",lambda: [(2,["python","scripts/rl/train_team.py","--out",str(run)])])
    def go(t=2**32):
        return night.launch(cfg,tmp_path,run,"ferry",35,t,"continue")
    assert go() is None
    monkeypatch.setattr(night,"processes",lambda: [])
    assert go(0) is None
    assert (run/"complete.json").exists()
    assert go().endswith(".err")
    assert len(log)==1 and "--receive-v2" in log[0]
    assert log[0][log[0].index("--episodes")+1]=="43"
    assert log[0][-1]=="0024_team.pt"
    assert night.checkpoint(run)==35
    assert not (run/"complete.json").exists()
    assert (run.with_name("experiment-audit")/"full_physics").is_dir()


def test_milestones_and_best(tmp_path):
    def row(n):
        out=tmp_path/str(n)
        out.mkdir()
        return dict(score=n,out=str(out),sha256=str(n))
    def done(r):
        dest=Path(r["out"])
        (dest/"game.mp4").write_bytes(b"game")
        clips.publish(dest/"ready.json",dict(file="game.mp4",size=4,sha256=r["sha256"],score=r["score"]))
    low,first,upgrade,second,top=map(row,(499,500,540,550,557))
    assert clips.queued([low]) is None
    (Path(low["out"])/"REQUEST").touch()
    assert clips.queued([low])==low
    done(low)
    assert clips.queued([low]) is None
    assert clips.queued([first,low])==first
    done(first)
    assert clips.queued([upgrade,first]) is None
    assert clips.queued([upgrade,first],final=True)==upgrade
    assert clips.queued([second,first])==second
    done(second)
    assert clips.queued([top,second,first]) is None
    assert clips.queued([top,second,first],final=True)==top
    done(top)
    assert clips.queued([top,second,first],final=True) is None
    top["layout"]="random"
    upgrade["layout"]="official"
    assert clips.queued([top,upgrade])==upgrade
    done(upgrade)
    assert clips.queued([top,upgrade]) is None
    official_550=dict(row(551),layout="official")
    assert clips.queued([top,official_550,upgrade])==official_550
    for score in (600,650,700):
        milestone = row(score)
        assert clips.queued([milestone,top]) == milestone
        done(milestone)
        assert clips.queued([row(score+1),milestone,top]) is None
        official = dict(row(score+2),layout="official")
        assert clips.queued([milestone,official,upgrade]) == official
    (Path(top["out"])/"game.mp4").write_bytes(b"")
    assert clips.movie(top) is None


def test_unfinished_matches_are_never_ranked(tmp_path):
    run=new_run(tmp_path)
    clips.publish(run/"0035_capture.json",dict(frames=100))
    out=tmp_path/"highlights"
    rows,errors=clips.catalogue({"main":run},out)
    assert rows==[] and errors=={}
    clips.publish(run/"0034_capture.json",dict(archive="missing"))
    rows,errors=clips.catalogue({"main":run},out)
    assert rows==[] and "main-34" in errors


def test_windows_reader_lock_does_not_stop_supervision(tmp_path,monkeypatch):
    status=tmp_path/"status.json"
    clips.publish(status,{"ok":False})
    original=Path.replace
    calls=[]
    def busy(path,dest):
        calls.append(dest)
        if len(calls)<3:
            raise PermissionError("reader still open")
        return original(path,dest)
    monkeypatch.setattr(Path,"replace",busy)
    monkeypatch.setattr(clips.time,"sleep",lambda _:None)
    clips.publish(status,{"ok":True})
    assert len(calls)==3 and clips.load(status)["ok"]
