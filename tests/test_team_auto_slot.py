from scripts.rl import team_night as n


def test_slot_waits_for_complete_match_then_reserves_only_credit(tmp_path):
    cfg = {"first":115, "until":900., "attempts":2}
    assert not n.reserve_auto(tmp_path, {}, [], {}, 100.)
    n.publish(tmp_path/"auto_slot.json", cfg)
    assert not n.reserve_auto(tmp_path, {}, [], {"credit":(114,"continue")}, 100.)
    assert not n.reserve_auto(tmp_path, {}, [], {"credit":(115,"retry")}, 100.)
    state = {}
    ready = {"main":(123,"continue"),"credit":(115,"continue")}
    assert n.reserve_auto(tmp_path,state,[],ready,100.)
    assert ready == {"main":(123,"continue")}
    assert not n.reserve_auto(tmp_path,state,[],{"credit":(115,"continue")},900.)
    state["auto_attempts"] = 2
    assert not n.reserve_auto(tmp_path,state,[],{"credit":(115,"continue")},100.)


def test_keep_stronger_branch_training(tmp_path):
    n.publish(tmp_path/"auto_slot.json",dict(first=115,until=1000.,attempts=3,branch="main"))
    ready = {"main":(115,"continue"),"credit":(115,"continue")}
    state = {}
    assert n.reserve_auto(tmp_path,state,[],ready,500.)
    assert state["auto_branch"]=="main" and ready=={"credit":(115,"continue")}


def test_slot_preserves_live_worker_even_after_deadline(tmp_path):
    out=tmp_path/"auto_consistency"
    alive = [(231, ["python.exe","scripts/rl/optimize_auto.py","--out",str(out)])]
    ready = {"credit":(115,"continue")}
    state = {}
    assert n.reserve_auto(tmp_path,state,alive,ready,1000.)
    assert state["auto_pids"]==[231] and not ready
    n.publish(tmp_path/"auto_slot.json",dict(first=115,until=2000.,attempts=2))
    out.mkdir()
    (out/"complete.json").touch()
    assert not n.reserve_auto(tmp_path,state,[],{"credit":(115,"continue")},1000.)
    (out/"complete.json").unlink()
    (out/"STOP").touch()
    assert not n.reserve_auto(tmp_path,state,[],{"credit":(115,"continue")},1000.)
