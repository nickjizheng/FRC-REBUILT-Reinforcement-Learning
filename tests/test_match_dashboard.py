"""Synthetic run folders only. No simulator or controller is launched."""
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from scripts.rl import match_dashboard as dash


@pytest.fixture
def run(tmp_path):
    base = tmp_path / "test"
    base.mkdir()
    (base / "watch.json").write_text(json.dumps(dict(status="running", attempt=7, timestamp=100,
        fields=2, log="worker_007.log", idle_s=2, commit_free_mib=21234)))
    (base / "worker_007.log").write_text(
        "VECENV_CAMERAS_READY True\nBATCH_START 0074_train match 42 2\n"
        "CYCLE_PACE 0074_train neural_return_v5 retained baseline\n"
        "OVERNIGHT_TICK 280 [('shoot', 20, 51), ('return', 38, 0)] 6.4\n"
    )
    return base


def append(run, line):
    with (run/"worker_007.log").open("a") as handle:
        handle.write(line)


def test_score_from_verified_log_and_current_batch_only(run):
    append(run, "OVERNIGHT_TICK 300 [('shoot', 2, 70),")
    result = dash.live(run, 101)
    assert result["status"] == "running" and result["id"] == "0074"
    assert result["kind"] == "train" and result["pace"] == "neural_return_v5"
    assert result["tick"] == result["scoreTick"] == 280
    assert result["rate"] == 6.4 and result["cameras"] is True
    assert result["fields"][0]["score"] == 51 and result["fields"][1]["score"] == 0
    assert result["fields"][0]["shots"] is None
    append(run, "\nBATCH_DONE {}\nBATCH_START 0075_control match 48 2\n")
    now = dash.live(run, 102)
    assert now["id"] == "0075" and now["kind"] == "control"
    assert not now["fields"] and now["scoreTick"] is None


def test_live_trace_never_overrides_score_or_displays_torn_rows(run):
    folder = run.parent / "test-audit" / "step_traces"
    folder.mkdir(parents=True)
    path = folder / "seed_42_abc.npy"
    frames = np.zeros((4, 2), dtype=[
        ("tick","i4"), ("state","f4",7), ("drive","f4",3), ("phase","U12"),
        ("load","i4"), ("shots","i4"), ("released","i4"), ("fuel","f4",(4,3))])
    frames["tick"] = [[283,283],[284,-1],[281,281],[282,282]]
    frames["phase"] = "collect"
    frames["state"][0,0,:4] = [.25,-.5,1.,0.]
    frames["load"][0,0] = 25
    frames["shots"][0,0] = 55
    frames["released"] = 900
    frames["fuel"] = [[.5,2,.1],[10,2,-2],[np.nan,0,1],[0,9,.3]]
    np.save(path, frames)
    append(run, f"STEP_TRACE {path}\n")
    snap = dash.live(run,101)
    first = snap["fields"][0]
    assert snap["tick"] == 283 and snap["scoreTick"] == 280
    assert first["score"] == 51 and first["shots"] == 55 and first["load"] == 25
    assert first["pose"][:2] == [2.,-4.] and first["fuel"] == [[.5,2.]]
    assert first["phase"] == "collect" and len(first["trail"]) == 3
    json.dumps(snap,allow_nan=False)
    append(run, f"BATCH_START 0075_train match 44 2\nSTEP_TRACE {path}\n")
    assert not dash.live(run,102)["fields"]


def test_recovers_and_excludes_interrupted_matches(run):
    (run/"stalled_0074_train_42_004.json").write_text("{}")
    assert dash.live(run,102)["retries"] == 1
    assert dash.live(run,180)["status"] == "stale"
    (run/"watch.json").write_text(json.dumps(dict(status="recovering", attempt=7, timestamp=104)))
    assert dash.live(run,105)["status"] == "recovering"
    (run/"DAY_COMPLETE").touch()
    assert dash.live(run,105)["status"] == "complete"


def test_count_failed_sensor_attempts_without_double_counting_stalls(run):
    (run/"worker_005.log").write_text("BATCH_START 0074_train match 42 2\n")
    (run/"worker_006.log").write_text("BATCH_START 0074_train match 42 2\n")
    (run/"stalled_0074_train_42_005.json").write_text("{}")
    assert dash.live(run,102)["retries"] == 2


def test_frozen_log_and_camera_readiness_are_distinct(run):
    w = run/"watch.json"
    w.write_text(json.dumps(dict(json.loads(w.read_text()), idle_s=57)))
    assert dash.live(run,101)["status"] == "stalled"
    append(run,"BATCH_DONE {}\n")
    assert not dash.live(run,101)["fields"]
    w.write_text("{")
    assert dash.live(run,102)["status"] != "running"


def test_dashboard_serves_only_read_only_routes(run):
    with dash.serve(run,0) as httpd:
        assert httpd.server_address[0] == "127.0.0.1"
        t = Thread(target=httpd.serve_forever,daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{httpd.server_port}"
            with urlopen(base+"/api/state",timeout=3) as result:
                assert json.load(result)["live"]["id"] == "0074"
                assert "no-store" in result.headers["Cache-Control"]
            for path in ("/", "/dashboard.css", "/dashboard.js"):
                with urlopen(base+path,timeout=3) as result:
                    assert len(result.read()) > 100
            for path in ("/api/match/9999", "/watch.json", "/../config.json", "/api/match/../"):
                with pytest.raises(HTTPError) as exc:
                    urlopen(base+path,timeout=3)
                assert exc.value.code == 404
        finally:
            httpd.shutdown()
            t.join(timeout=2)
