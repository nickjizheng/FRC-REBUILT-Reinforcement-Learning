"""Exercise the local monitor without importing Isaac or any checkpoints."""
import json
from pathlib import Path
import shutil
import subprocess
from threading import Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from scripts.rl.match_dashboard import serve
from scripts.rl.team_dashboard import TeamView


@pytest.mark.skipif(not shutil.which("node"), reason="Node needed for the dashboard labels")
def test_alliance_setup_comes_from_displayed_match():
    # Execute the browser helper in isolation, with no Isaac or live monitor.
    js = Path(__file__).resolve().parents[1]/"scripts/rl/team_dashboard.js"
    script = """
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync(process.argv[1],'utf8');
const setup = require('node:vm').runInNewContext(source.split('(()=>{')[0]+';allianceSetup');
const stock = {contact_contract:{template:'v10'}};
const shooter = {profile:{guide:6.7,only_at_stop:true,long_map:[[3,0,0],[3.4,-.1,0],[3.85,0,0]]}};
const current = {...stock,sender:shooter,auto_score:165,auto_horn:{shots:[59,62,54]}};
assert.equal(setup(current).shooter,'Faster close feed + range tuning');
assert.equal(setup(current).hopper,'Original');
assert.equal(setup(current).fuel,'Standard');
assert.equal(setup(current).fuel,setup(stock).fuel);
assert.equal(setup(current).hopper,setup(stock).hopper);
assert.equal(setup(current).accuracy,'165 / 175 · 94.3%');
const paused={auto_score:200,auto_horn:{sensor:192,shots:[69,70,74]},opening:{version:2,params:{center_preload:true}}};
assert.equal(setup(paused).accuracy,'192 / 213 · 90.1%');
assert.equal(setup(paused).split,'AUTO 192 + 8 during pause');
assert.equal(setup(paused).route,'AUTO v2 · Center preload');
assert.equal(setup({...current,opening:{version:1}}).route,'AUTO v1');
assert.equal(setup(current).split,'AUTO 165');
assert.equal(setup(stock).split,null);
assert.equal(setup({auto_score:2,auto_horn:{sensor:0,shots:[2,0,0]}}).split,'AUTO 0 + 2 during pause');
assert.equal(setup(stock).shooter,'Standard');
assert.equal(setup(stock).accuracy,null);
assert.equal(setup({}).hopper,'Unrecorded');
assert.equal(setup({}).fuel,'Unrecorded');
assert.equal(setup({contact_contract:{template:'v11'}}).hopper,'Expanded');
assert.equal(setup({contact_contract:{template:'v11'}}).fuel,'Standard');
assert.equal(setup({contact_contract:{template:'v15'}}).hopper,'Original');
assert.equal(setup({contact_contract:{template:'v15'}}).fuel,'Increased · calibrated rollers');
assert.equal(setup(current).collection,null);
const memory={tempo:{pickup_memory:true}};
assert.equal(setup(memory).collection,'Pickup memory');
assert.equal(setup({...memory,collection_plan:{capacity:84}}).collection,'Pickup memory · 84 FUEL reference · Pickup credit');
for(const v of ['v12','v13','v14']){
  const s=setup({contact_contract:{template:v},sender:{profile:{guide:6.7,only_at_stop:true}}});
  assert.equal(s.hopper,'Original');
  assert.equal(s.fuel,'Increased');
  assert.equal(s.shooter,'Faster close feed');
}
"""
    subprocess.run(["node", "-e", script, str(js)], check=True)


@pytest.fixture
def team(tmp_path):
    base = tmp_path / "team"
    base.mkdir()
    data = dict(index=3, seed=9904, stage="match", robots=3, layout="official",
                verified=[3,0,4], team_score=7, sensor=7, clock_s=20, elapsed_s=20,
                phases=["return","shoot","collect"], first_exit_s=[1.4,1.4,5],
                load=[2,57,10], raw_passes=[0,0,2], xy=[[1,-5],[0,-6],[-1,0]],
                parity="blue")
    paths = [dict(path=[[t, "shoot", 1, -5, 57, 0, 0, 0,0,0,-1,-1,1,-1]
                        for t in range(200)]) for _ in range(3)]
    for i in range(200):
        paths[0]["path"][i][12] = -1
        paths[2]["path"][i][5] = i // 10
    (base/"0003_paths.json").write_text(json.dumps(paths))
    (base/"0003_result.json").write_text(json.dumps(data))
    (base/"0002_result.json").write_text(json.dumps(dict(data,index=2,stage="shift_drill")))
    (base/"progress.json").write_text(json.dumps(data))
    return base


def test_continuation_excludes_the_parent_score_from_new_matches(team):
    current = json.loads((team/"progress.json").read_bytes())
    (team/"0002_result.json").write_text(json.dumps(dict(current, index=2)))
    (team/"team_continuation.json").write_text(json.dumps(dict(first_index=3)))
    monitor = TeamView(team)
    assert [r["index"] for r in monitor.read()["history"]] == [3]
    assert monitor.replay(2) is None


def test_frozen_match_excludes_checkpoint_dependency_and_finishes(team):
    current = json.loads((team/"progress.json").read_bytes())
    (team/"progress.json").write_text(json.dumps(dict(current,rollout_only=True)))
    (team/"0001_result.json").write_text(json.dumps(dict(current,index=1)))
    monitor = TeamView(team)
    assert [r["index"] for r in monitor.read()["history"]] == [3]
    assert monitor.read()["status"] == "Live"
    (team/"rollout_done.json").write_text('{"index":3}')
    assert monitor.read()["status"] == "Finished"


def test_shared_score_trails_freshness_and_reset(team,monkeypatch):
    monitor = TeamView(team)
    read = monitor.read()
    assert len(read["history"]) == 1 and read["live"]["team_score"] == 7
    assert read["status"] == "Live" and read["live"]["feed_open"]
    assert read["history"][0]["holds"] == [dict(robot=1,tick=0)]
    assert len(monitor.read()["trail"]) == 1
    row = dict(read["live"], clock_s=21)
    (team/"progress.json").write_text(json.dumps(row))
    assert len(monitor.read()["trail"]) == 2
    (team/"progress.json").write_text(json.dumps(dict(row,index=4)))
    assert len(monitor.read()["trail"]) == 1
    monkeypatch.setattr("scripts.rl.team_dashboard.time.time",lambda:read["updated"]+50)
    assert monitor.read()["status"] == "Stale"
    (team/"complete.json").touch()
    assert monitor.read()["status"] == "Finished"


def test_playback_excludes_blackout_and_rejects_corrupt_traces(team,monkeypatch):
    view = TeamView(team)
    detail = view.replay(3)
    assert len(detail["paths"][0]) == 201
    assert detail["paths"][2][-1] == [-1,0,10,4,"collect"]
    assert view.replay(2) is None
    monkeypatch.setattr("scripts.rl.team_dashboard.blue_score_window_open", lambda t,p:t < 10.)
    assert view.replay(3)["holds"] == []
    path = team/"0003_paths.json"
    records = json.loads(path.read_text())
    records[2]["path"].pop()
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        view.replay(3)
    assert view.read()["history"][0]["holds"] is None
    row = json.loads((team/"progress.json").read_text())
    (team/"progress.json").write_text(json.dumps(dict(row,team_score=21)))
    with pytest.raises(ValueError):
        view.read()


def test_team_api_is_opt_in_and_read_only(team,tmp_path):
    for enabled in (True,False):
        with serve(tmp_path,0,team if enabled else None) as server:
            thread = Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base+"/api/state",timeout=3) as response:
                    assert json.load(response)["team"] is enabled
                blocked = ["/team_config.json","/api/team/0002","/api/team/../","/api/team/0003_team.pt"]
                if enabled:
                    for path in ("/team","/team.css","/team.js","/api/team","/api/team/0003"):
                        with urlopen(base+path,timeout=3) as response:
                            assert response.headers["Cache-Control"] == "no-store"
                            assert len(response.read()) > 100
                else:
                    blocked += ["/team","/api/team"]
                for path in blocked:
                    with pytest.raises(HTTPError) as exc:
                        urlopen(base+path,timeout=3)
                    assert exc.value.code == 404
            finally:
                server.shutdown()
                thread.join(timeout=2)
