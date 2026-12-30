import json
import pytest

from scripts.rl.watch_team_physics import is_target, resume_index


@pytest.mark.parametrize("reason", ["Abnormal chassis height slot=2", "FUEL floor breach: slot=0"])
def test_exact_checkpoint_only(tmp_path,reason):
    err = tmp_path/"run.err"
    err.write_text("traceback\nRuntimeError: "+reason+"\n")
    (tmp_path/"progress.json").write_text(json.dumps({"index":28}))
    (tmp_path/"0027_team.pt").write_bytes(b"safe")
    assert resume_index(tmp_path,err) is None
    (tmp_path/"latest_team.pt").write_bytes(b"bad")
    assert resume_index(tmp_path,err) is None
    (tmp_path/"latest_team.pt").write_bytes(b"safe")
    assert resume_index(tmp_path,err)==28
    for name in ("0028_result.json","0028_team.pt","complete.json","STOP"):
        (tmp_path/name).touch()
        assert resume_index(tmp_path,err) is None
        (tmp_path/name).unlink()
    err.write_text("RuntimeError: other\n")
    assert resume_index(tmp_path,err) is None
    msg = "RuntimeError: Rejected simulator step seed=9929 tick=523 unhealthy=[0] resets={0: ('return', 'unhealthy')} nonfinite_rewards="
    err.write_text(msg+"[]")
    assert resume_index(tmp_path,err)==28
    err.write_text(msg+"[0]")
    assert resume_index(tmp_path,err) is None


def test_only_attaches_to_the_named_run(tmp_path):
    cmd=["python.exe","-B","scripts/rl/train_team.py","--out",str(tmp_path)]
    assert is_target(cmd,tmp_path)
    assert not is_target(cmd,tmp_path/"different")
    assert not is_target(cmd[3:],tmp_path)


def test_branch_at_first_match_requires_the_recorded_parent(tmp_path):
    from hashlib import sha256
    trial = tmp_path/"trial"
    trial.mkdir()
    err = trial/"worker.err"
    err.write_text("RuntimeError: Abnormal chassis height slot=1")
    (trial/"progress.json").write_text(json.dumps({"index":25}))
    parent = tmp_path/"0024_team.pt"
    parent.write_bytes(b"match24")
    (trial/"team_config.json").write_text(json.dumps({"parent_sha256":sha256(b"match24").hexdigest()}))
    assert resume_index(trial,err,parent)==25
    parent.write_bytes(b"changed")
    assert resume_index(trial,err,parent) is None
