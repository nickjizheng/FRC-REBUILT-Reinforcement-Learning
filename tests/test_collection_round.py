import json
from pathlib import Path

import pytest

from scripts.rl import collection_round as run


def test_round_counts_only_updates_past_checkpoints():
    assert run.next_target(0) == 1760
    assert run.next_target(1760) == 26400
    assert run.next_target(23040) == 26400
    assert run.next_target(26400) == 51200
    assert run.next_target(199840) == 200000
    assert run.next_target(200000) is None
    with pytest.raises(ValueError):
        run.next_target(1790)


def test_restart_argv_uses_same_drill_and_remaining_budget(tmp_path):
    args = run.command(tmp_path / "run 2", tmp_path / "maps", tmp_path / "latest.pt", 23040)
    assert "--init" not in args and "--defer-usd" in args
    assert args[args.index("--updates") + 1] == "21"
    assert args[args.index("--stage") + 1] == "sustained_collect"
    assert args[args.index("--resume") + 1] == str(tmp_path / "latest.pt")
    assert args[args.index("--validation-seed") + 1] == "8206"


def test_only_match_trainer_with_correct_command_and_out(tmp_path):
    path = tmp_path / "out"
    args = run.command(path, tmp_path / "maps", tmp_path / "latest.pt", 23040)
    assert run.owns(args, path)
    assert not run.owns(args, tmp_path / "ou")
    assert not run.owns(["python", "other.py", "--out", str(path)], path)


def test_progress_watches_validation_output_and_ppo_rows_without_mtime(tmp_path):
    out = tmp_path / "pilot"
    out.mkdir()
    first = run.progress(out)
    (out/"metrics.jsonl").write_text("{}\n")
    second = run.progress(out)
    assert second != first
    Path(str(out)+".log").write_text("VALIDATION_STEP 50")
    assert run.progress(out) != second


def test_stopped_round_does_not_relaunch(tmp_path, monkeypatch):
    (tmp_path/"block_00.pid").write_text("123")
    (tmp_path/"STOP").touch()
    monkeypatch.setattr(run, "watch", lambda *a: None)
    monkeypatch.setattr(run, "launch", lambda *a: pytest.fail("duplicate trainer"))
    run.supervise(tmp_path, tmp_path/"maps")
    assert json.loads((tmp_path/"state.json").read_text())["status"] == "stopped"


def test_reject_false_success_and_incomplete_runs(tmp_path):
    stem = tmp_path / "block_00"
    stem.mkdir()
    log = Path(str(stem) + ".log")
    err = Path(str(stem) + ".err")
    log.write_text("VALIDATION_PASS {}\nSPATIAL_PASS train\n")
    err.write_text("")
    assert not run.finished(stem, 1760)
    (stem / "validation.json").write_text(json.dumps(
        dict(steps=1760, seed=8206, summary=dict(trials=8,by_layout={
            'official':dict(trials=4), 'random':dict(trials=4)}))))
    assert run.finished(stem, 1760)
    assert not run.finished(stem, 26400)
    err.write_text("PhysX error: will miss interactions")
    with pytest.raises(RuntimeError):
        run.finished(stem, 1760)


def test_trainer_chain_preserves_progress_across_recovery(tmp_path, monkeypatch):
    from unittest.mock import Mock

    (tmp_path/"block_00.pid").write_text("99")
    launched = []
    checkpoints = iter((640, 1760, 26400))
    monkeypatch.setattr(run, "TARGETS", (1760, 26400))
    monkeypatch.setattr(run, "checkpoint_steps", lambda path: next(checkpoints))

    def pilot_or_block(root, out, pid):
        out.mkdir()
        (out/"latest.pt").touch()
        stem = str(out)
        Path(stem+".err").write_text("")
        if not launched:
            Path(stem+".log").write_text("no output")
            return True
        Path(stem+".log").write_text("VALIDATION_PASS {}\nSPATIAL_PASS train\n")
        (out/"validation.json").write_text(json.dumps(dict(
            steps=run.next_target(launched[-1][1]), seed=8206,
            summary=dict(trials=8, by_layout=dict(official=dict(trials=4), random=dict(trials=4))))))

    def launch(root, out, maps, ckpt, steps):
        launched.append((ckpt.parent.name, steps))
        return Mock(pid=100+len(launched))

    monkeypatch.setattr(run, "watch", pilot_or_block)
    monkeypatch.setattr(run, "launch", launch)
    run.supervise(tmp_path, tmp_path/"maps")
    assert launched == [("block_00", 640), ("block_01", 1760)]
    assert json.loads((tmp_path/"state.json").read_text())["status"] == "complete"
    assert len((tmp_path/"validations.jsonl").read_text().splitlines()) == 2
