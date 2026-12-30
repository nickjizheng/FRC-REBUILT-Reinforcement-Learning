"""Synthetic watchdog fixtures. Never inspect or signal real processes."""
import json
import os
import time
from types import SimpleNamespace

import pytest

from scripts.rl import team_hang as hang


DUMP = ('Timeout (0:00:35)!\nThread 0x0001 (most recent call first):\n'
        '  File "isaac/physics_context.py", line 565 in _step\n'
        '  File "scripts/rl/train_team.py", line 239 in rollout\n')


@pytest.fixture
def stalled(tmp_path, monkeypatch):
    run = tmp_path
    err = run / "night_0056.err"
    err.write_text(DUMP * 6)
    err.with_suffix(".log").write_text("TEAM_TICK 57 900\n")
    (run / "team_config.json").write_text(json.dumps(dict(source=str(run / "source.pt"))))
    (run / "progress.json").write_text(json.dumps(dict(index=57, stage="match", robots=3,
                                                       elapsed_s=90, physical_s=93)))
    old = time.time() - 370
    for file in (run / "progress.json", err.with_suffix(".log")):
        os.utime(file, (old, old))
    for name in ("0056_team.pt", "latest_team.pt"):
        (run / name).write_bytes(b"checkpoint")
    killed = []
    flags = ["-B", "-u", "scripts/rl/train_team.py", "--source", str(run / "source.pt"),
             "--out", str(run), "--robots", "3", "--episodes", "59", "--finish-at", "100"]

    def worker(pid, ppid, threads):
        exe = str(run / str(pid) / "python.exe")
        return SimpleNamespace(pid=pid, ppid=lambda: ppid, num_threads=lambda: threads,
            cwd=lambda: str(hang.ROOT), exe=lambda: exe, create_time=lambda: err.stat().st_ctime,
            cmdline=lambda: [exe] + flags, terminate=lambda: killed.append(pid),
            wait=lambda timeout: 1, is_running=lambda: True)

    procs = {701: worker(701, 999, 2), 702: worker(702, 701, 190)}
    monkeypatch.setattr(hang.psutil, "Process", procs.__getitem__)
    return run, err, procs, killed


def test_only_child_and_receipt_bound_to_logs(stalled):
    run, err, procs, killed = stalled
    assert hang.confirmed(run, err, 57)
    assert not hang.retriable(run, err, 57)
    assert hang.recover(run, err, 57, [702, 701])
    assert killed == [702]
    assert hang.retriable(run, err, 57)
    assert not hang.recover(run, err, 57, list(procs))
    assert not hang.retriable(run, err, 58)
    err.write_text(7 * DUMP)
    assert not hang.retriable(run, err, 57)


def test_resumed_between_evidence_and_process_check(stalled):
    run, err, procs, killed = stalled
    def now_running():
        (run / "progress.json").touch()
        return True
    procs[702].is_running = now_running
    assert not hang.recover(run, err, 57, list(procs))
    assert not killed


def test_auto_marker_uses_physical_time(stalled):
    run, err, _, _ = stalled
    progress = run / "progress.json"
    stamp = progress.stat().st_mtime
    state = json.loads(progress.read_bytes())
    state.update(elapsed_s=20, physical_s=21)
    progress.write_text(json.dumps(state))
    os.utime(progress, (stamp, stamp))
    for tick in (200, 210):
        log = err.with_suffix(".log")
        log.write_text(f"TEAM_AUTO 57 {tick}\n")
        os.utime(log, (stamp, stamp))
        assert hang.confirmed(run, err, 57) == (tick == 210)


@pytest.mark.parametrize("fault", ["STOP", "0057_team.pt", "0057_result.json", "complete.json",
                                   "fresh", "checkpoint", "error", "tick", "missing", "mixed",
                                   "cwd", "ppid", "flags", "extra"])
def test_guard(stalled, fault):
    run, err, procs, killed = stalled
    if fault == "fresh":
        (run / "progress.json").touch()
    elif fault == "checkpoint":
        (run / "latest_team.pt").write_bytes(b"changed")
    elif fault == "error":
        err.write_text(DUMP * 6 + "RuntimeError: unrelated\n")
    elif fault == "tick":
        file = err.with_suffix(".log")
        stamp = file.stat().st_mtime
        file.write_text("TEAM_TICK 57 900\nTEAM_TICK 57 910\n")
        os.utime(file, (stamp, stamp))
    elif fault == "missing":
        err.write_text(DUMP * 5)
    elif fault == "mixed":
        err.write_text(DUMP * 6 + DUMP.replace("_step", "draw") + DUMP)
    elif fault == "cwd":
        procs[702].cwd = lambda: str(run)
    elif fault == "ppid":
        procs[702].ppid = lambda: 102
    elif fault == "flags":
        procs[702].cmdline = lambda: ["python", "scripts/rl/train_team.py"]
    elif fault == "extra":
        procs[703] = procs[702]
    else:
        (run / fault).touch()
    assert not hang.recover(run, err, 57, list(procs))
    assert not killed
    assert not err.with_suffix(".hung.json").exists()
