"""Fail-closed watchdog for a local Windows team worker stuck inside Isaac."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

import psutil


ROOT = Path(__file__).resolve().parents[2]
FAILURES = (OSError, ValueError, KeyError, IndexError, TypeError, psutil.Error)
TIMEOUT = b"Timeout (0:00:35)!"


def _stacks(data):
    blocks = data.replace(b"\r\n", b"\n").split(TIMEOUT)
    if len(blocks) < 7 or blocks[0].strip():
        return False
    for block in blocks[1:]:
        for line in block.splitlines():
            if line and not re.fullmatch(
                rb'(?:Thread 0x[\da-fA-F]+ \(most recent call first\):|  <no Python frame>|'
                rb'  File "[^"]+", line \d+ in .+)', line):
                return False
    for block in blocks[-6:]:
        # Both frames must be in the same thread, with the physics call on top.
        if not any(re.search(rb'^  File "[^"]*physics_context\.py", line \d+ in _step$', t, re.M)
                   and re.search(rb'^  File "[^"]*train_team\.py", line \d+ in rollout$', t, re.M)
                   for t in block.split(b"\nThread ")):
            return False
    return True


def _evidence(run, err, n, *, live):
    progress = run / "progress.json"
    log = err.with_suffix(".log")
    if (err.resolve().parent != run.resolve() or err.suffix != ".err" or n < 2
            or any((run / f).exists() for f in
                   ("STOP", "complete.json", f"{n:04}_result.json", f"{n:04}_team.pt"))):
        return None
    stamp = progress.stat().st_mtime_ns
    now = time.time()
    if now - stamp / 1e9 < 360:
        return None
    raw = progress.read_bytes()
    state = json.loads(raw)
    if (state["index"] != n or state["stage"] != "match" or state["robots"] != 3
            or not 0 < state["elapsed_s"] < 159.9):
        return None
    stdout = log.read_bytes()
    marker = stdout.rstrip().splitlines()[-1].split()
    if marker[0] not in (b"TEAM_TICK", b"TEAM_AUTO") or int(marker[1]) != n:
        return None
    tick = int(marker[2])
    clock = state["physical_s"] if marker[0] == b"TEAM_AUTO" else state["elapsed_s"]
    if tick / 10 != clock or abs(log.stat().st_mtime - stamp / 1e9) > 5:
        return None
    stderr = err.read_bytes()
    if (not _stacks(stderr) or err.stat().st_mtime < stamp / 1e9 + 175
            or (live and now - err.stat().st_mtime > 80)):
        return None
    previous = run / f"{n - 1:04}_team.pt"
    prior = hashlib.sha256(previous.read_bytes()).hexdigest()
    if (not previous.stat().st_size or prior != hashlib.sha256((run / "latest_team.pt").read_bytes()).hexdigest()
            or progress.stat().st_mtime_ns != stamp or (run / "STOP").exists()):
        return None
    return dict(index=n, tick=tick, error=str(err.resolve()), previous_sha256=prior,
                progress_mtime_ns=stamp, progress_sha256=hashlib.sha256(raw).hexdigest(),
                error_sha256=hashlib.sha256(stderr).hexdigest(), log_sha256=hashlib.sha256(stdout).hexdigest())


def confirmed(run: Path, err: Path, n: int) -> bool:
    try:
        return _evidence(run, err, n, live=True) is not None
    except FAILURES:
        return False


def _worker(run, err, n, pids):
    if len(pids) != 2 or len(set(pids)) != 2 or os.getpid() in pids:
        return None
    launcher, child = map(psutil.Process, pids)
    if launcher.ppid() == child.pid:
        launcher, child = child, launcher
    if (child.ppid() != launcher.pid or child.num_threads() < 10 or launcher.num_threads() > 5
            or child.exe() == launcher.exe()):
        return None
    cfg = json.loads((run / "team_config.json").read_bytes())
    cmd = child.cmdline()
    if (launcher.cmdline()[1:] != cmd[1:] or cmd[1:4] != ["-B", "-u", "scripts/rl/train_team.py"]
            or cmd[4:14:2] != ["--source", "--out", "--robots", "--episodes", "--finish-at"]
            or Path(cmd[5]).resolve() != Path(cfg["source"]).resolve()
            or Path(cmd[7]).resolve() != run.resolve() or cmd[9] != "3"
            or int(cmd[11]) != 3 + 8 * ((n - 3) // 8 + 1) or not float(cmd[13]) > 0):
        return None
    if cfg.get("receive_v2"):
        if len(cmd) != 17 or cmd[14:16] != ["--receive-v2", "--init-from"]:
            return None
    elif len(cmd) != 14:
        return None
    for process in (launcher, child):
        if (not process.is_running() or Path(process.cwd()).resolve() != ROOT
                or Path(process.exe()).name.lower() != "python.exe"
                or abs(process.create_time() - err.stat().st_ctime) > 5):
            return None
    return child


def recover(run: Path, err: Path, n: int, pids) -> bool:
    """Only terminate the worker behind the venv launcher. Never kill a tree."""
    try:
        receipt = err.with_suffix(".hung.json")
        evidence = _evidence(run, err, n, live=True)
        if not evidence or receipt.exists():
            return False
        child = _worker(run, err, n, pids)
        if child is None or _evidence(run, err, n, live=True) != evidence or not child.is_running():
            return False
        child.terminate()
        child.wait(timeout=20)
        if _evidence(run, err, n, live=False) != evidence:
            return False
        with receipt.open("x", encoding="utf8") as stream:
            json.dump(dict(evidence=evidence, pid=child.pid), stream, indent=2)
        return True
    except FAILURES:
        return False


def retriable(run: Path, err: Path, index: int) -> bool:
    try:
        receipt = json.loads(err.with_suffix(".hung.json").read_bytes())
        return bool(receipt["evidence"] and receipt["evidence"] == _evidence(run, err, index, live=False))
    except FAILURES:
        return False
