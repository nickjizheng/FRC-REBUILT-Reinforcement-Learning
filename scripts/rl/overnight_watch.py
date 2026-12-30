"""Run one local overnight worker, retrying only inside its output directory."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib

WORKER = ROOT / "scripts/rl/overnight.py"
POLL = 5
MAX_FAILURES = 4
PHYSICS_IDLE_S = 85
RENDER_IDLE_S = 150


# A rendered frame can block at the Kit update itself. Require the top
# frame, not just a caller further down in a camera callback or reset.
_THREAD = rb'(?m)^Thread 0x[0-9a-fA-F]+ \(most recent call first\):\r?\n'
_BATCH_FRAMES = (
    rb'  File "[^"\r\n]*simulation_context\.py", line \d+ in step\r?\n'
    rb'  File "[^"\r\n]*rollers\.py", line \d+ in step_frame\r?\n'
    rb'  File "[^"\r\n]*vec_env\.py", line \d+ in _action_frame\r?\n'
    rb'  File "[^"\r\n]*vec_env\.py", line \d+ in step\r?\n'
    rb'  File "[^"\r\n]*overnight\.py", line \d+ in batch\r?\n'
)
_PHYSICS = re.compile(_THREAD + rb'  File "[^"\r\n]*physics_context\.py", line \d+ in _step\r?\n'
                      + _BATCH_FRAMES)
_RENDER = re.compile(_THREAD + _BATCH_FRAMES)


def _repeated_wait(data, frames, count):
    snapshots = re.split(rb"(?m)^Timeout \(\d+:\d\d:\d\d\)!\r?\n", data)[1:]
    if len(snapshots) < count:
        return False
    traces = [frames.search(s) for s in snapshots[-count:]]
    return all(traces) and len({trace.group() for trace in traces}) == 1


def repeated_physics_wait(data):
    return _repeated_wait(data, _PHYSICS, 2)


def parse(argv):
    before, extra = list(argv), []
    if "--" in before:
        i = before.index("--")
        before, extra = before[:i], before[i+1:]
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--num-envs", type=int, default=6)
    args = p.parse_args(before)
    if args.num_envs < 2 or args.num_envs % 2:
        p.error("Use an even field count of at least 2")
    if any(x.split("=")[0] in {"--out", "--num-envs"} for x in extra):
        p.error("The supervisor owns --out and --num-envs")
    args.extra = extra
    args.out = args.out.resolve()
    return args


def command(out, n, extra):
    return [sys.executable, "-u", str(WORKER), "--out", str(out), "--num-envs", str(n), *extra]


@contextmanager
def exclusive(out):
    # OS byte locks are released even when the supervisor crashes.
    with (out/"watch.lock").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Supervisor already active in {out}") from error
        yield


def owns(argv, out):
    """Require the worker script itself and the exact, canonical run path."""
    try:
        start = 2 if argv[1] == "-u" else 1
        if (ROOT / argv[start]).resolve() != WORKER:
            return False
        for i in range(start+1, len(argv)):
            if argv[i] == "--out" or argv[i].startswith("--out="):
                value = argv[i+1] if argv[i] == "--out" else argv[i].split("=", 1)[1]
                return (ROOT / value).resolve() == out.resolve()
        return False
    except (IndexError, ValueError, OSError, TypeError):
        return False


def workers(out):
    return [p.pid for p in psutil.process_iter(["name", "cmdline"])
            if (p.info["name"] or "").lower().startswith("python")
            and owns(p.info["cmdline"] or [], out)]


def fit(n, available):
    # Keep the same Windows commit margin as the simulator's startup check.
    # A single official/random pair is an explicit recovery setting only.
    for count in range(n, 1 if n == 2 else 3, -2):
        if available is None or available >= 11264 + 1152*count:
            return count
    return None


def state(out, status, **details):
    payload = dict(status=status, supervisor=os.getpid(), timestamp=time.time(), **details)
    tmp = out/"watch.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf8")
    for attempt in range(5):
        try:
            tmp.replace(out/"watch.json")
            break
        except PermissionError:
            # Antivirus or a concurrent reader may briefly hold the previous JSON.
            if attempt == 4:
                raise
            time.sleep(.15)
    if status != "running":
        print(json.dumps(payload), flush=True)


def checkpoint(out):
    try:
        st = (out/"latest.pt").stat()
        return st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return None


class Heartbeat:
    """Tail only worker progress. Repeating Kit warnings never extend a deadline."""

    def __init__(self, path, now):
        self.path, self.last = path, now
        self.offset, self.partial = 0, b""
        self.complete, self.message = False, ""
        self.err = path.with_suffix(".err")
        self.err_start = None

    def saved(self, now):
        self.last = now
        self.err_start = None

    def poll(self, now):
        with self.path.open("rb") as file:
            file.seek(self.offset)
            data = self.partial + file.read()
            self.offset = file.tell()
        lines = data.split(b"\n")
        self.partial = lines.pop()[:4096]
        self.complete |= self.partial.startswith(b"OVERNIGHT_COMPLETE")
        for line in lines:
            if line.startswith((b"OVERNIGHT_TICK", b"TRIP_TICK", b"BATCH_START",
                                b"BATCH_DONE", b"OVERNIGHT_COMPLETE")):
                self.saved(now)
                self.message = line[:200].decode("utf8", errors="replace").strip()
                self.complete |= line.startswith(b"OVERNIGHT_COMPLETE")
                if line.startswith(b"OVERNIGHT_TICK "):
                    try:
                        self.err_start = self.err.stat().st_size
                    except OSError:
                        pass  # No dependable boundary for fresh stack dumps.

    def expired(self, now):
        idle = now - self.last
        if idle >= 360:
            return True
        if idle < PHYSICS_IDLE_S or self.err_start is None or self.complete:
            return False
        try:
            with self.err.open("rb") as stream:
                stream.seek(self.err_start)
                data = stream.read(256*1024+1)
        except OSError:
            return False
        if len(data) > 256*1024:
            return False
        return repeated_physics_wait(data) or (
            idle >= RENDER_IDLE_S and _repeated_wait(data, _RENDER, 3))


def stop_spawned(child, out):
    # Use the original psutil.Process identity (PID and creation time), then
    # check arguments again. A venv wrapper and the real Python both match.
    try:
        if not child.is_running():
            return
        if not owns(child.cmdline(), out):
            raise RuntimeError("Cannot identify stalled worker safely")
        matched = []
        for p in [*child.children(recursive=True), child]:
            try:
                if p.is_running() and owns(p.cmdline(), out):
                    p.terminate()
                    matched.append(p)
            except psutil.NoSuchProcess:
                continue
        _, alive = psutil.wait_procs(matched, timeout=30)
        if alive:
            raise RuntimeError("Worker did not exit after termination")
    except psutil.NoSuchProcess:
        return


def run_attempt(args, attempt, n):
    out = args.out
    stem = out/f"worker_{attempt:03d}"
    log, err = stem.with_suffix(".log"), stem.with_suffix(".err")
    with log.open("xb") as stdout, err.open("xb") as stderr:
        proc = psutil.Popen(command(out, n, args.extra), cwd=ROOT,
                            stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    now = time.monotonic()
    beat = Heartbeat(log, now)
    details = dict(attempt=attempt, fields=n, pid=proc.pid, log=log.name, err=err.name)
    state(out, "started", **details)
    stopping = None
    low = 0
    last_save = checkpoint(out)
    while True:
        now = time.monotonic()
        code = proc.poll()
        beat.poll(now)
        save = checkpoint(out)
        if save != last_save and save is not None:
            beat.saved(now)
            last_save = save
        available = available_commit_mib()
        low = low + 1 if available is not None and available < 1536 else 0
        done = beat.complete or (out/"COMPLETE").exists() or (out/"DAY_COMPLETE").exists()
        stop = (out/"STOP").exists()
        if code is not None:
            return "stopped" if stop else "complete" if done else f"exit {code} without completion"
        if stop and stopping is None:
            stopping = now
        reason = None
        if stopping is not None and now - stopping >= 120:
            reason = "stopped"
        elif low >= 3 or (available is not None and available < 768):
            reason = "low commit"
        elif beat.expired(now):
            reason = "stalled"
        if reason:
            state(out, "recovering", reason=reason, **details)
            stop_spawned(proc, out)
            return "stopped" if stop else "complete" if done else reason
        state(out, "running", last=beat.message, idle_s=round(now-beat.last),
              commit_free_mib=available, stop_requested=stop, **details)
        time.sleep(POLL)


def record_stalled_training(out, attempt):
    """Record only a watchdog timeout inside an unfinished training rollout."""
    log = out / f"worker_{attempt:03d}.log"
    if not log.is_file():
        return
    batch = None
    with log.open("r", encoding="utf8", errors="replace") as trace:
        for line in trace:
            if line.startswith("BATCH_START "):
                batch = re.fullmatch(r"BATCH_START (\d+_train) (\w+) (\d+) (\d+)", line.strip())
            elif line.startswith("BATCH_DONE "):
                batch = None
    if batch is None:
        return
    tag, stage, seed, fields = batch.groups()
    note = out / f"stalled_{tag}_{seed}_{attempt:03d}.json"
    if not note.exists():
        note.write_text(json.dumps(dict(label=tag, stage=stage, seed=int(seed),
                                        fields=int(fields), log=log.name)), encoding="utf8")


def supervise(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out):
        attempt = max((int(p.stem[7:]) for p in out.glob("worker_*.log")
                       if p.stem[7:].isdigit()), default=0)
        failures, n = 0, args.num_envs
        while True:
            if (out/"STOP").exists() or (out/"COMPLETE").exists() or (out/"DAY_COMPLETE").exists():
                state(out, "stopped" if (out/"STOP").exists() else "complete", attempt=attempt)
                return 0
            existing = workers(out)
            if existing:
                state(out, "attention", existing_workers=existing, reason="worker still running")
                return 1
            free = available_commit_mib()
            fields = fit(n, free)
            if fields is None:
                state(out, "waiting_memory", commit_free_mib=free, attempt=attempt)
                time.sleep(30)
                continue
            n = fields
            attempt += 1
            before = checkpoint(out)
            result = run_attempt(args, attempt, n)
            if result in ("complete", "stopped"):
                state(out, result, attempt=attempt, fields=n)
                return 0
            if result == "stalled":
                record_stalled_training(out, attempt)
            after = checkpoint(out)
            failures = 0 if after and after != before else failures + 1
            status = "attention" if failures >= MAX_FAILURES else "retry"
            state(out, status, attempt=attempt, fields=n, reason=result,
                  failures=failures, checkpoint=after)
            if status == "attention":
                return 1
            n = max(min(4, args.num_envs), n - 2)
            for _ in range(2 * 2**failures):
                if (out/"STOP").exists() or (out/"COMPLETE").exists():
                    break
                time.sleep(POLL)


if __name__ == "__main__":
    raise SystemExit(supervise(parse(sys.argv[1:])))
