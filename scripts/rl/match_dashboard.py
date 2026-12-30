"""Read-only local match monitor. Run with --out pointing at the overnight job."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from urllib.parse import urlsplit

if __name__ == "__main__":
    # The monitor reads small vectors. Avoid a large BLAS pool per HTTP server.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.rl.match_dashboard_history import history
from scripts.rl.match_pace import PHASES

# Only a batch marker from the current supervisor's worker can select a trace.
_START = re.compile(r"BATCH_START ([0-9]{4})_(train|control|candidate) match ([0-9]+) 2")
_TICK = re.compile(r"OVERNIGHT_TICK ([0-9]+) \[(.+)] ([0-9.]+)")
_FIELD = re.compile(r"\('(" + "|".join(PHASES) + r")', (\d+), (\d+)\)")
_ASSETS = {
    "/": ("match_dashboard.html", "text/html"),
    "/dashboard.css": ("match_dashboard.css", "text/css"),
    "/dashboard.js": ("match_dashboard.js", "text/javascript"),
}
_TEAM_ASSETS = {
    "/team": ("team_dashboard.html", "text/html"),
    "/team.js": ("team_dashboard.js", "text/javascript"),
    "/team.css": ("team_dashboard.css", "text/css"),
}


def _json(file):
    try:
        obj = json.loads(file.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _ring(run, name, seed, tick):
    """Copy the worker's bounded pre-step ring. Reject rows written during the read."""
    folder = run.with_name(run.name+"-audit") / "step_traces"
    path = Path(name)
    if (not re.fullmatch(rf"seed_{seed}_[A-Za-z0-9_-]+\.npy", path.name)
            or path.resolve().parent != folder.resolve()):
        return None
    if path.stat().st_size > 4_000_000:
        return None
    ring = np.load(path, mmap_mode="r", allow_pickle=False)
    if ring.ndim != 2 or ring.shape[1] != 2:
        return None
    before = ring["tick"].copy()
    rows = ring.copy()
    after = ring["tick"].copy()
    t = rows["tick"]
    valid = ((before == t) & (after == t) & (t >= 0) & (t == t[:, :1])).all(axis=1)
    valid &= np.isfinite(rows["state"]).all(axis=(1, 2))
    if not valid.any():
        return None
    rows = rows[valid]
    rows = rows[np.argsort(rows["tick"][:, 0])]
    if rows[-1, 0]["tick"] < tick:
        return None
    return rows


def _field(trace):
    row = trace[-1]
    xyz = row["fuel"]
    keep = (np.isfinite(xyz).all(axis=1) & (np.abs(xyz[:, 0]) <= 4.035)
            & (np.abs(xyz[:, 1]) <= 8.271) & (xyz[:, 2] >= 0))
    x, y, sine, cosine = row["state"][:4]
    return dict(pose=[round(float(x)*8, 3), round(float(y)*8, 3), round(math.atan2(sine, cosine), 3)],
                trail=(trace["state"][:, :2].astype(float)*8).round(3).tolist(),
                fuel=xyz[keep, :2].astype(float).round(3).tolist(),
                phase=str(row["phase"]), shots=int(row["shots"]), load=int(row["load"]))


@lru_cache(maxsize=32)
def _retries(run, label, kind, attempt):
    # A failed camera check exits before the watchdog can write a stall marker.
    tag = f"{label}_{kind}"
    failures = {int(p.stem.split("_")[-1]) for p in run.glob(f"stalled_{tag}_*.json")
                if p.stem.split("_")[-1].isdigit()}
    for n in range(attempt-1, 0, -1):
        try:
            with (run/f"worker_{n:03d}.log").open("rb") as f:
                f.seek(max(0, f.seek(0, 2) - 131072))
                markers = re.findall(rb"(?m)^BATCH_START (\w+) ", f.read())
        except OSError:
            break
        if markers and markers[-1] != tag.encode():
            break
        if markers:
            failures.add(n)
    return len(failures)


def live(run: Path, now: float):
    watch = _json(run/"watch.json")
    status = watch.get("status", "waiting")
    idle = max(0, int(now-watch.get("timestamp", now)))
    if (run/"STOP").exists() or watch.get("stop_requested"):
        status = "stopped"
    elif (run/"DAY_COMPLETE").exists() or (run/"COMPLETE").exists():
        status = "complete"
    elif status in ("running", "started", "recovering", "retry") and idle > 30:
        status = "stale"
    elif status == "running" and watch.get("idle_s", 0) >= 45:
        status = "stalled"
    data = dict(status=status, attempt=watch.get("attempt"), idle=idle+watch.get("idle_s", 0),
                commit=watch.get("commit_free_mib"), cameras=False, retries=0,
                id=None, seed=None, kind=None, pace=None, fields=[], tick=None,
                scoreTick=None, rate=None)
    attempt = watch.get("attempt")
    if not isinstance(attempt, int) or watch.get("log") != f"worker_{attempt:03d}.log":
        return data
    try:
        with (run/watch["log"]).open("rb") as f:
            head = f.read(131072)
            f.seek(max(0, f.seek(0, 2) - 131072))
            tail = f.read().rpartition(b"\n")[0]
    except OSError:
        data["status"] = "waiting" if status == "running" else status
        return data
    data["cameras"] = b"VECENV_CAMERAS_READY True" in head
    lines = tail.decode("utf8", errors="replace").splitlines()
    # BATCH_DONE and new worker startup must clear the prior match immediately.
    start = next((i for i in range(len(lines)-1, -1, -1)
                  if lines[i].startswith(("BATCH_START ", "BATCH_DONE ", "OVERNIGHT_COMPLETE"))), None)
    match = _START.fullmatch(lines[start]) if start is not None else None
    if not match:
        if status == "running":
            data["status"] = "starting"
        return data
    label, kind, seed = match.groups()
    data.update(id=label, kind=kind, seed=int(seed), retries=_retries(run, label, kind, attempt))
    trace = None
    for line in lines[start+1:]:
        if line.startswith("STEP_TRACE "):
            trace = line.removeprefix("STEP_TRACE ")
        elif line == f"SHIFT_STRATEGY {label}_{kind} {kind}":
            data["strategy"] = True
        elif line.startswith("CYCLE_PACE ") and len(line.split()) >= 3:
            data["pace"] = line.split()[2]
        elif m := _TICK.fullmatch(line):
            fields = _FIELD.findall(m[2])
            if len(fields) == 2:
                # Only the driver reports credited FUEL. The ring's chute
                # release counter can include ineligible balls.
                data.update(tick=int(m[1]), scoreTick=int(m[1]), rate=float(m[3]),
                            fields=[dict(phase=p, load=int(n), score=int(g), shots=None)
                                    for p,n,g in fields])
    if trace and data["fields"]:
        try:
            rows = _ring(run, trace, seed, data["tick"])
            if rows is not None:
                maps = [_field(rows[:, i]) for i in range(2)]
                data["tick"] = int(rows[-1,0]["tick"])
                for field, extra in zip(data["fields"], maps):
                    field.update(extra)
        except (OSError, ValueError, EOFError, IndexError, TypeError, KeyError):
            pass  # The writer might still be initializing the optional trace.
    return data


class RunView:
    """Serve all tabs from the same short-lived snapshot, with no background polling."""
    def __init__(self, run):
        self.run = run
        self.lock = threading.Lock()
        self.cached = None
        self.expires = 0.
        self.history = None
        self.signature = None

    def read(self):
        with self.lock:
            if self.cached and self.expires > time.monotonic():
                return self.cached
            try:
                stat = (self.run/"metrics.jsonl").stat()
                stamp = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                stamp = None
            if self.history is None or stamp != self.signature:
                self.history = history(self.run)
                self.signature = stamp
            now = time.time()
            self.cached = dict(live=live(self.run, now), history=self.history, time=now,
                               batches=_json(self.run/"config.json").get("train_batches", 8),
                               end=_json(self.run/"cycle_plan.json").get("end_epoch"))
            self.expires = time.monotonic()+.45
            return self.cached


def serve(run, port, team=None):
    view = RunView(run.resolve())
    alliance = None
    assets = _ASSETS.copy()
    if team is not None:
        if __name__ == "__main__":
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from scripts.rl.team_dashboard import TeamView
        alliance = TeamView(team.resolve())
        assets.update(_TEAM_ASSETS)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            host = self.headers.get("Host", "").lower()
            if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                self.send_error(403)
                return
            route = urlsplit(self.path).path
            try:
                if route in assets:
                    file, mime = assets[route]
                    content = Path(__file__).with_name(file).read_bytes()
                else:
                    mime = "application/json"
                    if route == "/api/state":
                        value = dict(view.read(), team=alliance is not None)
                    elif alliance and route == "/api/team":
                        value = alliance.read()
                    elif alliance and (team_match := re.fullmatch(r"/api/team/([0-9]{4})", route)):
                        value = alliance.replay(int(team_match[1]))
                    elif found := re.fullmatch(r"/api/match/([0-9]{4})", route):
                        from scripts.rl.match_dashboard_detail import detail
                        value = detail(view.run, found[1])
                    else:
                        value = None
                    if value is None:
                        self.send_error(404)
                        return
                    content = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime+"; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                             "frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--team", type=Path, help="Optional shared-field training directory")
    args = parser.parse_args()
    if not args.out.is_dir():
        parser.error("Expected an existing training folder.")
    if args.team and not (args.team/"team_config.json").is_file():
        parser.error("Expected a team run with team_config.json")
    with serve(args.out, args.port, args.team) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
