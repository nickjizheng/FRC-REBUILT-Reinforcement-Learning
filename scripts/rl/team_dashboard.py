"""Read-only team monitor. The live feed and saved pre-action paths differ."""
from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import time

from frc_rebuilt.rl.stage_d import blue_score_window_open

_PHASES = {"exit", "collect", "return", "shoot", "ferry", "home", "disabled"}


def _result(path):
    data = json.loads(path.read_text(encoding="utf8"))
    n = data["robots"]
    if n not in (2, 3) or data["layout"] not in ("official", "random"):
        raise ValueError("Invalid alliance")
    if any(len(data[k]) != n for k in ("xy", "phases", "first_exit_s", "load", "verified", "raw_passes")):
        raise ValueError("Inconsistent team rows")
    if (not set(data["phases"]) <= _PHASES or sum(data["verified"]) != data["team_score"]
            or data["team_score"] > data["sensor"]):
        raise ValueError("Inconsistent score or phase")
    return data


def _paths(directory, result):
    """Identify long loaded shoot phases with repeated requests but no release.

    Only active fire requests count. An idle blackout alone is never evidence
    of a stuck shooter. Scores may arrive after the last release.
    """
    path = directory / f"{result['index']:04d}_paths.json"
    if path.stat().st_size > 4_000_000:
        raise ValueError("Unexpected trace size")
    records = json.loads(path.read_text(encoding="utf8"))
    if len(records) != result["robots"]:
        raise ValueError("Incomplete team replay")
    paths, holds = [], []
    for robot, record in enumerate(records):
        rows = record["path"]
        if len(rows) != round(result["elapsed_s"]*10):
            raise ValueError("Incomplete physical episode")
        track, start, requests, last_shots, flagged, active_ticks = [], None, 0, -1, False, 0
        for t, row in enumerate(rows):
            tick, phase, x, y, load, shots, goals = row[:7]
            if (tick != t or phase not in _PHASES or not math.isfinite(x+y)
                    or shots < last_shots or goals > result["verified"][robot]):
                raise ValueError("Inconsistent path")
            track.append([x, y, load, goals, phase])
            shooting = phase == "shoot" and load > 0
            if not shooting or shots != last_shots:
                start, requests, flagged, active_ticks = None, 0, False, 0
            if shooting and blue_score_window_open(t/10, result["parity"]):
                if row[12] > 0:
                    if start is None:
                        start = t
                    requests += 1
                if start is not None:
                    active_ticks += 1
            if not flagged and requests >= 3 and active_ticks >= 150:
                # A single flag per continuous episode. The offset points
                # to the first physical demand so it can be replayed.
                holds.append(dict(robot=robot, tick=start))
                flagged = True
            last_shots = shots
        # The final saved action precedes the last sensor tick.
        track.append([*result["xy"][robot], result["load"][robot],
                      result["verified"][robot], result["phases"][robot]])
        paths.append(track)
    return paths, holds


class TeamView:
    def __init__(self, run: Path):
        self.run = run
        # An isolated continuation needs the parent's result for restart
        # validation. That match was driven in a different experiment.
        plan = run/"team_continuation.json"
        self.first = json.loads(plan.read_bytes())["first_index"] if plan.is_file() else 0
        self.lock = threading.Lock()
        self.results = {}
        self.last = None
        self.trail = []

    def _history(self, frozen=False):
        history = []
        for path in sorted(self.run.glob("[0-9][0-9][0-9][0-9]_result.json")):
            if int(path.name[:4]) < self.first:
                continue
            if frozen and not (self.run/f"{path.name[:4]}_paths.json").is_file():
                continue  # Dependency checkpoint only, not a match on this field.
            stamp = path.stat().st_mtime_ns
            if self.results.get(path, (None,))[0] != stamp:
                result = _result(path)
                if result["stage"] != "match" or result["index"] != int(path.name[:4]):
                    continue
                try:
                    _, result["holds"] = _paths(self.run, result)
                except (ValueError, KeyError, TypeError, IndexError, OSError):
                    result["holds"] = None
                self.results[path] = stamp, result
            history.append(self.results[path][1])
        return history

    def replay(self, index):
        path = self.run / f"{index:04d}_result.json"
        if index < self.first or not path.is_file():
            return None
        result = _result(path)
        if result["stage"] != "match" or result["index"] != index:
            return None
        paths, holds = _paths(self.run, result)
        return dict(result=result, paths=paths, holds=holds)

    def read(self):
        with self.lock:
            file = self.run / "progress.json"
            if not file.is_file():
                return dict(status="Waiting", live=None, history=self._history())
            stamp = file.stat().st_mtime
            live = _result(file)
            history = self._history(live.get("rollout_only",False))
            age = max(0, time.time()-stamp)
            state = "Live"
            if (self.run/"complete.json").exists() or (self.run/"rollout_done.json").exists():
                state = "Finished"
            elif (self.run/"STOP").exists():
                state = "Stop requested"
            elif age > 35:
                state = "Stale"
            key, t = (live["index"], live["seed"]), live["clock_s"]
            if self.last != key or (self.trail and not 0 <= t-self.trail[-1][0] <= 2):
                self.trail = []
            self.last = key
            if not self.trail or self.trail[-1][0] != t:
                self.trail.append((t, live["xy"]))
                self.trail = self.trail[-9:]
            live["feed_open"] = "disabled" not in live["phases"] and blue_score_window_open(t, live["parity"])
            return dict(status=state, live=live, history=history, updated=stamp,
                        trail=[xy for _, xy in self.trail])
