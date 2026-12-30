"""Read-only trip and pickup comparisons from verified three-robot supervisor indexes."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
import sys

import numpy as np

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]

from frc_rebuilt.rl.shift_timing import CHANNELS
from frc_rebuilt.rl.team_timing import AUTO_TICKS, HZ, MATCH_FRAMES
from scripts.rl.team_highlights import load, write_text
from scripts.rl.team_morning_report import measure


@dataclass
class Visit:
    kind: str
    start: int
    ticks: int
    pickup: int
    mass: float | None
    returning: int | None
    first_shot: int | None
    shots: int
    crossed: bool
    goals: int = 0
    first_goal: int | None = None


def _patches(events):
    # The first accepted target starts a visit. Chained sweeps stay in that visit.
    return {
        event["t"]: 12 * event["timing"][CHANNELS.index("patch")]
        for event in events
        if event.get("kind") in ("home", "seek") and event.get("action")
        and event.get("timing") and not event.get("closed_topup")
    }


def visits(robot, events, expected):
    """Partition one active-clock robot trace and reconcile its TELEOP goals."""
    phase = robot["phase"]
    load_delta = np.diff(robot["load"].astype(int))
    released = np.diff(robot["shots"].astype(int))
    goals = robot["goals"].astype(int)
    if np.any(released < 0) or np.any(np.diff(goals) < 0):
        raise ValueError("Decreasing shot or goal count")
    changes = (phase[1:] != phase[:-1]) & np.isin(phase[1:], ("exit", "home"))
    starts = np.flatnonzero(changes) + 1
    edges = np.r_[AUTO_TICKS, starts[starts > AUTO_TICKS], MATCH_FRAMES]
    targets = _patches(events)
    result = []
    for a, end in zip(edges, edges[1:]):
        # Counters in frame t+1 measure the effect of the command in frame t.
        active = slice(a, min(end, MATCH_FRAMES - 1))
        p = phase[active]
        home = phase[a] == "home"
        kind = "handoff" if a == AUTO_TICKS else "exit"
        if home:
            kind = "home"
        gain = load_delta[active][p == ("home" if home else "collect")].sum()
        returns = np.flatnonzero(p == "return")
        firing = (p == "shoot") & (released[active] > 0)
        shots = np.flatnonzero(firing)
        result.append(Visit(
            kind, int(a), int(end - a), int(gain), targets.get(a) if home else None,
            int(a + returns[0]) if returns.size else None,
            int(a + shots[0] + 1) if shots.size else None,
            int(released[active][firing].sum()), bool(np.any(p == "collect")),
        ))

    # A robot may depart while its shots are airborne. Never credit them to
    # the new exit or pickup. Ferry launches do not begin a scoring volley.
    volleys = [v for v in result if v.first_shot is not None]
    boundaries = [v.first_shot for v in volleys] + [MATCH_FRAMES]
    for visit, stop in zip(volleys, boundaries[1:], strict=True):
        start = visit.first_shot
        visit.goals = int(goals[stop - 1] - goals[start - 1])
        if visit.goals > visit.shots:
            raise ValueError("Ambiguous overlap between volleys")
        if visit.goals:
            visit.first_goal = start + int(np.argmax(goals[start:stop] > goals[start - 1]))
    if sum(v.goals for v in result) != expected:
        raise ValueError("Attributed goals do not match this robot’s TELEOP count")
    return result


def _pickup(frames, start, stop):
    part = frames[start * HZ:stop * HZ + 1]
    collecting = part["phase"][:-1] == "collect"
    return int(np.diff(part["load"].astype(int), axis=0)[collecting].sum()), int(collecting.sum())


def analyze(row):
    # Reuse the supervisor's file stamps, counters, pause and frame checks.
    match = measure(row)
    frames = np.load(row["archive"], mmap_mode="r", allow_pickle=False)[row.get("pause_ticks", 0):]
    paths = Path(row["run"]) / f"{row['index']:04}_paths.json"
    logs = load(paths) if paths.is_file() else [{"events": []} for _ in range(3)]
    counts = np.asarray(row["verified"]) - frames["goals"][AUTO_TICKS]
    if len(logs) != 3 or sum(counts) != match.teleop:
        raise ValueError("Inconsistent robot counts")
    trips = []
    for i in range(3):
        trips.extend(visits(frames[:, i], logs[i]["events"], int(counts[i])))
    return trips, counts, _pickup(frames, 60, 105), _pickup(frames, 105, 160)


def _rate(gain, ticks):
    return f"{HZ * gain / ticks:.2f}" if ticks else "–"


def _visit_row(label, items, home):
    ticks = sum(v.ticks for v in items)
    gain = sum(v.pickup for v in items)
    goals = sum(v.goals for v in items)
    count = str(len(items)) if home else f"{sum(v.crossed for v in items)} / {len(items)}"
    return (f"| {label} | {count} | {sum(v.shots > 0 for v in items)} | "
            f"{sum(v.goals > 0 for v in items)} | {ticks / HZ:.1f} | {gain} | "
            f"{_rate(gain, ticks)} | {goals} | {_rate(goals, ticks)} |")


def _tables(groups):
    if not groups:
        return ["No matching verified recordings.", ""]
    lines = ["| Field and mode | Matches | Mean TELEOP | Goals by robot | 60–105 s | 105–160 s | Return to first goal (s) |",
             "|---|---:|---:|---|---:|---:|---:|"]
    trips = {}
    for label, matches in sorted(groups.items()):
        trips[label] = [v for row in matches for v in row[0]]
        checks = np.sum([row[1] for row in matches], axis=0)
        rates = [_rate(*np.sum([row[j] for row in matches], axis=0)) for j in (2, 3)]
        delays = [(v.first_goal - v.returning) / HZ for v in trips[label]
                  if v.returning is not None and v.returning >= 105 * HZ and v.goals]
        lag = f"{median(delays):.2f}" if delays else "–"
        lines.append(f"| {label} | {len(matches)} | {checks.sum()/len(matches):.1f} | "
                     f"{' / '.join(map(str, checks))} | {rates[0]} | {rates[1]} | {lag} |")
    for home in (False, True):
        title = "Home visits by initial camera mass" if home else "Neutral trips by departure time"
        count = "Visits" if home else "Reached collection / trips"
        lines.extend(["", f"### {title}", "",
                      f"| Field and mode | Group | {count} | Fired | Scored | Robot-s | Net FUEL | FUEL/s | Goals | Goals/s |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, items in trips.items():
            labels = (("Under 2.5", "2.5 to <7", "7+", "Unknown", "140 s onward") if home
                      else ("Handoff", "Before 105 s", "105–120 s", "120–140 s", "140 s onward"))
            buckets = {key: [] for key in labels}
            for v in items:
                if (v.kind == "home") != home:
                    continue
                if v.start >= 140 * HZ:
                    key = labels[-1]
                elif home:
                    key = "Unknown" if v.mass is None else labels[bisect_right((2.5, 7), v.mass)]
                elif v.kind == "handoff":
                    key = labels[0]
                else:
                    key = labels[1 + bisect_right((105, 120), v.start / HZ)]
                buckets[key].append(v)
            for key, bucket in buckets.items():
                if bucket:
                    lines.append(_visit_row(f"{label} | {key}", bucket, home))
    return lines + [""]


def report(*directories, first=59, branch="main"):
    lines = ["# TELEOP cycles", "",
             f"Verified {branch} matches from {first}. Each robot’s credited goals reconcile "
             "with its terminal count minus AUTO. Totals are ordered right, left, hub. "
             "The two time columns pool net FUEL per second in neutral collection. "
             "Return time is the median for successful returns begun from 105 s onward.", "",
             "A visit starts at handoff or on entering exit or home pickup. It includes the "
             "following shooting and waiting time until the next visit or buzzer. "
             "Late departures count even if they never cross. Rates below use the whole visit. "
             "Net FUEL counts hopper changes during pickup. Goals follow the most recent "
             "shooting volley, including arrivals after departure. Fired and Scored count visits.", "",
             "Home groups use the first accepted patch estimate, including any chained sweeps. "
             "All home visits starting in the last 20 s are grouped together. These comparisons "
             "are descriptive and depend on available FUEL and time.", ""]
    for directory in dict.fromkeys(Path(d).resolve() for d in directories):
        index = load(directory / "highlights" / "recordings.json")
        groups = defaultdict(list)
        lines.extend([f"## {directory.name}", ""])
        for row in sorted(index["records"], key=lambda r: r["index"]):
            if row["branch"] != branch or row["index"] < first:
                continue
            name = f"{branch}-{row['index']}"
            if name in index.get("errors", {}):
                continue
            layout = {"official": "Default", "random": "Random"}[row["layout"]]
            try:
                result = analyze(row)
            except (ValueError, KeyError, IndexError, OSError, TypeError, EOFError) as exc:
                raise ValueError(f"{directory.name} {name}: {exc}") from exc
            groups[f"{layout} {row['mode']}"].append(result)
        lines.extend(_tables(groups))
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--first", type=int, default=59)
    parser.add_argument("--branch", default="main")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    body = report(*args.directories, first=args.first, branch=args.branch)
    if args.out:
        write_text(args.out, body)
    else:
        print(body, end="")
