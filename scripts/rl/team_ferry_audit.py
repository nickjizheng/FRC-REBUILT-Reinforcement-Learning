"""Read-only report of physical blue ferry launches, pickups and scores.

Example from the project root (add --json for all per-game window counts)

    python -B scripts/rl/team_ferry_audit.py --run PATH/main 123 138 --run PATH/credit 123 141

Each launch starts a new observation, including recycled IDs. The next
verified goal or re-pass ends it. A later goal by that ID does not prove an
unbroken assist. Captures have no per-ID magazine log, so pickup estimates
use the first occupied hopper/tunnel sample at 10 Hz after a home landing.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from frc_rebuilt.competition_robot import (
    CAD_HORIZONTAL_RETRACT_M, MUZZLE, STORAGE_EXTENDED_TOP_M, STORAGE_LOWERED_TOP_M,
)
from frc_rebuilt.rl.team_timing import HZ, frame_count
from frc_rebuilt.rules import (
    SCORING_ASSESSMENT_GRACE_S, SHIFT_DURATION_S, hub_deactivation_times,
)


@dataclass
class Pass:
    ball: int
    sender: int
    launch: int
    end: int
    opening: int
    deadline: int
    recycled: bool
    landing: int | None = None
    scorer: int | None = None
    receiver: int | None = None
    pickup_tick: int | None = None
    landing_y: float | None = None
    after_two_y: float | None = None
    opening_y: float | None = None
    nearest_m: float | None = None


def track(events, parity, pause, frames):
    """Pair physical events once per release, using frame indices throughout."""
    if parity not in ("red", "blue"):
        raise ValueError("Unknown first inactive alliance")
    closes = hub_deactivation_times("blue", parity)
    windows = [(round((c + SHIFT_DURATION_S) * HZ) + pause,
                min(frames - 1, round((d + SCORING_ASSESSMENT_GRACE_S) * HZ) + pause))
               for c, d in zip(closes, closes[1:])]
    active = {}
    scored = set()
    passes = []
    for event in sorted(events, key=lambda e: e["tick"]):
        t, robot = event["tick"], event["robot"]
        for ball in event["goal"]:
            scored.add(ball)
            item = active.pop(ball, None)
            if item is not None:
                item.end, item.scorer = t, robot
        for ball in event["launch"]:
            if ball in active:
                active[ball].end = t
            # Include physical follow-through just after the HUB reopens.
            opening, deadline = windows[int(t >= round(closes[1] * HZ) + pause)]
            item = Pass(ball, robot, t, frames, opening, deadline, ball in scored)
            active[ball] = item
            passes.append(item)
        for ball in event["home"]:
            item = active.get(ball)
            if item is None or item.sender != robot or item.landing is not None:
                raise ValueError(f"Unpaired landing for FUEL {ball} at frame {t}")
            item.landing = t
    return passes, [(opening - pause) / HZ for opening, _ in windows]


def first_pickup(rows, ball):
    """Approximate sync_magazine from sampled joints and inverse chassis poses.

    Actual servo travel can lag the commanded extension. Muzzle history and
    sub-frame pickups are unavailable. Require a positive recorded load and
    a unique robot at the first geometric hit.
    """
    delta = rows["fuel"][:, 0, ball, None, :] - rows["chassis_xyz"]
    q = rows["chassis_wxyz"]
    v = q[..., 1:]
    cross = 2 * np.cross(v, delta)
    local = delta - q[..., :1] * cross + np.cross(v, cross)
    x, y, z = np.moveaxis(local, -1, 0)
    slide = rows["horizontal_retract"]
    ext = np.clip(1 + slide / CAD_HORIZONTAL_RETRACT_M, 0, 1)
    roof = STORAGE_LOWERED_TOP_M + (STORAGE_EXTENDED_TOP_M - STORAGE_LOWERED_TOP_M) * (
        ext * ext * (3 - 2 * ext))
    hopper = (x >= -.155) & (x <= .46 + slide) & (z < roof - .035) & ((x < .32) | (z > .305))
    tunnel = (x >= -.39) & (x < -.155) & (z <= MUZZLE[2] + .055)
    inside = ((rows["load"] > 0) & (np.abs(y) <= .315) & (z >= .175) & (hopper | tunnel))
    hits = np.flatnonzero(inside.any(axis=1))
    if hits.size:
        owners = np.flatnonzero(inside[hits[0]])
        if owners.size == 1:
            return int(hits[0]), int(owners[0])
    return None


def measure(item, data):
    if item.landing is None:
        return
    xyz = data["fuel"][:, 0, item.ball]
    item.landing_y = float(xyz[item.landing, 1])
    if item.landing + 2 * HZ < item.end:
        item.after_two_y = float(xyz[item.landing + 2 * HZ, 1])
    if item.landing <= item.opening < item.end:
        pos = xyz[item.opening, :2]
        item.opening_y = float(pos[1])
        item.nearest_m = float(np.linalg.norm(
            data["chassis_xyz"][item.opening, :, :2] - pos, axis=-1).min())
    pickup = first_pickup(data[item.landing:item.end], item.ball)
    if pickup is not None:
        offset, item.receiver = pickup
        item.pickup_tick = item.landing + offset


def summarize(passes):
    home = [p for p in passes if p.landing is not None]
    goals = [p for p in home if p.scorer is not None]
    upcoming = [p for p in goals if p.opening <= p.end <= p.deadline]
    picked = [p for p in home if p.receiver is not None]
    opened = [p for p in home if p.opening_y is not None]
    after = [p.after_two_y for p in home if p.after_two_y is not None]

    def mid(values):
        values = [value for value in values if value is not None]
        return round(median(values), 3) if values else None

    return dict(
        launches=len(passes), previously_scored=sum(p.recycled for p in passes),
        landings=len(home), estimated_pickups=len(picked),
        estimated_self=sum(p.receiver == p.sender for p in picked),
        estimated_cross=sum(p.receiver != p.sender for p in picked),
        estimated_picked_by_open=sum(p.pickup_tick <= p.opening for p in picked),
        estimated_picked_by_close=sum(p.pickup_tick <= p.deadline for p in picked),
        estimated_median_pickup_delay_s=mid([(p.pickup_tick - p.landing) / HZ for p in picked]),
        goals=len(goals), self_goals=sum(p.scorer == p.sender for p in goals),
        cross_goals=sum(p.scorer != p.sender for p in goals),
        next_goals=len(upcoming), next_self=sum(p.scorer == p.sender for p in upcoming),
        next_cross=sum(p.scorer != p.sender for p in upcoming),
        goals_without_home=sum(p.landing is None and p.scorer is not None for p in passes),
        median_goal_delay_s=mid([(p.end - p.launch) / HZ for p in goals]),
        median_landing_y=mid([p.landing_y for p in home]), median_two_s_y=mid(after),
        two_s_observed=len(after), two_s_beyond_7m=sum(y < -7 for y in after),
        opening_observed=len(opened), opening_beyond_7m=sum(p.opening_y < -7 for p in opened),
        opening_beyond_7_7m=sum(p.opening_y < -7.7 for p in opened),
        opening_within_1m=sum(p.nearest_m < 1 for p in opened),
    )


def analyze(run, index, result):
    capture = json.loads((run / f"{index:04}_capture.json").read_bytes())
    pause = capture.get("pause_ticks", 0)
    if pause != result.get("pause_ticks", 0) or capture["frames"] != frame_count(pause):
        raise ValueError("Mismatch in clock or length")
    events = capture["events"]
    goals = Counter((e["tick"], ball) for e in events for ball in e["goal"])
    if (sum(goals.values()) != result["team_score"] or capture["sensor"] != result["team_score"]
            or ("sensor_events" in capture and Counter(map(tuple, capture["sensor_events"])) != goals)):
        raise ValueError("Goal events disagree with sensor or result")
    passes, openings = track(events, result["parity"], pause, capture["frames"])
    senders = Counter(p.sender for p in passes)
    if [senders[i] for i in range(len(result["raw_passes"]))] != result["raw_passes"]:
        raise ValueError("Launch events disagree with result")
    if passes:
        path = Path(capture["archive"])
        if not path.exists():
            path = run.with_name(run.name + "-audit") / "full_physics" / path.name
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if (len(data) != capture["frames"] or not np.all(data["tick"] == np.arange(len(data))[:, None])
                or not np.isfinite(data["horizontal_retract"]).all()):
            raise ValueError("Incomplete trajectory data")
        for item in passes:
            measure(item, data)
    by_window = {t: [p for p in passes if p.opening == round(t * HZ) + pause] for t in openings}
    return passes, by_window


def report(runs, layout):
    games, all_passes = [], []
    windows = defaultdict(list)
    seen = set()
    for path, first, last in runs:
        run = Path(path).resolve()
        if not 0 <= int(first) <= int(last):
            raise ValueError("Expected inclusive first and last match numbers")
        for index in range(int(first), int(last) + 1):
            if (run, index) in seen:
                raise ValueError(f"Duplicate selection {run} {index}")
            seen.add((run, index))
            result = json.loads((run / f"{index:04}_result.json").read_bytes())
            if layout != "all" and result["layout"] != layout:
                continue
            try:
                passes, groups = analyze(run, index, result)
            except (ValueError, IndexError, KeyError, OSError) as exc:
                raise ValueError(f"{run} {index} {exc}") from exc
            games.append(dict(run=str(run), index=index, score=result["team_score"], layout=result["layout"],
                              totals=summarize(passes),
                              windows={t: summarize(group) for t, group in groups.items()}))
            all_passes.extend(passes)
            for t, group in groups.items():
                windows[t].extend(group)
    if not games:
        raise ValueError("No matches selected")
    return dict(matches=len(games), totals=summarize(all_passes),
                windows={t: summarize(group) for t, group in sorted(windows.items())}, games=games)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, nargs=3, metavar=("DIR", "FIRST", "LAST"))
    parser.add_argument("--layout", choices=("official", "random", "all"), default="official")
    parser.add_argument("--json", action="store_true", help="Include per-game window data and rollout distances")
    args = parser.parse_args()
    try:
        data = report(args.run, args.layout)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("Pickup estimates and goal pairs are self/cross, after home landings.")
    print("Next counts goals in the next opening, including assessment grace.")
    print(f"{'Game or opening':<24} Score  Sends  Home  Est.pick  Goals    Next   No-home goals")

    def row(name, r, score="-"):
        print(f"{name:<24} {score:>5} {r['launches']:6} {r['landings']:5}"
              f" {r['estimated_self']:4}/{r['estimated_cross']:<4} {r['self_goals']:3}/{r['cross_goals']:<3}"
              f" {r['next_self']:3}/{r['next_cross']:<3} {r['goals_without_home']:6}")

    for game in data["games"]:
        row(f"{Path(game['run']).name} {game['index']}", game["totals"], game["score"])
    for t, metrics in data["windows"].items():
        row(f"Opens at {t:g} s", metrics)
    row(f"All {data['matches']} games", data["totals"])


if __name__ == "__main__":
    main()
