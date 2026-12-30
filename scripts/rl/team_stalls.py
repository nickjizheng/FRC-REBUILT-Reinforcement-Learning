"""Read completed physical team traces without Isaac, a trainer or any writes.

Bounds use [start, end) in simulated seconds. An exit interval covers the
recorded commands of a repeat attempt, even if still in progress at the horn.
A loaded shooting hold counts only feed-open command intervals verified by an
unchanged score-shot counter at the NEXT sample. The last unobserved interval
is excluded. A blackout pauses this clock. Neither HUB goals nor requests
are physical releases. Holds flag symptoms, including possible policy waits,
without assigning a mechanical cause.
"""
from __future__ import annotations

import argparse
from itertools import groupby
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))

from frc_rebuilt.rl.stage_d import blue_score_window_open

ROLES = ("right", "left", "hub")
HZ = 10
LIMIT = 10 * HZ
MATCH_TICKS = 1599


def scan(rows, parity):
    """Return repeat exits and loaded holds, using the 10 Hz pre-action rows."""
    for t, row in enumerate(rows):
        if (len(row) < 14 or row[0] != t or row[4] < 0 or row[5] < 0
                or (t and row[5] < rows[t-1][5])):
            raise ValueError(f"Broken path at tick {t}")
    exits, holds = [], []
    shoot_phases = stalled_phases = feed_ticks = 0
    for phase, group in groupby(rows, key=lambda r: r[1]):
        segment = list(group)
        start = segment[0][0]
        if phase == "exit" and start > 0:
            exits.append(dict(start=start, ticks=len(segment), long=len(segment) > LIMIT,
                              horizon=start+len(segment) == len(rows)))
        if phase != "shoot":
            continue
        before, previous = feed_ticks, len(holds)
        for (loaded, shots), interval in groupby(segment, key=lambda r: (r[4] > 0, r[5])):
            if not loaded:
                continue
            verified = []
            for row in interval:
                t = row[0]
                if t+1 >= len(rows) or not blue_score_window_open(t/HZ, parity):
                    continue
                feed_ticks += 1
                if rows[t+1][5] == shots:
                    verified.append(row)
            if len(verified) >= LIMIT:
                holds.append(dict(start=verified[0][0], end=verified[-1][0]+1,
                                  ticks=len(verified), requests=sum(r[12] > 0 for r in verified),
                                  initial_load=verified[0][4]))
        shoot_phases += feed_ticks > before
        stalled_phases += len(holds) > previous
    return dict(exits=exits, holds=holds, feed_ticks=feed_ticks,
                shoot_phases=shoot_phases, stalled_phases=stalled_phases)


def aggregate(scans):
    """Time totals cover the entire qualifying intervals, not just excess time."""
    exits = [e for item in scans for e in item["exits"]]
    long = [e for e in exits if e["long"]]
    holds = [h for item in scans for h in item["holds"]]
    return dict(robot_matches=len(scans), repeat_exits=len(exits), long_exits=len(long),
                long_exit_s=sum(e["ticks"] for e in long)/HZ,
                horizon_long_exits=sum(e["horizon"] for e in long),
                loaded_shoot_phases=sum(s["shoot_phases"] for s in scans),
                stalled_phases=sum(s["stalled_phases"] for s in scans),
                holds=len(holds), holds_with_requests=sum(h["requests"] > 0 for h in holds),
                hold_s=sum(h["ticks"] for h in holds)/HZ,
                feed_open_s=sum(s["feed_ticks"] for s in scans)/HZ)


def matches(folder, first=0, last=None):
    """Select only published full matches. Ignore orphan paths and drills."""
    for file in sorted(folder.glob("[0-9][0-9][0-9][0-9]_result.json")):
        index = int(file.name[:4])
        if index < first or (last is not None and index > last):
            continue
        info = json.loads(file.read_text(encoding="utf8"))
        if info["stage"] != "match":
            continue
        if (info["index"] != index or info["robots"] not in (2, 3)
                or info["parity"] not in ("red", "blue") or info["start_s"] != 0
                or info["elapsed_s"] != MATCH_TICKS/HZ or type(info["explore"]) is not bool):
            raise ValueError(f"Unexpected full-match contract in {file}")
        records = json.loads((folder/f"{index:04d}_paths.json").read_text(encoding="utf8"))
        if len(records) != info["robots"] or any(len(r["path"]) != MATCH_TICKS for r in records):
            raise ValueError(f"Incomplete robot paths for {file}")
        mode = "training" if info["explore"] else "evaluation"
        version = info.get("recovery", "original")
        ticks = info.get("recovery_ticks")
        if version != "original" and (
                not isinstance(ticks, list) or len(ticks) != len(records)
                or any(type(v) is not int or not 0 <= v <= MATCH_TICKS for v in ticks)):
            raise ValueError(f"Invalid recovery duration in {file}")
        for i, (role, robot) in enumerate(zip(ROLES, records)):
            item = scan(robot["path"], info["parity"])
            item["version"] = version
            if version != "original":
                item["recovery_ticks"] = ticks[i]
            yield mode, index, role, item


def report(rows):
    # No mixing pre-fix matches, revised controllers, and held-out games.
    groups = {}
    for mode, index, role, item in rows:
        groups.setdefault((mode, item.get("version", "original")), []).append((index, role, item))
    for (mode, version), selected in groups.items():
        print(mode, "runs", sorted({index for index, _, _ in selected}), " " + version)
        for label in (*ROLES, "all"):
            scans = [s for _, role, s in selected if role == label or label == "all"]
            if not scans:
                continue
            a = aggregate(scans)
            control = ""
            if version != "original":
                seconds = sum(s["recovery_ticks"] for s in scans)/HZ
                total = len(scans)*MATCH_TICKS/HZ
                control = f"  recovery drive {seconds:.1f}/{total:.1f}s ({seconds/total:.1%})"
            print(f"  {label:5}  exits >10s {a['long_exits']}/{a['repeat_exits']} "
                  f"({a['long_exit_s']:.1f}s, {a['horizon_long_exits']} to horn)  "
                  f"shoot phases with holds {a['stalled_phases']}/{a['loaded_shoot_phases']}  "
                  f"no launch >=10s {a['hold_s']:.1f}/{a['feed_open_s']:.1f}s feed-open "
                  f"({a['holds_with_requests']}/{a['holds']} holds with fire requests){control}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first", type=int, default=0, help="First included run index")
    parser.add_argument("--last", type=int, help="Last included run index")
    parser.add_argument("--details", action="store_true", help="Print qualifying intervals")
    args = parser.parse_args()
    rows = list(matches(args.folder, args.first, args.last))
    if not rows:
        parser.error("No completed full matches in range")
    report(rows)
    if args.details:
        for mode, index, role, item in rows:
            for e in item["exits"]:
                if e["long"]:
                    print(f"{mode} {index:04} {role} exit [{e['start']/HZ:.1f}, "
                          f"{(e['start']+e['ticks'])/HZ:.1f})s", "to horn" if e["horizon"] else "")
            for h in item["holds"]:
                print(f"{mode} {index:04} {role} hold [{h['start']/HZ:.1f}, {h['end']/HZ:.1f})s "
                      f"{h['ticks']/HZ:.1f}s open, {h['initial_load']} aboard, {h['requests']} requests")


if __name__ == "__main__":
    main()
