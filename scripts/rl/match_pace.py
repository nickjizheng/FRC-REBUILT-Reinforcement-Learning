"""Read-only 10 Hz timing analysis for committed overnight match trajectories.

Row t contains the counters at t and the phase controlling [t, t+1). An
unload counts only when the driver transitions out of shooting with a score.
The final, often partial, trip contributes to match totals and is reported
separately from completed-cycle averages.

A release occupies the 0.1 s interval in which the launch count increased.
Gaps under 1 s between releases count towards the same volley. Wait includes
the lead-in to the first release, longer gaps between volleys and any loaded
tail. Empty time following the last release is settling. These are measured
intervals and do not infer whether the hub was inactive or the feeder jammed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import fmean


PHASES = ("exit", "collect", "return", "shoot", "ferry", "home")
TIMES = tuple(f"{p}_s" for p in PHASES) + ("wait_s", "release_s", "settle_s")


def shift_report(episode):
    """Read credited FUEL IDs from the episode ledger, never from phase changes."""
    counts = ("ferry_launches", "delivered_unique", "recovered_unique", "converted_unique",
              "home_scored_unique")
    seconds = ("away_open_s", "home_open_s", "closed_wait_s")
    data = episode["shifts"]
    if (not isinstance(data, dict)
            or any(type(data.get(k)) is not int for k in counts)
            or any(type(data.get(k)) not in (int, float) or not isfinite(data[k])
                   or data[k] < 0 for k in seconds)
            or sum(data[k] for k in seconds) > episode["duration"] + 1e-6
            or not (data["ferry_launches"] >= data["delivered_unique"] >= data["recovered_unique"]
                    >= data["converted_unique"] >= 0)
            or not episode["verified"] >= data["home_scored_unique"] >= data["converted_unique"]):
        raise ValueError("Invalid strategy counters or time")
    return {k: data[k] for k in (*counts, *seconds)}


def check_shift_summary(record, episodes):
    """A control can log timing too. Keep the original episode order on both sides."""
    if record.get("shift_trial") or "shifts" in record or any("shifts" in e for e in episodes):
        if ("shifts" not in record or any("shifts" not in e for e in episodes)
                or record["shifts"] != [e["shifts"] for e in episodes]):
            raise ValueError("Strategy summary disagrees with the episode order")


def _shooting(rows):
    launch = [i for i, (a, b) in enumerate(zip(rows, rows[1:])) if b[5] > a[5]]
    ticks = len(rows) - 1
    if not launch:
        return ticks, 0, 0
    release = 1 + sum(1 if gap > 10 else gap
                      for gap in (b - a for a, b in zip(launch, launch[1:])))
    settle = 0
    for row in reversed(rows[launch[-1] + 1:-1]):
        if row[4]:
            break
        settle += 1
    return ticks - release - settle, release, settle


def _trip(rows, unloaded):
    """Rows include both boundaries. Only the left endpoint drives a step."""
    a, b = rows[0], rows[-1]
    phases = Counter(row[1] for row in rows[:-1])
    shoot = next((i for i, row in enumerate(rows) if row[1] == "shoot"), None)
    handoff = next((r[4] for r in rows if r[1] == "return"), None)
    wait, release, settle = (0, 0, 0) if shoot is None else _shooting(rows[shoot:])
    # Driver snapshots the verified counter on entry to shoot. A previous
    # volley can score during a home sweep or right on the next shot gate.
    # Those credits belong in the match total but cannot complete this unload.
    complete = unloaded and shoot is not None and b[6] > rows[shoot][6]
    return dict(start_s=a[0]/10, end_s=b[0]/10, duration_s=(b[0]-a[0])/10,
                **{f"{key}_s": phases[key]/10 for key in PHASES},
                wait_s=wait/10, release_s=release/10, settle_s=settle/10,
                peak_held=max(r[4] for r in rows), handoff_held=handoff,
                shots=b[5]-a[5], verified=b[6]-a[6], complete=complete, unloaded=unloaded)


def episode_pace(episode, path):
    """Analyze one overnight episode/path pair, retaining failed attempts."""
    if not path or path[0][1] != "exit" or path[0][5:7] != [0, 0]:
        raise ValueError("Expected a match starting at exit with zero counters")
    for i, row in enumerate(path):
        if (row[0] != i or row[1] not in PHASES or not 0 <= row[6] <= row[5]
                or (i and (row[5] < path[i-1][5] or row[6] < path[i-1][6]))):
            raise ValueError(f"Invalid tick, phase or shot ledger at row {i}")
    last = path[-1]
    shots, goals = last[5:7]
    if (shots != episode["shots"] or goals != episode["verified"]
            or goals > episode.get("blue", goals) or last[0]/10 != episode["duration"]):
        raise ValueError("Trajectory disagrees with episode counters or duration")
    trips = []
    start = 0
    for i, (a, b) in enumerate(zip(path, path[1:]), 1):
        if a[1] == "shoot" and b[1] in ("exit", "home"):
            trips.append(_trip(path[start:i+1], True))
            start = i
    if start < last[0]:
        trips.append(_trip(path[start:], episode["reason"] == "unloaded"))
    completed = [t for t in trips if t["complete"]]
    if len(completed) != episode["cycles"]:
        raise ValueError("Trajectory disagrees with completed cycles")
    extra = dict(shifts=shift_report(episode)) if "shifts" in episode else {}
    return dict(slot=episode["slot"], layout=episode["layout"], duration_s=last[0]/10,
                score_20s=path[200][6] if last[0] >= 200 else None,
                cycles_20s=sum(t["end_s"] <= 20 for t in completed) if last[0] >= 200 else None,
                score_30s=path[300][6] if last[0] >= 300 else None,
                score_80s=path[800][6] if last[0]>=800 else None,
                goals_after_80s=goals-path[800][6] if last[0]>=800 else None,
                goals_after_120s=goals-path[1200][6] if last[0]>=1200 else None,
                cycles_after_80s=sum(t["end_s"]>80 for t in completed) if last[0]>=800 else None,
                mean_departure_load=_means(trips,("handoff_held",))["handoff_held"],
                verified=goals, shots=shots, efficiency=goals/shots if shots else None,
                cycles=len(completed), incomplete_trips=sum(not t["unloaded"] for t in trips),
                peak_held=max(r[4] for r in path), trips=trips, **extra)


def committed_matches(run_dir):
    """Iterate full-match rows referenced by an atomic metrics.jsonl snapshot."""
    root = Path(run_dir)
    for line in (root/"metrics.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["stage"] != "match":
            continue
        name = record["label"]
        batch = json.loads((root/f"{name}.json").read_text(encoding="utf-8"))
        if (record != batch["summary"] or
                not record["trials"] == len(batch["episodes"]) == len(batch["paths"])):
            raise ValueError(f"Unmatched batch summary for {name}")
        check_shift_summary(record, batch["episodes"])
        matches = [episode_pace(e, p) for e, p in zip(batch["episodes"], batch["paths"])]
        for metric in ("shots", "verified", "cycles"):
            if sum(m[metric] for m in matches) != record[metric]:
                raise ValueError(f"Inconsistent {metric} total for {name}")
        for match in matches:
            yield dict(label=name, block=record["block"], kind=record["kind"], seed=record["seed"],
                       pace=record.get("pace","baseline"),
                       **match)


def _means(rows, keys):
    means = {}
    for k in keys:
        values = [r[k] for r in rows if r[k] is not None]
        means[k] = round(fmean(values), 3) if values else None
    return means


def summarize(matches):
    """Group by exploration/control/candidate and layout, counting zero scores."""
    groups = defaultdict(list)
    approach = None
    for match in matches:
        mode = match.get("pace", "baseline")
        if approach is not None and approach != mode:
            raise ValueError("Separate the baseline and neural controllers")
        approach = mode
        groups[match["kind"], match["layout"]].append(match)
    out = {}
    for (kind, layout), group in groups.items():
        complete = [t for m in group for t in m["trips"] if t["complete"]]
        goals = sum(m["verified"] for m in group)
        shots = sum(m["shots"] for m in group)
        out.setdefault(kind, {})[layout] = dict(
            attempts=len(group), shots=shots, verified=goals,
            efficiency=round(goals/shots, 5) if shots else None,
            max_verified=max(m["verified"] for m in group),
            peak_held=max(m["peak_held"] for m in group),
            cycles=len(complete), incomplete_trips=sum(m["incomplete_trips"] for m in group),
            two_cycles_20s=sum((m["cycles_20s"] or 0) >= 2 for m in group),
            scored_after_80s=sum((m["goals_after_80s"] or 0)>0 for m in group),
            scored_after_120s=sum((m["goals_after_120s"] or 0)>0 for m in group),
            departure_means=_means([t for m in group for t in m["trips"]], ("handoff_held",)),
            match_means=_means(group, ("verified", "cycles", "score_20s", "cycles_20s", "score_30s",
                                       "score_80s","goals_after_80s","goals_after_120s","cycles_after_80s")),
            completed_cycle_means=_means(complete, ("duration_s", *TIMES, "peak_held",
                                                    "handoff_held", "shots", "verified")))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--block", type=int, help="Restrict to one zero-based training block")
    parser.add_argument("--pace", help="Restrict to one controller version")
    parser.add_argument("--details", action="store_true", help="Include every match and trip")
    args = parser.parse_args()
    matches = [m for m in committed_matches(args.run) if args.block is None or m["block"] == args.block]
    if args.pace:
        matches = [m for m in matches if m["pace"] == args.pace]
    result = dict(by_controller={v: summarize(m for m in matches if m["pace"] == v)
                                 for v in sorted({m["pace"] for m in matches})})
    if args.details:
        result["matches"] = matches
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
