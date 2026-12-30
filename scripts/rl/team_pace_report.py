"""Compare completed team runs using the supervisor's verified recording index.

Never launch Isaac or write to the runs. A close, slow pair is a congestion
indicator, not evidence of a physical contact. Durations are in robot-seconds.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rl.team_stalls import scan
from frc_rebuilt.rl.team_timing import AUTO_TICKS, frame_count


def measure(row):
    index, run = row["index"], Path(row["run"])
    load = lambda name: json.loads((run/f"{index:04}_{name}.json").read_bytes())
    r, paths = load("result"), load("paths")
    frames = np.load(row["archive"], mmap_mode="r", allow_pickle=False)
    pause = r.get("pause_ticks",0)
    if (frames.shape != (frame_count(pause), 3) or r["team_score"] != row["score"] or
            frames[-1]["goals"].tolist() != row["verified"] or
            r["sensor"] != row["score"] or r["elapsed_s"]!=159.9):
        raise ValueError(f"Recording mismatch: {run} #{index}")
    xy = np.ascontiguousarray(frames["chassis_xyz"][...,:2])
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=2)*10.
    phase = frames["phase"][:-1]
    # Keep the full physical timebase for speed. Joining the last AUTO
    # pose directly to TELEOP would treat three seconds of drift as 0.1 s.
    disabled = np.zeros(len(phase),bool)
    disabled[AUTO_TICKS:AUTO_TICKS+pause] = True
    if not np.all((phase=="disabled")==disabled[:,None]):
        raise ValueError("Inconsistent disabled interval")
    moving = (phase=="exit") | (phase=="return")
    delta = xy[:-1,:,None,:] - xy[:-1,None,:,:]
    distances = np.linalg.norm(delta, axis=3)
    distances[:,range(3),range(3)] = np.inf
    close_slow = moving & (distances.min(2)<1.25) & (speed<.30)
    cleared = (phase=="shoot") & (frames["load"][:-1]==0)
    # Only completed transitions. Subtract the first physically empty pose
    # from the first pose with a new mode. Report medians across robots.
    dwell = []
    for i in range(3):
        edges = np.diff(np.r_[False, cleared[:,i],False].astype(int))
        for a,b in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
            if b<len(phase) and phase[b,i]!="shoot":
                dwell.append((b-a)/10.)
    stalls = [scan(p["path"], r["parity"]) for p in paths]
    scores = frames["goals"].sum(1)
    release = sum(e.get("kind")=="exit_in_flight" for p in paths for e in p["events"])
    return dict(branch=row["branch"], index=index, layout=row["layout"], mode=row["mode"],
                profile=r.get("tempo",{}).get("peak_translation",.70), score=row["score"],
                pause_ticks=pause, auto_score=r.get("auto_score"),
                first30=int(scores[300+pause]), last55=int(scores[-1]-scores[1050+pause]),
                last30=int(scores[-1]-scores[1300+pause]), parity=r["parity"],
                exit_mps=round(float(speed[phase=="exit"].mean()),3),
                return_mps=round(float(speed[phase=="return"].mean()),3),
                close_slow_s=round(float(close_slow.sum())/10,2),
                dwell_s=median(dwell) if dwell else None, rolling_exits=release,
                loaded_hold_s=sum(h["ticks"] for s in stalls for h in s["holds"])/10.,
                fast_s=r.get("tempo_metrics",{}).get("faster_robot_s",0.))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("night", type=Path)
    p.add_argument("--first", type=int, default=27)
    p.add_argument("--last", type=int, default=9999)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    records = json.loads((args.night/"highlights"/"recordings.json").read_bytes())["records"]
    trials = [measure(row) for row in sorted(records,key=lambda r:(r["branch"],r["index"]))
              if args.first <= row["index"] <= args.last]
    if args.json:
        print(json.dumps(trials, allow_nan=False))
        return
    groups = defaultdict(list)
    for r in trials:
        mode = "AUTO+"+r["mode"] if r["pause_ticks"] else r["mode"]
        groups[r["branch"],r["profile"],mode,r["layout"]].append(r)
    print("branch gain mode layout n scores | means: score first30 last55 last30 exit_mps return_mps close_slow_s dwell_s loaded_hold_s fast_s")
    keys = ("score","first30","last55","last30","exit_mps","return_mps",
            "close_slow_s","dwell_s","loaded_hold_s","fast_s")
    for key, rows in sorted(groups.items()):
        metrics = []
        for k in keys:
            vals = [r[k] for r in rows if r[k] is not None]
            metrics.append(f"{mean(vals):.2f}" if vals else "-")
        print(*key,len(rows),",".join(f"{r['index']}={r['score']}" for r in rows),"|",*metrics)


if __name__ == "__main__":
    main()
