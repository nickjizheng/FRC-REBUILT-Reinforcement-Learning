"""Summarize the overnight AUTO experiment from the verified recording index."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from statistics import mean
import sys

import numpy as np

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]

from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.team_timing import AUTO_TICKS, HZ, MATCH_FRAMES, frame_count
from scripts.rl.team_highlights import load, movie, write_text


GOAL = 700
FIRST = {"main": 55, "ferry": 43, "credit": 107}
# Keep the two pre-pilot reference runs fixed as the high scores change.
REFERENCES = {("ferry", 32), ("ferry", 41)}
HOME_Y = -4.24


@dataclass(frozen=True)
class Reopening:
    time_s: float
    fuel: int
    robots: int
    delay_s: float | None
    scored: int


@lru_cache(maxsize=2)
def feed_windows(parity):
    """Active-clock ticks, excluding the initial continuous scoring opportunity."""
    if parity not in ("blue", "red"):
        raise ValueError("Missing first-inactive alliance")
    flags = [stage_d.blue_score_window_open(t / HZ, parity) for t in range(MATCH_FRAMES)]
    edges = np.diff(np.asarray([*flags, False], dtype=np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    stops = np.flatnonzero(edges == -1) + 1
    return tuple(zip(starts, stops[1:], strict=True))


def reopenings(frames, parity, pause):
    if frames.shape != (frame_count(pause), 3):
        raise ValueError("Missing physical samples")
    ticks = np.arange(len(frames))[:, None]
    disabled = (ticks >= AUTO_TICKS) & (ticks < AUTO_TICKS + pause)
    if (not np.all(frames["tick"] == ticks)
            or not np.all((frames["phase"] == "disabled") == disabled)
            or np.any(np.diff(frames["goals"].astype(np.int64), axis=0) < 0)):
        raise ValueError("Inconsistent replay clock or goal counters")
    result = []
    for start, stop in feed_windows(parity):
        # Reopenings follow AUTO. Offset physical frames once for the disabled interval.
        i = start + pause
        y = frames["chassis_xyz"][i, :, 1]
        loads = frames["load"][i]
        if not np.isfinite(y).all() or np.any(loads < 0):
            raise ValueError("Invalid home-side measurement")
        home = loads[(y <= HOME_Y) & (loads > 0)]
        totals = frames["goals"][i:stop + pause].sum(axis=1)
        first = np.flatnonzero(totals > totals[0])
        delay = float(first[0]) / HZ if first.size else None
        result.append(Reopening(float(start) / HZ, int(home.sum()), len(home), delay,
                                int(totals[5 * HZ] - totals[0])))
    return tuple(result)


@dataclass
class Match:
    name: str
    experiment: str
    layout: str
    mode: str
    auto: int
    score: int
    assists: str
    waits: str
    yielding: str
    changes: str
    video: str | None
    windows: tuple[Reopening, ...]
    traffic: tuple[float,float,float] | None = None

    @property
    def teleop(self):
        return self.score - self.auto

    def link(self, label="Watch", fallback="-"):
        return f"[{label}]({self.video})" if self.video else fallback


def traffic_totals(frames, pause):
    """Pair-seconds, not a count of collisions. Exclude AUTO and the pause."""
    xy = frames["chassis_xyz"][AUTO_TICKS+pause:,:,:2].astype(np.float64)
    if not np.isfinite(xy).all():
        raise ValueError("Invalid recorded odometry")
    a,b = np.triu_indices(3,k=1)
    slow = np.linalg.norm(np.diff(xy,axis=0),axis=2)*HZ < .30
    close = np.linalg.norm(xy[:-1,a]-xy[:-1,b],axis=2) < 1.30
    near_stop = close & slow[:,a] & slow[:,b]
    lengths = []
    for pair in near_stop.T:
        edges = np.diff(np.r_[False,pair,False].astype(np.int8))
        lengths.extend(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1))
    return (float(close.sum()/HZ),float(sum(v for v in lengths if v>=HZ)/HZ),
            float(max(lengths,default=0)/HZ))


def experiment(row, result):
    branch, index = row["branch"], row["index"]
    if index < FIRST[branch]:
        return "History"
    if not result.get("pause_ticks"):
        return "Control" if branch == "ferry" else "Main without AUTO"
    if branch == "main" and index <= 58:
        return "Pilot"
    tempo = result.get("tempo") or {}
    if tempo.get("clock_only"):
        return "Ferry AUTO + timing only" if branch=="ferry" else "Timing only"
    if tempo.get("guarded_clock"):
        return "Ferry AUTO + timing + ramp and post clearance" + (
            " + return queue" if tempo.get("ramp_queue") else "") + (
            " + trench return" if tempo.get("trench_return") else "") + (
            " + exit clearance" if tempo.get("clear_exit") else "") + (
            " + approach brake" if tempo.get("protect_lip") else "")
    peak = tempo.get("peak_translation")
    label = "Coordination" if tempo.get("yield_crossing", False) else "No yield"
    if branch == "ferry":
        label = "Ferry AUTO" if not tempo else f"Ferry AUTO, {label}"
    if peak is not None:
        label += f" ×{peak:.2f}"
    if tempo.get("trench_escape"):
        label += " + trench escape"
    if tempo.get("closed_topup"):
        label += " + top-up"
    if tempo.get("window_advice"):
        label += " + timing"
    if tempo.get("cycle_budget"):
        label += " + home sweep timing"
    if tempo.get("close_margin"):
        label += " + closing margin"
    if tempo.get("spacing"):
        label += " + spacing"
    if tempo.get("trench_option"):
        label += " + exit choice"
    if tempo.get("camera_pickup"):
        label += " + camera cue"
    if tempo.get("pickup_memory"):
        label += " + pickup history"
    if tempo.get("check_mouth"):
        label += " + trench traffic"
    if tempo.get("clear_home"):
        label += " + home clearance"
    if tempo.get("keep_crossing"):
        label += " + ramp progress"
    if tempo.get("inner_bump"):
        label += " + inner ramp recovery"
    if tempo.get("post_clearance"):
        label += " + post clearance"
    if tempo.get("check_fold"):
        label += " + fold check"
    if tempo.get("ramp_queue"):
        label += " + return queue"
    if (result.get("contact_contract") or {}).get("template") == "v15":
        label += " + calibrated rollers"
    if plan := result.get("collection_plan"):
        label += f" + {plan['capacity']:g} FUEL reference + pickup credit {plan['pickup_weight']:g}"
    return label


def replay(row, count):
    # movie checks the recording hash in the renderer's receipt, score and file size.
    try:
        path = movie(row)
        if path:
            receipt = load(Path(row["out"]) / "ready.json")
            if receipt["frames"] == count and receipt["seconds"] == count // HZ:
                return path.resolve().as_uri()
    except (ValueError, OSError, KeyError, TypeError):
        pass  # A damaged or incomplete render does not invalidate the recording.
    return None


def measure(row):
    index, run = row["index"], Path(row["run"])
    result_path = run / f"{index:04}_result.json"
    archive = Path(row["archive"])
    if "version" in row:
        files = (run / f"{index:04}_capture.json", result_path, archive)
        if [[s.st_size, s.st_mtime_ns] for s in map(Path.stat, files)] != row["version"]:
            raise ValueError("Recording changed since verification")
    result = load(result_path)
    pause = result.get("pause_ticks", 0)
    count = frame_count(pause)
    score = row["score"]
    if (result["index"] != index or result["layout"] != row["layout"]
            or row["mode"] != ("PPO" if result["explore"] else "Eval")
            or result["verified"] != row["verified"] or sum(row["verified"]) != score
            or result["team_score"] != score or result["sensor"] != score
            or row.get("pause_ticks", 0) != pause or result["elapsed_s"] != 159.9):
        raise ValueError("Inconsistent match result")
    # Memory-map one recording at a time. Avoid copying the shared FUEL poses.
    frames = np.load(archive, mmap_mode="r", allow_pickle=False)
    if frames.shape != (count, 3) or frames["goals"][-1].tolist() != row["verified"]:
        raise ValueError("Incomplete match or inconsistent terminal counters")
    goals = frames["goals"][AUTO_TICKS + pause].tolist()
    auto = sum(goals)
    if pause and (auto != row["auto_score"] or auto != result["auto_score"]
                  or result["auto_goals"] != goals or result["teleop_score"] != score - auto):
        raise ValueError("Inconsistent AUTO handoff")

    assists = str(result.get("transfer", {}).get("conversions", "-"))
    if "all_transfers" in result:
        assists += f" ({result['all_transfers']['conversions']})"
    waits = result.get("closed_low_load_s")
    decisions = result.get("decisions")
    changes = "-"
    if decisions is not None:
        # Exit selection uses a travel prior. It has no solo benchmark.
        decisions = {k:v for k,v in decisions.items() if k != "trench"}
        changed = sum(d.get("net_vs_solo",d["changed"]) for d in decisions.values())
        offered = sum(d["offered"] for d in decisions.values())
        changes = f"{changed}/{offered}"
        if any("clock_changes" in d for d in decisions.values()):
            clock = sum(d.get("clock_changes",0) for d in decisions.values())
            learned = sum(d["changed"] for d in decisions.values())
            changes += f" ({clock} clock, {learned} learned)"
    yielding = result.get("tempo_metrics", {}).get("yield_robot_s")
    compare_windows = pause or (row["branch"], index) in REFERENCES
    windows = reopenings(frames, result["parity"], pause) if compare_windows else ()
    return Match(f"{row['branch']} {index}", experiment(row, result), row["layout"],
                 row["mode"], auto, score, assists, f"{sum(waits):.1f}" if waits else "-",
                 f"{yielding:.1f}" if yielding is not None else "-", changes, replay(row, count), windows,
                 traffic_totals(frames,pause) if compare_windows else None)


def best(rows):
    top = max(rows, key=lambda r: r.score, default=None)
    if top is None:
        return "No verified matches yet."
    gap = f"{GOAL - top.score} short" if top.score < GOAL else "target reached"
    link = f" {top.link()}" if top.video else ""
    return (f"**{top.score}/{GOAL}** ({gap}) on {top.name}, {top.layout} {top.mode}. "
            f"{top.auto} AUTO + {top.teleop} TELEOP.{link}")


def window_table(matches):
    rows = [r for r in matches if r.windows]
    if not rows:
        return []
    lines = ["", "## When the HUB reopened", "",
             "Values follow the first / second reopening on the match clock. Home means chassis Y ≤ "
             f"{HOME_Y} m and at least one FUEL on board. This measures proximity only. "
             "Shooter readiness is unknown. Delay runs until the first new goal within the feed window. "
             "The final column shows the team score increase over the next 5.0 s.", "",
             "| Match | Layout | Mode | Score | Opens (s) | Home FUEL | Loaded robots home | First goal (s) | Goals in 5 s |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        cells = [(f"{w.time_s:g}", str(w.fuel), str(w.robots),
                  f"{w.delay_s:.1f}" if w.delay_s is not None else "none", str(w.scored))
                 for w in r.windows]
        paired = " | ".join(" / ".join(column) for column in zip(*cells))
        lines.append(f"| {r.name} | {r.layout} | {r.mode} | {r.score} | {paired} |")
    return lines


def report(night: Path, *, cutoff=None) -> str:
    path = night / "highlights" / "recordings.json"
    stamp = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    index = load(path)
    excluded = set(index.get("errors", {}))
    matches = []
    for row in sorted(index["records"], key=lambda r: (r["branch"], r["index"]), reverse=True):
        key = f"{row['branch']}-{row['index']}"
        if key in excluded:
            continue
        try:
            if cutoff is not None:
                # A worker may finish its last game after the requested time.
                # Count a game only when the numbered checkpoint was saved.
                ck = Path(row["run"])/f"{row['index']:04}_team.pt"
                if ck.stat().st_mtime > cutoff:
                    continue
            matches.append(measure(row))
        except (ValueError, KeyError, OSError, IndexError, TypeError, EOFError):
            excluded.add(key)

    current = [r for r in matches if r.experiment != "History"]
    history = [r for r in matches if r.experiment == "History"]
    programmed = [r for r in current if r.experiment not in ("Control", "Main without AUTO")]
    lines = ["# Three-robot overnight report", "",
             f"Verified index updated {stamp:%Y-%m-%d %H:%M %z}.", "",
             f"- Default layout with programmed AUTO — {best([r for r in programmed if r.layout=='official'])}",
             f"- Default layout, greedy evaluation with programmed AUTO — {best([r for r in programmed if r.layout=='official' and r.mode=='Eval'])}",
             f"- Tonight's best with programmed AUTO — {best(programmed)}",
             f"- Concurrent control — {best([r for r in current if r.experiment == 'Control'])}",
             f"- Earlier best in the verified index — {best(history)}", "",
             "## Scores by experiment", "",
             "| Experiment | Layout | Mode | Matches | Mean AUTO | Mean TELEOP | Mean FUEL | Best |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    if cutoff is not None:
        mark = datetime.fromtimestamp(cutoff).astimezone()
        lines[2:2] = [f"Includes games saved through {mark:%Y-%m-%d %H:%M %z} only.", ""]
    groups = defaultdict(list)
    for r in matches:
        groups[r.experiment, r.layout, r.mode].append(r)
    for (label, layout, mode), rows in sorted(groups.items()):
        top = max(rows, key=lambda r: r.score)
        score = top.link(str(top.score), str(top.score))
        lines.append(f"| {label} | {layout} | {mode} | {len(rows)} | "
                     f"{mean(r.auto for r in rows):.1f} | {mean(r.teleop for r in rows):.1f} | "
                     f"{mean(r.score for r in rows):.1f} | {score} ({top.name}) |")

    lines.extend(["", "## Tonight's matches", "",
                  "| Match | Experiment | Layout | Mode | AUTO | TELEOP | FUEL | Assists | Wait (s) | Yield (s) | Changed | Video |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for r in current:
        lines.append(f"| {r.name} | {r.experiment} | {r.layout} | {r.mode} | {r.auto} | "
                     f"{r.teleop} | **{r.score}** | {r.assists} | {r.waits} | {r.yielding} | "
                     f"{r.changes} | {r.link()} |")
    lines.extend(window_table(matches))
    lines.extend(["", "## Reading the results", "",
                  "- Main 55–58 used the pilot opening. From 59, Coordination means yielding at crossings. "
                  "The multiplier shows the peak drive command. Yield sums robot-seconds spent yielding.",
                  "- Ferry 43 onward is the concurrent control until it switches to programmed AUTO. "
                  "Programmed AUTO includes goals during the 3 s disabled interval. "
                  "Other runs split at 20 s without a pause.",
                  "- PPO uses exploration. Eval uses greedy actions. Different seeds and branch histories "
                  "limit comparisons. Official describes the starting layout in this unopposed simulation.",
                  "- Assists count teammate scores from fresh passes, with totals including recycled FUEL "
                  "in parentheses when available. Wait sums robot-seconds in shooting mode with 1–5 FUEL "
                  "and a closed HUB. Changed counts greedy team decisions differing from the solo policy "
                  "over opportunities, excluding sampling noise. Clock and learned changes can cancel. "
                  "A dash indicates missing data."])
    if any(r.traffic for r in matches):
        lines.extend(["", "## TELEOP traffic", "",
                      "Close sums pair-seconds below 1.30 m between chassis centers. Slow counts only "
                      "intervals of at least a second when both partners moved below 0.30 m/s. "
                      "Some pairs may be shooting or parked. Neither measure establishes physical contact.",
                      "", "| Run | Close (s) | Slow (s) | Longest close and slow interval (s) |",
                      "|---|---:|---:|---:|"])
        for r in matches:
            if r.traffic:
                lines.append(f"| {r.name} | " + " | ".join(f"{v:.1f}" for v in r.traffic) + " |")
    if excluded:
        lines.extend(["", f"Failed verification or consistency checks — {', '.join(sorted(excluded))}."])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", type=Path)
    parser.add_argument("--out", type=Path, help="Write Markdown atomically instead of printing it")
    args = parser.parse_args(argv)
    body = report(args.night)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_text(args.out, body)
    else:
        print(body, end="")


if __name__ == "__main__":
    main()
