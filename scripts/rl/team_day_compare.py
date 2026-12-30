"""Summarize verified matches in independent, checkpoint-matched runs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
import sys

import numpy as np

if __name__=="__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "src")]

from frc_rebuilt.rl.team_timing import AUTO_TICKS
from scripts.rl.team_highlights import load, write_text, movie
from scripts.rl.team_cycle_report import analyze
from scripts.rl.team_morning_report import measure


def branches(day):
    yield "Reference", day, 8768
    yield "Trial", day/"trial", 8769
    hopper = day/"hopper"
    if (all((hopper/path).is_file() for path in ("night.json", "lineage.json", "highlights/recordings.json"))
            and load(hopper/"night.json").get("runs", {}).get("main")):
        yield "Hopper", hopper, 8770


def load_stats(row):
    """Use recorded custody on the first return tick, including sparse departures."""
    frames = np.load(row["archive"], mmap_mode="r", allow_pickle=False)
    teleop = frames[AUTO_TICKS + row["pause_ticks"]:]
    phase = teleop["phase"]
    depart = (phase[:-1] == "collect") & (phase[1:] == "return")
    return (int(frames["load"][:AUTO_TICKS].max()), int(teleop["load"].max()),
            teleop["load"][1:][depart].tolist())


def load_cells(rows):
    auto, teleop, departures = zip(*rows)
    loads = [load for trip in departures for load in trip]
    average = f"{mean(loads):.1f} ({len(loads)})" if loads else "– (0)"
    return f"{max(auto)} / {max(teleop)} | {average}"


def summarize(day, arms=None):
    groups = defaultdict(list)
    games = []
    errors = []
    parent = load(day/"lineage.json")
    for name, directory, _ in (branches(day) if arms is None else arms):
        lineage = load(directory/"lineage.json")
        if any(lineage[k] != parent[k] for k in ("hashes","trained","first_new_game")):
            raise ValueError("Experiments started from different checkpoints")
        cfg = load(directory/"night.json")
        run = Path(cfg["runs"]["main"]).resolve()
        index = load(directory/"highlights"/"recordings.json")
        for key in index.get("errors",{}):
            errors.append(f"{name} {key}")
        for row in index["records"]:
            i = row["index"]
            if (row["branch"]!="main" or i<parent["first_new_game"] or
                    f"main-{i}" in index.get("errors",{})):
                continue
            if Path(row["run"]).resolve()!=run:
                raise ValueError("Mixed recording directories")
            r = load(run/f"{i:04}_result.json")
            if (r["ppo_ticks"] != (1399 if row["mode"]=="PPO" else 0)
                    or r["cameras"]!=12 or r["fuel"]!=504 or r["pause_ticks"]!=30):
                raise ValueError(f"Unexpected rollout contract for {name} {i}")
            match = measure(row)
            tempo = r["tempo"]
            flags = [label for k,label in [("cycle_budget","home timing"),("pickup_memory","pickup history"),
                                            ("close_margin","closing margin")]
                     if tempo.get(k)]
            if (r.get("contact_contract") or {}).get("template") == "v11":
                capacity = r.get("fullness_capacity")
                flags.append("v11 hopper" + (f", preference {capacity:g}" if capacity is not None else ""))
            if r.get("sender"):
                p = r["sender"]["profile"]
                guide = f"{p['guide']:.2f} m/s"
                if p.get("only_at_stop"):
                    guide += " at hood stop only"
                elif p.get("far_guide") is not None:
                    guide += f" near, {p['far_guide']:.2f} m/s far"
                if p.get("long_map"):
                    guide += f", range trim from {p.get('min_long_load', 0)} FUEL at trigger press"
                flags.append(f"{r['contact_contract']['template']} foam, drum {p['drum']:.3f}, guides {guide}")
            profile = " + ".join(flags) or "baseline"
            visits, _, middle, late = analyze(row)
            stats = load_stats(row)
            block = i - (i-3)%8
            layout = "Default" if row["layout"]=="official" else "Random"
            groups[(block,layout,row["mode"],name,profile)].append((match,visits,middle,late,stats))
            games.append((i,name,layout,match,movie(row),r["verified"],stats))
    return groups, games, errors


def report(day, goal=1000):
    arms = list(branches(day))
    groups, games, errors = summarize(day, arms)
    dashboards = [f"[{name} dashboard](http://127.0.0.1:{port}/team)" for name, _, port in arms]
    lines = ["# Three-robot training", "",
             f"Updated {datetime.now().astimezone():%Y-%m-%d %H:%M %z}. Target **{goal} verified HUB arrivals** in an unopposed match on the default layout.", "",
             " · ".join(dashboards + ["[Historical cycles](history-cycles.md)"]), "",
             "All runs started with the same policy and optimizer trained through 96. Matches 97 and 98 on the dashboards were inherited evaluations. Only new verified matches appear here. AUTO is programmed, followed by 3 s disabled and PPO-controlled TELEOP with assistance. Eval turns exploration off.", ""]
    for name, directory, _ in arms:
        status = directory/"status.json"
        job = load(status).get("jobs", {}).get("main", {}) if status.is_file() else {}
        if job.get("state") == "STOP" and not job.get("pids"):
            last = max((g[0] for g in games if g[1] == name), default=None)
            if last is not None:
                lines += [f"{name} paused after match {last}.", ""]
    default = [g for g in games if g[2]=="Default"]
    if default:
        n, name, _, m, path, _, _ = max(default,key=lambda g:g[3].score)
        watch = f" [Replay]({path.as_uri()})" if path else ""
        lines += [f"Best new default match **{m.score}** from {name} {n} ({m.mode}), with {m.auto} AUTO and {m.teleop} TELEOP.{watch}",""]
    lines += ["## Block results", "",
              "Official-only blocks have six official PPO matches and two official evaluations. Earlier mixed blocks include randomized matches. Compare equal sample sizes within the same layout and mode. Physics can diverge at the same seed.", "",
              "| Block | Layout | Mode | Run | Settings | Games | AUTO | TELEOP | Total | Best | Peak AUTO / TELEOP | Return load (n) | Mid | Late | Sparse home (s) | Late exits scored / tried |",
              "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (start,layout,mode,name,profile), rows in sorted(groups.items(),reverse=True):
        results = [r[0] for r in rows]
        trips = [t for row in rows for t in row[1]]
        sparse = sum(t.ticks for t in trips if t.kind=="home" and t.start<1400 and
                     t.mass is not None and t.mass<5)/10/len(rows)
        final = [t for t in trips if t.kind=="exit" and t.start>=1400]
        def rate(k):
            ticks = sum(row[k][1] for row in rows)
            return f"{10*sum(row[k][0] for row in rows)/ticks:.2f}" if ticks else "–"
        lines.append(f"| {start}–{start+7} | {layout} | {mode} | {name} | {profile} | {len(rows)} | "
                     f"{mean(r.auto for r in results):.1f} | {mean(r.teleop for r in results):.1f} | "
                     f"{mean(r.score for r in results):.1f} | {max(r.score for r in results)} | "
                     f"{load_cells(row[4] for row in rows)} | "
                     f"{rate(2)} | {rate(3)} | {sparse:.1f} | {sum(t.goals>0 for t in final)} / {len(final)} |")
    lines += ["", "Peak is the largest recorded load on one robot in each period, excluding disabled time. Return load is the average FUEL aboard when a robot switches directly from collecting to returning in TELEOP. The count in parentheses is the number of departures. Preference is the capacity reference used by the policy.", "",
              "Mid and late are net FUEL per second of neutral collection at 60–105 and 105–160 s. Sparse home is mean combined robot time per match on home pickups with estimated mass below five before 140 s, including follow-up shooting. Late exits begin at or after 140 s. Only goals attributable to those trips count.", "",
              "## Verified matches", "",
              "| Match | Layout | Mode | AUTO | TELEOP | Total | Right / left / hub | Peak AUTO / TELEOP | Return load (n) | Home at 55 / 105 s | First 5 s goals |",
              "|---|---|---|---:|---:|---:|---|---|---|---|---|"]
    for i,name,layout,m,path,counts,stats in sorted(games,key=lambda g:(-g[0],g[1])):
        score = f"[{m.score}]({path.as_uri()})" if path else str(m.score)
        times = " / ".join(f"{w.time_s:g}" for w in m.windows)
        suffix = "" if times=="55 / 105" else f" (at {times} s)"
        loaded = " / ".join(str(w.fuel) for w in m.windows)
        goals = " / ".join(str(w.scored) for w in m.windows)
        lines.append(f"| {name} {i} | {layout} | {m.mode} | {m.auto} | {m.teleop} | **{score}** | "
                     f"{' / '.join(map(str,counts))} | {load_cells([stats])} | {loaded}{suffix} | {goals} |")
    if errors:
        lines += ["", "Excluded from scoring due to verification errors — "+", ".join(errors)]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",type=Path)
    args=parser.parse_args()
    write_text(args.day/"comparison.md",report(args.day))
