"""Read-only late collection and exit comparison for verified alliance captures."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import sys

import numpy as np

if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    sys.path[:0]=[str(root),str(root/"src")]

from scripts.rl.team_highlights import load, write_text
from scripts.rl.team_morning_report import measure, FIRST, REFERENCES


def collect(frames, pause, trips=None, paths=None, choices=None):
    """Measure active collection time and inventory changes from physical frames."""
    rows=frames[200+pause:]
    metrics=[]
    for begin,end in [(60,105),(105,160)]:
        part=rows[(begin-20)*10:(end-20)*10+1]
        active=part["phase"][:-1]=="collect"
        delta=np.diff(part["load"].astype(int),axis=0)
        ticks=int(active.sum())
        gain=int(delta[active].sum())
        lip=int((active & (np.abs(part["chassis_xyz"][:-1,:,1])>2.45)).sum())
        metrics.append((ticks/10,gain,lip/10))
    exits=[]
    for i in range(rows.shape[1]):
        phases=rows["phase"][:,i]
        picks=[e for e in paths[i]["events"] if e.get("kind")=="exit_choice"] if paths else []
        for start in np.flatnonzero((phases[1:]=="exit") & (phases[:-1]!="exit"))+1:
            # Compare starts in the same part of the field and leave time
            # for a crossing and pickup. Include the trip to the entrance.
            compare=(trips is not None or choices is not None) and start+200<=1400
            zone="Side" if abs(rows["chassis_xyz"][start,i,0])>2.72 else "Inside"
            out=np.flatnonzero(phases[start:]!="exit")
            choice=None
            if compare and zone=="Side" and choices is not None:
                stop=start+out[0] if len(out) else len(rows)
                # Events use the live clock, independent of disabled frames.
                choice=next(("trench" if e["trench"] else "bump" for e in picks
                             if start+200<=e["t"]<stop+200),None)
            if not len(out):
                exits.append(("unfinished",None,None))
                if compare and trips is not None:
                    trips.append((zone,"unfinished",None,None,None))
                if choice:
                    choices.append((choice,"unfinished",None,None))
                continue
            cross=start+out[0]
            if phases[cross]!="collect":
                continue
            x=abs(rows["chassis_xyz"][cross,i,0])
            route="trench" if x>2.72 else "bump"
            # Stop before unloading. Censor an unfinished observation at the buzzer.
            rest=np.flatnonzero(phases[cross:]!="collect")
            end=min(cross+100,cross+rest[0]) if len(rest) else cross+100
            gain=(int(rows["load"][end,i])-int(rows["load"][cross,i])
                  if end<len(rows) else None)
            exits.append((route,out[0]/10,gain))
            if compare:
                depart_end=min(start+100,end)
                from_start=int(rows["load"][depart_end,i])-int(rows["load"][start,i])
                if trips is not None:
                    trips.append((zone,route,out[0]/10,from_start,gain))
                if choice:
                    choices.append((choice,route,out[0]/10,from_start))
    return metrics,exits


def route_table(groups):
    if not any(groups.values()):
        return []
    lines=["## Default field departures by starting position","",
           "Main matches from 59 onward with the trench option enabled. Each departure had at "
           "least 20 seconds remaining. Side means the robot started more than 2.72 m from the "
           "field’s long centerline. A fallback that crossed a BUMP counts as a BUMP.",
           "", "Medians include travel in the first pickup column. The second pickup column "
           "starts at the crossing and gives its sample count in parentheses. Both stop at "
           "the end of collection or ten seconds, whichever comes first. The route varies "
           "with traffic and policy choices, so these figures cannot isolate a route’s effect.","",
           "| Mode | Start | Actual route | Trips | Travel (s) | Net FUEL from departure | Net FUEL from crossing |",
           "|---|---|---|---:|---:|---:|---:|"]
    for mode,trips in groups.items():
        for zone in ("Side","Inside"):
            for route,label in (("trench","Trench"),("bump","BUMP"),("unfinished","Unfinished")):
                group=[r for r in trips if r[:2]==(zone,route)]
                if not group:
                    continue
                cells=[]
                for column in (2,3,4):
                    values=[r[column] for r in group if r[column] is not None]
                    cell=f"{median(values):.1f}" if values else "–"
                    if values and column==4:
                        cell+=f" ({len(values)})"
                    cells.append(cell)
                lines.append(f"| {mode} | {zone} | {label} | {len(group)} | "+" | ".join(cells)+" |")
    return lines+[""]


def choice_table(groups):
    if not any(groups.values()):
        return []
    lines=["### Side departures grouped by the robot’s initial choice","",
           "Only departures where the policy was offered both routes appear here. A trench choice "
           "that fell back to a BUMP stays in the trench row. Medians use completed trips and "
           "count travel from departure. The pickup measure stops at ten seconds or the end of "
           "collection. Differences in available FUEL and traffic still matter.","",
           "| Mode | Selected | Trips | Crossed trench | Crossed BUMP | Unfinished | Travel (s) | Net FUEL from departure |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode,trips in groups.items():
        for option,label in (("trench","Trench"),("bump","BUMP")):
            rows=[r for r in trips if r[0]==option]
            if not rows:
                continue
            counts=[str(sum(r[1]==kind for r in rows)) for kind in ("trench","bump","unfinished")]
            done=[r for r in rows if r[1]!="unfinished"]
            stats=(f"{median(r[2] for r in done):.2f} | {median(r[3] for r in done):.1f}"
                   if done else "– | –")
            lines.append(f"| {mode} | {label} | {len(rows)} | "+" | ".join(counts)+f" | {stats} |")
    return lines+[""]


def summary(exits,route):
    attempts=[e for e in exits if e[0]==route]
    if not attempts:
        return "–"
    gains=[e[2] for e in attempts if e[2] is not None]
    gain=f"{median(gains):.1f}" if gains else "–"
    return f"{len(attempts)} / {median(e[1] for e in attempts):.1f} / {gain}"


def endgame(frames,pause):
    """Distinguish unsuccessful trips from collection that turns into late goals."""
    rows=frames[pause:]
    if len(rows)!=1600:
        raise ValueError("Missing end of match")
    exiting=rows["phase"]=="exit"
    # A crossing already underway at 145 s is not a new departure.
    late=int((exiting[1450:] & ~exiting[1449:-1]).sum())
    goals=int(rows["goals"][-1].sum())-int(rows["goals"][1449].sum())
    return late,goals,int(rows["load"][-1].sum())


def report(base):
    index=load(base/"highlights"/"recordings.json")
    groups={"PPO":[],"Eval":[]}
    picks={"PPO":[],"Eval":[]}
    lines=["# Later exits and collection","",
           "Each route shows completed crossings / median travel seconds / median FUEL gained "
           "in up to 10 seconds of collection before the next phase. The crossing position "
           "determines the route. An incomplete pickup at the buzzer has no gain sample. "
           "These are different starting poses and traffic conditions, so the difference is descriptive.",
           "", "The two time ranges show net hopper gain per robot-second of collection. "
           "Lip time counts collection beyond 2.45 m from midfield along the long axis. "
           "The choice column shows selected trenches / offers, then fallbacks and, when enabled, "
           "approaches deferred or canceled due to traffic beyond the trench. "
           "Cues measure time with camera assistance before the PPO steering decision. "
           "The final column counts new exits and HUB arrivals in the last 15 seconds, followed by "
           "total hopper inventory at the buzzer. Leftover FUEL does not necessarily represent scoreable shots.","",
           "| Run | Layout | Mode | FUEL | BUMP | Trench | Choice | Unfinished | 60–105 s | 105–160 s | Lip (s) | Cues (s) | Last 15 s exits / goals / left |",
           "|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for rec in sorted(index["records"],key=lambda r:(r["branch"],r["index"]),reverse=True):
        branch,i=rec["branch"],rec["index"]
        if i<FIRST[branch] and (branch,i) not in REFERENCES:
            continue
        if f"{branch}-{i}" in index.get("errors",{}):
            continue
        try:
            r=measure(rec)
            frames=np.load(rec["archive"],mmap_mode="r",allow_pickle=False)
            trips,choices=[],[]
            log=Path(rec["run"])/f"{i:04}_paths.json"
            paths=load(log) if branch=="main" and i>=59 and r.layout=="official" and log.is_file() else None
            metrics,exits=collect(frames,rec.get("pause_ticks",0),trips,paths,choices)
            closing=" / ".join(map(str,endgame(frames,rec.get("pause_ticks",0))))
            result=load(Path(rec["run"])/f"{i:04}_result.json")
            e=result.get("egress")
            if (branch=="main" and i>=59 and r.layout=="official" and e
                    and (result.get("tempo") or {}).get("trench_option")):
                groups[r.mode].extend(trips)
                picks[r.mode].extend(choices)
            offer=f"{e['selected_trench']}/{e['choices']}, {e['fallbacks']}" if e else "–"
            if e and "mouth_blocks" in e:
                offer += f", {e['mouth_blocks']}"
            cue=result.get("pickup",{}).get("cue_robot_s","–")
            rates=[f"{gain/t:.2f}" if t else "–" for t,gain,_ in metrics]
            stuck=sum(x[0]=="unfinished" for x in exits)
            lines.append(f"| {r.name} | {r.layout} | {r.mode} | {r.score} | {summary(exits,'bump')} | "
                         f"{summary(exits,'trench')} | {offer} | {stuck} | {rates[0]} | {rates[1]} | "
                         f"{sum(m[2] for m in metrics):.1f} | {cue} | {closing} |")
        except (ValueError,KeyError,OSError,IndexError,TypeError,EOFError) as exc:
            print("Skipped",branch,i,exc,file=sys.stderr)
    if any(groups.values()):
        lines[2:2]=route_table(groups)+choice_table(picks)+["## Individual matches",""]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    body=report(args.night)
    if args.out:
        write_text(args.out,body)
    else:
        print(body,end="")
