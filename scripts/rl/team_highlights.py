"""Rank sensor-verified physical recordings and render the best spectator replay."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from frc_rebuilt.rl.team_timing import HZ, frame_count


def load(path):
    return json.loads(path.read_bytes())


def write_text(path, text):
    # Windows readers can briefly deny DELETE sharing on the destination.
    temp=path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(text,encoding="utf8")
    for attempt in range(21):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt==20:
                raise
            time.sleep(.25)


def publish(path, obj):
    write_text(path,json.dumps(obj, indent=2, allow_nan=False))


def pre_match(run, index, result):
    choice = result.get("checkpoint_choice") or {}
    if not choice.get("applied"):
        return run/f"{index-1:04}_team.pt"
    from scripts.rl.watch_team_physics import digest
    source = choice["source_index"]
    path = run/f"{source:04}_team.pt"
    if choice["first_index"] != index or not 3 <= source < index or digest(path).hex() != choice["sha256"]:
        raise ValueError("Unverified fallback weights")
    return path


def verify(run, label, index, folder):
    from scripts.rl import render_team_record as renderer, export_team_video as video
    capture = load(run/f"{index:04}_capture.json")
    result = load(run/f"{index:04}_result.json")
    archive = Path(capture["archive"]).resolve()
    expected = (run.with_name(run.name+"-audit")/"full_physics").resolve()
    if (archive.parent != expected or not archive.name.startswith(f"seed_{result['seed']}_")
            or result["stage"]!="match" or result.get("control")=="route"
            or result["robots"]!=3 or result["fuel"]!=504 or result["cameras"]!=12
            or result["elapsed_s"]!=159.9 or result["index"]!=index):
        raise ValueError("Expected a full three-robot policy recording")
    dest = folder/f"{label}-{index:04}-{result['team_score']}"
    with contextlib.redirect_stdout(io.StringIO()):
        renderer.prepare(archive,dest,field_only=True)
    _,_,_,proof=video.read(run,index,dest)
    if proof["verified_goal_events"]!=result["team_score"]:
        raise ValueError("Unverified final score")
    return dict(branch=label,index=index,score=result["team_score"],layout=result["layout"],
                mode="Fixed policy" if result.get("rollout_only") else ("PPO" if result["explore"] else "Eval"),
                seed=result["seed"],
                pause_ticks=result.get("pause_ticks",0),auto_score=result.get("auto_score"),
                run=str(run),out=str(dest),archive=str(archive),sha256=proof["sha256"],
                verified=result["verified"],pre_match_checkpoint=str(pre_match(run,index,result)))


def catalogue(runs,folder):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/"recordings.json"
    cache=load(path)["records"] if path.exists() else []
    previous={(r["branch"],r["index"]):r for r in cache}
    records,errors=[],{}
    for name,run in runs.items():
        for capture in run.glob("????_capture.json"):
            idx=int(capture.name[:4])
            result=run/f"{idx:04}_result.json"
            ck=run/f"{idx:04}_team.pt"
            if not result.exists() or not ck.exists():
                continue
            try:
                archive=Path(load(capture)["archive"])
                files=[capture,result,archive]
                stamp=[(f.stat().st_size, f.stat().st_mtime_ns) for f in files]
                version=[list(s) for s in stamp]
                row=previous.get((name,idx))
                if not row or row.get("version")!=version or row["run"]!=str(run):
                    row=verify(run,name,idx,folder)
                    row["version"]=version
                elif (idx-3)%8==0:
                    # A long-running supervisor may have cached this before
                    # it knew about a different parent at the block boundary.
                    row["pre_match_checkpoint"]=str(pre_match(run,idx,load(result)))
                # The first evaluation of a branch inherits its parent's policy.
                prior=Path(row["pre_match_checkpoint"])
                if not prior.is_file() and name=="ferry":
                    parent=runs["main"]/prior.name
                    from scripts.rl.watch_team_physics import digest
                    if not parent.exists() or digest(parent).hex()!=load(run/"team_config.json").get("parent_sha256"):
                        raise ValueError("Unverified parent weights")
                    row["pre_match_checkpoint"]=str(parent)
                elif not prior.exists():
                    raise ValueError("Missing pre-match weights")
                records.append(row)
            except Exception as exc:
                errors[f"{name}-{idx}"]=str(exc)
    records.sort(key=lambda x:(-x["score"],x["branch"],x["index"]))
    publish(path,dict(records=records,errors=errors))
    return records,errors


def movie(row):
    path=Path(row["out"])/"ready.json"
    if not path.exists():
        return None
    proof=load(path)
    file=Path(row["out"])/proof["file"]
    if (proof["sha256"]==row["sha256"] and row["score"]==proof["score"]
            and file.is_file() and file.stat().st_size==proof["size"]):
        return file
    return None


def queued(records, *, final=False):
    """Include official-layout milestones even after a higher practice score."""
    milestones = (500,550,600,650,700)
    best = official = 0
    for r in records:
        if movie(r):
            best=max(best, r["score"])
            if r.get("layout")=="official":
                official=max(official, r["score"])
    for r in records:
        if (Path(r["out"])/"REQUEST").is_file() and not movie(r):
            return r
        if r.get("layout")=="official" and any(official < goal <= r["score"] for goal in milestones):
            return r
        if r["score"]<=best or r["score"]<500:
            continue
        if any(best < goal <= r["score"] for goal in milestones) or final:
            return r
    return None


def write_index(folder,records,errors):
    rows=["# Team match recordings","",
          "All scores use individually verified HUB goals. Recordings cover 160 seconds of match time. "
          "Programmed AUTO runs also show the three-second disabled interval. "
          "Links appear after the field view has been rendered and decoded.","",
          "| FUEL | Run | Layout | Mode | Robot scores | Replay |",
          "|---:|---|---|---|---|---|"]
    for row in records:
        file=movie(row)
        pending=(Path(row["out"])/"REQUEST").is_file()
        link=f"[Watch]({file.relative_to(folder).as_posix()})" if file else ("Queued" if pending else "Recorded")
        values=" / ".join(map(str,row["verified"]))
        mode = row["mode"]
        if row.get("pause_ticks"):
            mode=f'AUTO ({row["auto_score"]}) + {mode}'
        rows.append(f'| {row["score"]} | {row["branch"]} {row["index"]} | {row["layout"]} | {mode} | {values} | {link} |')
    if errors:
        rows.extend(["","Excluded recordings",""]+[f"- {k} — {v}" for k,v in errors.items()])
    write_text(folder/"matches.md","\n".join(rows)+"\n")


def render(row):
    import imageio_ffmpeg
    from scripts.rl.export_team_video import export
    from frc_rebuilt.rl.auxiliary_memory import available_commit_mib
    run,out=Path(row["run"]),Path(row["out"])
    if movie(row):
        return movie(row)
    if not (out/"complete").exists():
        free=available_commit_mib()
        if free is not None and free<14720:
            raise RuntimeError("Wait for a free simulator slot before rendering")
        cmd=[sys.executable,"-B","-u","scripts/rl/render_team_record.py","--field-only",
             "--archive",row["archive"],"--out",str(out)]
        with (out/"render.log").open("ab") as log:
            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=1200,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    export(run,row["index"],out,"field")
    proof=load(out/"verification-field.json")
    if (proof["sha256"]!=row["sha256"] or proof["team_score"]!=row["score"]
            or proof["verified_goal_events"]!=row["score"]):
        raise ValueError("Recording changed before export")
    file=out/proof["video"]
    check=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-xerror","-threads","2",
                          "-nostdin","-i",str(file),"-progress","pipe:1","-f","null","-"],
                         capture_output=True,check=True,timeout=180,text=True)
    stats=dict(line.split("=",1) for line in check.stdout.splitlines() if "=" in line)
    n = frame_count(row.get("pause_ticks",0))
    if (int(stats["frame"])!=n or int(stats["out_time_us"])!=n*1_000_000//HZ
            or proof["frames"]!=n or proof["seconds"]!=n//HZ):
        raise RuntimeError("Incomplete video")
    publish(out/"ready.json",dict(score=row["score"],sha256=row["sha256"],file=file.name,
                                  size=file.stat().st_size,frames=n,seconds=n//HZ))
    return file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True,type=Path)
    p.add_argument("--render-best",action="store_true")
    p.add_argument("--match",help="Single match, e.g. ferry-25")
    p.add_argument("--queue",action="store_true",help="Let the night supervisor render at a block boundary")
    args=p.parse_args()
    cfg=load(args.config)
    runs={k:Path(v) for k,v in cfg["runs"].items()}
    out=args.config.parent/"highlights"
    records,errors=catalogue(runs,out)
    if args.render_best or args.match or args.queue:
        row=next((r for r in records if not args.match or
                  args.match==f"{r['branch']}-{r['index']}"),None)
        if not row:
            p.error("No verified recording matched")
        if args.queue and not movie(row):
            (Path(row["out"])/"REQUEST").touch()
            print("Queued",row["out"])
        else:
            print(render(row))
    write_index(out,records,errors)
    print(len(records),"verified recordings",errors)


if __name__=="__main__":
    main()
