"""Local two-run supervisor. Let active matches finish and reuse free slots for replays."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib
from scripts.rl.team_highlights import catalogue, load, movie, publish, queued, render, write_index, write_text
from scripts.rl.watch_team_physics import digest, is_target, resume_index
from scripts.rl import team_hang


def log(*args):
    print(datetime.now().isoformat(timespec="seconds"),*args,flush=True)


def checkpoint(run):
    files=sorted(run.glob("[0-9][0-9][0-9][0-9]_team.pt"))
    if not files or digest(files[-1])!=digest(run/"latest_team.pt"):
        raise ValueError("Latest checkpoint differs from the numbered archive")
    index=int(files[-1].name[:4])
    record=load(run/f"{index:04}_result.json")
    if (record["index"]!=index or record["elapsed_s"]!=159.9 or
            (run/f"{index+1:04}_result.json").exists()):
        raise ValueError("Incomplete or inconsistent checkpoint publication")
    return index+1


def continuation(run,err,attempts):
    if (run/"STOP").exists():
        return None,"STOP"
    n=checkpoint(run)
    marker=run/"complete.json"
    if marker.exists():
        if load(marker)["episodes"]!=n:
            raise ValueError("Completion marker differs from checkpoint")
        return n,"continue"
    if (attempts.get(str(n),0)<2 and (
            resume_index(run,err,allow_memory_stop=True,allow_depth_retry=True)==n
            or team_hang.retriable(run,err,n))):
        return n,"retry"
    return None,"inspect "+err.name


def next_worker(ready,jobs):
    """Prefer the older progress file so a single free slot serves both runs."""
    return max(ready,key=lambda name:jobs[name]["age_s"])


def reserve_auto(base, state, alive, ready, now):
    """Borrow one slot only at the requested completed block."""
    out = base/"auto_consistency"
    ids = [pid for pid,cmd in alive if any(Path(a).name=="optimize_auto.py" for a in cmd)
           and "--out" in cmd and cmd.index("--out")+1<len(cmd)
           and Path(cmd[cmd.index("--out")+1]).resolve()==out.resolve()]
    state["auto_pids"] = ids
    state["auto_pending"] = False
    marker = base/"auto_slot.json"
    name = state.get("auto_branch","credit")
    if not ids:
        if not marker.is_file() or (out/"complete.json").exists() or (out/"STOP").exists():
            return False
        cfg = load(marker)
        name = cfg.get("branch","credit")
        state["auto_branch"] = name
        if now >= cfg["until"] or state.get("auto_attempts",0) >= cfg["attempts"]:
            return False
        state["auto_pending"] = True
        if ready.get(name) != (cfg["first"], "continue"):
            return False
    ready.pop(name,None)
    return True


def launch_auto(base, state, deadline):
    out = base/"auto_consistency"
    cfg = load(base/"auto_slot.json")
    run = base/state["auto_branch"]
    end = min(deadline, cfg["until"])
    if (time.time() >= end or (base/"STOP").exists() or (out/"STOP").exists()
            or (run/"STOP").exists() or checkpoint(run) != cfg["first"]):
        return
    out.mkdir(exist_ok=True)
    state["auto_attempts"] = state.get("auto_attempts",0)+1
    with (out/"search.log").open("ab") as log_out, (out/"search.err").open("ab") as err:
        proc=subprocess.Popen([sys.executable,"-B","-u","scripts/rl/optimize_auto.py",
                               "--out",str(out),"--until",str(end)],cwd=ROOT,env=local_env(out),
                               stdout=log_out,stderr=err,stdin=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    log("AUTO search until",end,"pid",proc.pid)
    state["auto_pids"]=[proc.pid]


def opening_due(runs, ready):
    """Prioritize the first match of a newly staged opening over a replay.

    Only applies at the verified checkpoint boundary. A STOP or an unknown
    failure cannot reserve an idle slot indefinitely.
    """
    for name, (index, _) in ready.items():
        for filename in ("team_opening.json", "team_opening_203.json"):
            profile = runs[name] / filename
            if profile.is_file() and load(profile)["first_index"] == index:
                return name
    return None


def boundary(n):
    # Each block ends with two frozen evaluations using the scheduled layouts.
    return 3+8*((n-3)//8+1)


def processes():
    found=[]
    for p in psutil.process_iter(["name","cmdline","pid"]):
        cmd=p.info.get("cmdline") or []
        if (p.info.get("name") or "").lower() in ("python.exe","pythonw.exe") and cmd:
            found.append((p.pid,cmd))
    return found


def watch_active(cmd,run):
    return ("--run" in cmd and any("watch_team_physics.py" in x for x in cmd)
            and Path(cmd[cmd.index("--run")+1]).resolve()==run)


def local_env(base):
    env=os.environ.copy()
    (base/"tmp").mkdir(exist_ok=True)
    env.update(PYTHONPATH=".;tools;src",PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2",OMNI_KIT_ACCEPT_EULA="YES",FRC_FIELD="official",
               TEMP=str(base/"tmp"),TMP=str(base/"tmp"))
    return env


def launch(cfg,base,run,name,n,deadline,reason):
    if (base/"STOP").exists() or (run/"STOP").exists() or time.time()>=deadline:
        return None
    if any(is_target(cmd,run) or watch_active(cmd,run) for _,cmd in processes()):
        return None
    if checkpoint(run)!=n:
        raise ValueError("Checkpoint changed while waiting")
    archive=run.with_name(run.name+"-audit")/"full_physics"
    archive.mkdir(parents=True,exist_ok=True)
    prefix=f"night_{n:04}_{datetime.now():%m%d_%H%M%S}"
    command=[sys.executable,"-B","-u","scripts/rl/train_team.py","--source",cfg["source"],
             "--out",str(run),"--robots","3","--episodes",str(boundary(n)),
             "--finish-at",str(deadline)]
    if name=="ferry":
        command.extend(["--receive-v2","--init-from",cfg["parent"]])
    marker=run/"complete.json"
    moved=base/(name+"_"+prefix+"_complete.json")
    if marker.exists():
        marker.rename(moved)
    try:
        with (run/(prefix+".err")).open("xb") as err,(run/(prefix+".log")).open("xb") as out:
            child=subprocess.Popen(command,cwd=ROOT,env=local_env(base),stdout=out,stderr=err,
                                   stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:
        if moved.exists() and not marker.exists():
            moved.rename(marker)
        raise
    log(reason,name,n,"until",boundary(n),"pid",child.pid,prefix)
    return prefix+".err"


def training_info(run):
    result=load(run/"progress.json")
    return dict(index=result["index"],seconds=result["elapsed_s"],score=result["team_score"],
                age_s=round(time.time()-(run/"progress.json").stat().st_mtime))


def check_sources(cfg,runs):
    for name,run in runs.items():
        contract=load(run/"team_config.json")
        if (Path(cfg["source"]).resolve()!=Path(contract["source"]).resolve() or
                digest(Path(cfg["source"])).hex()!=contract["weights"][0] or
                contract["robots"]!=3 or bool(contract.get("receive_v2"))!=(name=="ferry")):
            raise ValueError("Incorrect run lineage")
        if name=="ferry" and digest(Path(cfg["parent"])).hex()!=contract["parent_sha256"]:
            raise ValueError("Unexpected ferry parent")


def update_report(base, deadline=None):
    # A bad receipt or a locked report must never block another training game.
    try:
        from scripts.rl.team_morning_report import report
        write_text(base/"morning.md", report(base))
        if (base/"credit"/"team_collection.json").is_file():
            from scripts.rl.team_collection_report import report as collection_report
            write_text(base/"collection.md", collection_report(base))
        if deadline is not None and time.time()>=deadline:
            write_text(base/"at_deadline.md", report(base,cutoff=deadline))
    except Exception:
        log("Could not refresh morning report")
        traceback.print_exc()


def supervise(config,once=False):
    base=config.parent
    cfg=load(config)
    runs={k:Path(v).resolve() for k,v in cfg["runs"].items()}
    deadline=datetime.fromisoformat(cfg["until"]).timestamp()
    check_sources(cfg,runs)
    file=base/"status.json"
    state=load(file) if file.exists() else dict(errors=cfg["initial_error"].copy(),
           retries={name:{} for name in runs},video_attempts={},jobs={})
    state.update(until=cfg["until"],pid=os.getpid(),phase="watching")
    folder=base/"highlights"
    os.environ.update(local_env(base))
    log("Monitoring",runs,cfg["until"])
    def save():
        state.update(updated=datetime.now().isoformat(timespec="seconds"))
        if not once:
            try:
                publish(file,state)
            except PermissionError as exc:
                log("Status locked, will republish next cycle",exc)
    start_after=0
    signature=None
    records=[]
    failed={}
    while not (base/"STOP").exists():
        now=time.time()
        alive=processes()
        live={}
        ready={}
        for name,run in runs.items():
            ids=[pid for pid,cmd in alive if is_target(cmd,run) or watch_active(cmd,run)]
            live[name]=bool(ids)
            try:
                job=dict(pids=ids,**training_info(run))
                if ids:
                    job["state"]="running" if job["age_s"]<180 else "check progress"
                    if (not once and job["age_s"]>=360 and now<deadline
                            and state["retries"][name].get(str(job["index"]),0)<2
                            and not (base/"STOP").exists() and not (run/"STOP").exists()
                            and checkpoint(run)==job["index"]):
                        err=run/state["errors"][name]
                        if team_hang.recover(run,err,job["index"],ids):
                            job["state"]="confirmed blocked physics step"
                            log("Recovered frozen physics worker",name,job["index"],err.name)
                elif now>=deadline:
                    job["state"]="deadline"
                else:
                    err=run/state["errors"][name]
                    n,reason=continuation(run,err,state["retries"][name])
                    job["state"]=reason
                    if n is not None:
                        ready[name]=(n,reason)
            except Exception as exc:
                job=dict(pids=ids,state=f"inspect {exc}")
            state["jobs"][name]=job
        latest=tuple((name,len(list(run.glob("????_team.pt")))) for name,run in runs.items())
        if signature!=latest:
            try:
                records,failed=catalogue(runs,folder)
                write_index(folder,records,failed)
                if not once:
                    update_report(base,deadline)
                signature=latest
            except OSError as exc:
                log("Recording index temporarily unavailable",exc)
            state["recordings"]=len(records)
            state["invalid"]=failed
            state["top"]=[(r["branch"],r["index"],r["score"]) for r in records[:5]]
        if not once and now>=deadline and not (base/"at_deadline.md").is_file():
            update_report(base,deadline)
        free=available_commit_mib()
        state["free_commit_mib"]=free
        reserved = reserve_auto(base,state,alive,ready,now)
        if reserved:
            state["jobs"][state["auto_branch"]]["state"]="AUTO search"
        final=now>=deadline and not any(live.values()) and not reserved
        available=[r for r in records if state["video_attempts"].get(r["sha256"],0)<2 or movie(r)]
        pending=None if reserved or state["auto_pending"] else queued(available,final=final)
        state["next_video"]=str(pending["out"]) if pending else None
        state["phase"]="watching"
        save()
        if once:
            print(state)
            return
        if final and not pending:
            break
        # There are only two safe slots on this laptop. No interruption of
        # any active worker, including an older watcher that may still retry.
        free_slot=(not all(live.values()) and now>=start_after and (free is None or free>=14720)
                   and shutil.disk_usage(base).free>8*1024**3
                   and not any(any(a.endswith("render_team_record.py") for a in cmd) for _,cmd in alive))
        first_opening = opening_due(runs, ready)
        if free_slot and pending and first_opening is None and (any(live.values()) or final or not ready):
            key=pending["sha256"]
            state["phase"]="rendering"
            state["video_attempts"][key]=state["video_attempts"].get(key,0)+1
            save()
            try:
                log("Rendering",pending["out"])
                log("Verified video",render(pending))
                write_index(folder,records,failed)
                update_report(base,deadline)
            except Exception:
                traceback.print_exc()
                log("Video deferred",pending["out"])
            # Give the training worker its slot back after a single export.
            start_after=time.time()+5
            if not final and ready:
                time.sleep(6)
                free=available_commit_mib()
                free_slot=free is None or free>=14720
        if (free_slot and reserved and not state["auto_pids"] and not ready
                and any(live.values()) and not live.get(state["auto_branch"]) and now < deadline):
            try:
                launch_auto(base,state,deadline)
            except (OSError,ValueError,KeyError):
                log("AUTO launch deferred")
                traceback.print_exc()
            start_after=time.time()+55
            save()
        if free_slot and ready:
            name=first_opening or next_worker(ready,state["jobs"])
            n,reason=ready[name]
            try:
                if name=="main" and "main_trials_from" in cfg and reason=="continue":
                    from scripts.rl.team_block import stage
                    decision=stage(base,runs[name],n,records,cfg["main_trials_from"])
                    if decision:
                        log("Next trial",decision["index"],decision["reason"],decision["profile"])
                err=launch(cfg,base,runs[name],name,n,deadline,reason)
            except (OSError,ValueError,KeyError) as exc:
                log("Launch deferred",name,exc)
                err=None
                start_after=time.time()+40
            if err:
                state["errors"][name]=err
                if reason=="retry":
                    tries=state["retries"][name]
                    tries[str(n)]=tries.get(str(n),0)+1
                start_after=time.time()+55
                save()
        if now>deadline+1800:
            log("Deadline exceeded, no additional launches")
            break
        time.sleep(12)
    state["phase"]="stopped" if (base/"STOP").exists() else "finished"
    save()
    log(state["phase"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    config=args.config.resolve()
    if args.check:
        supervise(config,True)
    else:
        import msvcrt
        with (config.parent/"night.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            # Keep the machine awake only for the life of this supervisor.
            # Leave display timeout, lid behavior and power plan unchanged.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            try:
                supervise(config)
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
