"""Bounded local-only diagnostic queue. Never points an Isaac worker at a training run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rl import match_manifest as mf
from scripts.rl.overnight_watch import Heartbeat, exclusive, state
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib

WORKER=ROOT/"scripts/rl/match_diagnostic.py"


def owns(cmd,out):
    try:
        i=2 if cmd[1]=='-u' else 1
        return ((ROOT/cmd[i]).resolve()==WORKER.resolve() and cmd[i+1]=="--out"
                and Path(cmd[i+2]).resolve()==out.resolve())
    except (IndexError,TypeError,ValueError,OSError):
        return False


def other_jobs():
    blocked={'overnight.py','overnight_watch.py','match_diagnostic.py','historical_eval.py',
             'train_recovery.py','train_spatial.py','collection_round.py','return_pilot.py',
             'return_score.py','validate_loaded_return.py'}
    return [p.pid for p in psutil.process_iter(['name','cmdline'])
            if (p.info['name'] or '').lower().startswith('python')
            and any(Path(arg).name.lower() in blocked for arg in (p.info['cmdline'] or [])[1:4])]


def stop_own(proc,out):
    if proc.poll() is not None:
        return
    try:
        if not owns(proc.cmdline(),out):
            raise RuntimeError("Unrecognized worker. Refusing to terminate.")
        targets=[]
        for p in [*proc.children(recursive=True),proc]:
            try:
                if p.is_running() and owns(p.cmdline(),out):
                    p.terminate()
                    targets.append(p)
            except psutil.NoSuchProcess:
                pass
        if psutil.wait_procs(targets,timeout=15)[1]:
            raise RuntimeError("Could not confirm diagnostic worker exit")
    except psutil.NoSuchProcess:
        return


def record(out,name,data):
    with (out/name).open('a',encoding='utf8') as f:
        f.write(json.dumps(data,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())


def initialize(out,source,end):
    if out.resolve()==source.resolve() or any(out.iterdir()):
        raise ValueError("Use a new empty workspace")
    m=mf.build_manifest(source,end)
    if end<=time.time()+720 or end>time.time()+12*3600:
        raise ValueError("Invalid time budget")
    for d in ('attempts','results','tmp','probe'):
        (out/d).mkdir()
    (out/'USE_PHYSX_DISPATCHER').touch()
    mf.write_json(out/'cycle_plan.json',dict(challenger='neural_return_v5',physics_threads=4,end_epoch=end))
    mf.write_json(out/'manifest.json',m)
    print('Manifest ready',len(m['tasks']),'paired tasks, deadline',m['end_epoch'])


def probe_file(out,label):
    if label=='probe':return out/'probe'/'summary.json'
    if label=='probe_v7':return out/'probe'/'summary_v7.json'
    return None


def commit(out,m,task,number):
    folder=out/'attempts'/f"{number:03d}"
    dest=probe_file(out,task['label'])
    if dest is not None:
        from scripts.rl.drive_probe import V6,V7,fixtures
        f=folder/'summary.json'
        if not f.is_file():
            return None
        summary=json.loads(f.read_text())
        if (summary.get('template_sha256')!=(V7 if task['label']=='probe_v7' else V6)
                or len(summary.get('cases',()))!=len(fixtures()) or dest.exists()):
            raise ValueError("Invalid, incomplete or duplicate motion probe")
        mf.write_json(dest,dict(attempt=number,summary=summary))
        return dict(probe=number)
    f=folder/'pair.json'
    motion=folder/'motion.npz'
    if not f.is_file() or not motion.is_file():
        return None
    data=json.loads(f.read_text())
    mf.verify_result(data,task)
    if data["attempt"]!=number or data["training"] or data['contract']['template']!=m["template"]:
        raise ValueError("Diagnostic manifest mismatch")
    stem=out/'results'/task["label"]
    if stem.with_suffix('.json').exists():
        raise ValueError("Duplicate completed pair")
    # Publish the validated result last. Keep the attempt immutable.
    data['motion_sha256']=mf.digest(motion)
    data['code']=json.loads((out/f"source_{number:03d}.json").read_text())
    shutil.copyfile(motion,stem.with_suffix('.npz.tmp'))
    stem.with_suffix('.npz.tmp').replace(stem.with_suffix('.npz'))
    mf.write_json(stem.with_suffix('.json'),data)
    return dict(verified=[e['verified'] for e in data['episodes']],
                shots=[e['shots'] for e in data['episodes']],seconds=data["stats"]["seconds"])


def attempt(out,m,task,n):
    log=out/f'worker_{n:03d}.log'
    err=log.with_suffix('.err')
    env=dict(os.environ, PYTHONPATH=".;tools;src",PYTHONUNBUFFERED="1",PYTHONUTF8="1",FRC_FIELD="official",
             OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",TEMP=str(out/'tmp'),TMP=str(out/'tmp'))
    stamp=time.time()
    source=['scripts/rl/overnight.py','scripts/rl/match_diagnostic.py','scripts/rl/match_manifest.py',
            'src/frc_rebuilt/rl/vec_env.py','src/frc_rebuilt/rl/unified_model.py',
            'src/frc_rebuilt/rl/unified_ppo.py','src/frc_rebuilt/rl/score_ppo.py',
            'scripts/rl/drive_probe.py' if probe_file(out,task['label']) else 'scripts/rl/match_motion_audit.py']
    mf.write_json(out/f"source_{n:03d}.json",{f:mf.digest(ROOT/f) for f in source})
    cmd=[sys.executable,'-u',str(WORKER),'--out',str(out),'--attempt',str(n),'--task',task['label']]
    with log.open('xb') as stdout,err.open('xb') as stderr:
        p=psutil.Popen(cmd,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,stdin=subprocess.DEVNULL,
                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    info=dict(attempt=n,pid=p.pid,log=log.name,err=err.name,label=task['label'])
    state(out,"started",**info)
    beat=Heartbeat(log,time.monotonic())
    reason=None
    previous=''
    mark=None
    while p.poll() is None:
        now=time.monotonic()
        beat.poll(now)
        if probe_file(out,task['label']):
            signals=[line for line in log.read_text(encoding='utf8',errors='replace').splitlines()
                     if line.startswith('PROBE_TICK')]
            if signals and signals[-1]!=previous:
                previous=signals[-1]
                beat.saved(now)
                beat.message=previous
        free=available_commit_mib()
        if (out/'STOP').exists() and mark is None:
            mark=now
        if time.time()>=m["end_epoch"]-60:
            reason='deadline'
        elif mark is not None and now-mark>30:
            reason='stopped'
        elif free is not None and free<1400:
            reason='memory'
        elif beat.expired(now) or now-beat.last>210:
            reason='idle'
        elif time.time()-stamp>1300:
            reason='overrun'
        if reason:
            stop_own(p,out)
            break
        state(out,'running',last=beat.message,idle_s=round(now-beat.last),
              commit_free_mib=free,stop_requested=mark is not None,**info)
        time.sleep(4)
    code=p.poll()
    summary=None
    try:
        summary=commit(out,m,task,n)
    except (ValueError,TypeError,KeyError,OSError) as e:
        reason=f"validation: {e}"
    tail=err.read_text(encoding='utf8',errors='replace')[-75000:]
    outcome=mf.classify_attempt('',tail,summary is not None)
    entry=dict(attempt=n,label=task["label"],start=stamp,end=time.time(),outcome=outcome,
               reason=reason,code=code,result=summary,last=beat.message)
    record(out,'attempts.jsonl',entry)
    print('ATTEMPT_DONE',json.dumps(entry),flush=True)
    return outcome


def supervise(out):
    m=json.loads((out/'manifest.json').read_text())
    if m['source_run']==str(out) or m["training"] or m['tasks']!=mf.make_tasks():
        raise ValueError("Unrecognized diagnostic job")
    if not (Path(m["source_run"])/'STOP').is_file():
        raise RuntimeError("Paused training run not isolated")
    n=max([int(f.stem[7:]) for f in out.glob("worker_*.log")]+[0])
    counts={}
    if (out/'attempts.jsonl').is_file():
        for raw in (out/'attempts.jsonl').read_text().splitlines():
            j=json.loads(raw)
            counts[j['label']]=counts.get(j['label'],0)+1
    consecutive=0
    while mf.allowed_start(out,time.time(),m['end_epoch']):
        if other_jobs():
            state(out,"attention",reason="competing worker",attempt=n)
            return
        done={f.stem for f in (out/"results").glob("*.json")}
        probes=['probe','probe_v7']
        for label in probes:
            if probe_file(out,label).exists():done.add(label)
        task=mf.choose_task([*(dict(label=k) for k in probes),*m['tasks']],done,counts)
        if not task:
            state(out,'queue_closed',attempt=n,completed=len(done),skipped=len(m['tasks'])+len(probes)-len(done))
            return
        if consecutive>=4:
            state(out,'attention',attempt=n,reason='four consecutive failures')
            return
        free=available_commit_mib()
        if ((free is not None and free<14500) or shutil.disk_usage(out).free<8*1024**3
                or shutil.disk_usage(ROOT).free<2*1024**3):
            state(out,'waiting_memory_or_disk',attempt=n,commit_free_mib=free)
            time.sleep(20)
            continue
        n+=1
        outcome=attempt(out,m,task,n)
        counts[task['label']]=counts.get(task['label'],0)+1
        consecutive=0 if outcome=='completed' else consecutive+1
        time.sleep(3)
    state(out,'stopped' if (out/'STOP').exists() else 'budget_closed',attempt=n)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--init-source',type=Path)
    parser.add_argument('--end',type=int)
    args=parser.parse_args()
    directory=args.out.resolve()
    if args.init_source:
        initialize(directory,args.init_source.resolve(),args.end)
    else:
        with exclusive(directory):
            supervise(directory)
