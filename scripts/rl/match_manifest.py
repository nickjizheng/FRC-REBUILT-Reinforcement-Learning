"""Read-only source checks and isolated split plan for the overnight diagnostics."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

SOURCES = {
    "0068_train":"943be3e2259fe5700d5b8afa0bc21a62932647f693b74f9700f8abf3f494d66a",
    "0080_train":"470f6aa75929ee16264121516cfe2fe5a8dde9d72d11169a09bfa252d1ffbac7",
    "0087_train":"9391c035de1148f0122a159a396fb739405692f58a0f814ea222067b92f90304",
}
DEPENDENCIES={
    'collector':'976e67013c5d734f094b8bef8cd90798e02fd6e9f6b283f3be9a2389599f5520',
    'navigator':'215835ff2184441dd9920b9da7188adbde09a570ff05a204752b573549a7e1ee',
}
ROOT=Path(__file__).resolve().parents[2]
# A diagnostic-only namespace. Neither teacher collection nor promotion can use these seeds.
FIRST_SEED=827120100

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def check_digest(path,expected):
    if digest(path)!=expected:
        raise ValueError(f"Source digest mismatch: {path}")


def write_json(path, value):
    path=Path(path)
    tmp=path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value,allow_nan=False,separators=(",",":")),encoding="utf8")
    for i in range(6):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if i==5:
                raise
            time.sleep(.1)


def make_tasks():
    tasks=[]
    # Three sampled blocks for every deterministic block. Keep the first train/dev
    # pair adjacent to support early cross-checks. Rotate policy order between seeds.
    for i in range(16):
        seed=FIRST_SEED+i
        mode="mean" if i%4==3 else "sample"
        split="dev" if i%8 in (1,5,7) else "train"
        order=["0087_train","0068_train","0080_train"]
        j=i%3
        for src in order[j:]+order[:j]:
            tasks.append(dict(label=f"{i:02d}_{src[:4]}_{mode}",source=src,
                              sha256=SOURCES[src],seed=seed,split=split,
                              action_mode=mode,action_seed=seed+100000))
    return tasks


def validate_splits(tasks,exclude):
    by_seed={}
    labels=set()
    for t in tasks:
        s=t['seed']
        key=(t['split'],t['action_mode'])
        if (t['label'] in labels or s in exclude or by_seed.setdefault(s,key)!=key
                or t['sha256']!=SOURCES[t['source']]):
            raise ValueError("Repeated task, overlapping key or incompatible source")
        labels.add(t['label'])


def build_manifest(run:Path, end_epoch:int):
    source=json.loads((run/'config.json').read_text())
    deps={k:source[k] for k in DEPENDENCIES}
    for k,path in deps.items():
        check_digest(path,DEPENDENCIES[k])
    for src,h in SOURCES.items():
        check_digest(run/(src+'.pt'),h)
    hist=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
    if hist[-1]['label']!='0087_train' or (run/'STOP').is_file() is False:
        raise ValueError("Expected paused run through 0087")
    old={r["seed"] for r in hist}
    for f in run.glob('stalled_*.json'):
        old.add(json.loads(f.read_text())['seed'])
    for f in run.glob('worker_*.log'):
        text=f.read_text(encoding="utf8",errors="replace")
        old.update(map(int,re.findall(r'^BATCH_START\s+\S+\s+\S+\s+(\d+)',text,re.M)))
    for f in run.with_name(run.name+'-audit').glob('historical_eval*/*.json'):
        old.update(map(int,re.findall(r'"seed"\s*:\s*(\d+)',f.read_text(encoding='utf8',errors='ignore'))))
    tasks=make_tasks()
    validate_splits(tasks,old)
    return dict(version=1,source_run=str(run),created=time.time(),end_epoch=end_epoch,
                original_last=hist[-1]['label'],original_updates=hist[-1]['updates'],
                training=False,source_hashes=SOURCES,dependencies=deps,dependency_hashes=DEPENDENCIES,
                template=digest(ROOT/'assets/rl/env_template_contact.usd'),num_envs=2,
                physics_threads=4,dispatcher=True,excluded_seed_count=len(old),tasks=tasks)


def classify_attempt(log,err,success):
    if success:return 'completed'
    if any(x in err for x in ('BlackRGBFrameError','CameraFrameError','EmptyDepthFrameError',
                              'Stale cameras','Empty surround observation')):
        return 'sensor_fault'
    if 'Traceback (most recent call last)' in err:return 'exception'
    if 'physics_context.py", line 565 in _step' in err:return 'physics_stall'
    if 'simulation_context.py", line 710 in step' in err:return 'render_stall'
    return 'interrupted'


def choose_task(tasks,done,counts):
    return next((t for t in tasks if t['label'] not in done and counts.get(t['label'],0)<2),None)


def allowed_start(out,now,end):
    return now+720<end and not (out/'STOP').exists()


def verify_result(data,job):
    if any(data.get(k)!=v for k,v in job.items()) or len(data["episodes"])!=2:
        raise ValueError("Wrong source or incomplete field pair")
    for i,ep in enumerate(data["episodes"]):
        path=ep["path"]
        rows=ep["decisions"]
        if (ep['slot']!=i or ep['layout']!=('official','random')[i] or ep['reason']!='horizon'
                or len(path)!=1600 or any(p[0]!=k for k,p in enumerate(path))
                or ep['verified']>min(ep['blue'],ep['shots']) or ep['verified']<0
                or ep['components']['goals']!=10*ep['verified']
                or path[-1][6]!=ep['verified'] or path[-1][5]!=ep['shots']
                or not rows or len(rows)!=ep['samples']):
            raise ValueError("Unhealthy, incomplete or inconsistent score history")
        t=0
        for row in rows:
            if (row["tick"]!=t or row["dt"]<0 or len(row['state'])!=32 or len(row['public'])!=30
                    or row["public"][27:29]!=[0,0]
                    or not all(math.isfinite(v) for v in (row["value"],row["logp"],row["reward"],
                                                        *row["state"],*row["public"]))):
                raise ValueError("Inconsistent decision tape")
            t+=row["dt"]
        if t!=1599:
            raise ValueError("Partial decision tape")
