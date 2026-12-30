"""Offline, training-only behavior cloning for the neural return actor.

Query the hybrid steering core at states actually reached by the learner.
Teacher internals never enter the student observation. This is a command
comparison, not an estimate of the number of physical returns or goals.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch

from scripts.rl.fit_return_drive import network, coverage, rollout_check, archived, trips
from scripts.rl.return_pilot import ReturnTrip
from scripts.rl.return_score import features
from frc_rebuilt.rl.return_ppo import ReturnPolicy

TRAIN = (43,44,49,50,51,52)
DEV = (53,54)
HELD = (55,56)


def recorded_returns(root, indices):
    """Only committed training batches, partitioned by whole episode seeds."""
    allowed = {f"{i:04d}_train" for i in indices}
    if not set(indices).issubset(TRAIN+DEV+HELD):
        raise ValueError("Unknown training split")
    found = set()
    for line in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines():
        meta = json.loads(line)
        label = meta["label"]
        if label not in allowed:
            continue
        if label in found or meta["kind"]!="train" or meta["assisted"] or meta["stage"]!="match":
            raise ValueError(label)
        doc = json.loads((root/(label+".json")).read_text(encoding="utf8"))
        if doc["summary"] != meta:
            raise ValueError("Mismatched "+label)
        found.add(label)
        for path, motion in zip(doc["paths"],doc["motion"],strict=True):
            if len(path)!=len(motion):
                raise ValueError("Misaligned motion")
            for phase, rows in groupby(path[:-1],key=lambda r:r[1]):
                if phase!="return":
                    continue
                segment = list(rows)
                # Only sensor readings and the measured handoff position go
                # to the student. No decisions, lane, reward or future pose.
                handoff_x = segment[0][2]/8.
                inputs = [[r[2]/8.,r[3]/8.,*motion[r[0]],r[4]/64.,handoff_x]
                          for r in segment]
                obs = np.asarray(inputs,dtype=np.float32)
                if obs.shape!=(len(segment),9) or not np.isfinite(obs).all():
                    raise ValueError("Bad observation")
                yield meta["seed"], obs
    if found!=allowed:
        raise ValueError("Missing committed training batches")


@torch.no_grad()
def label_trip(obs, navigator):
    """Reconstruct nominal drive + frozen navigator, never use a live simulator."""
    teacher=ReturnTrip(0.,float(obs[0,8])*8,(),())
    targets, nav = [], []
    for i,row in enumerate(obs):
        s=np.asarray([*row[:7],0.,row[7]*8],dtype=np.float32)
        x,y = s[:2]*8
        if y > -2.7 and (abs(teacher.lane-x)>.48 or y > -1.48):
            teacher.committed=False
        command=teacher.drive(s)
        targets.append(command[:3])
        nav.append(features(teacher,s,command,i/10))
    targets=np.asarray(targets)
    mask=np.any(targets!=0,axis=1)
    delta,_=navigator(torch.from_numpy(np.asarray(nav)))
    targets[mask]+=.15*delta.tanh().numpy()[mask]
    return np.clip(targets,-1.,1.)


def pack(root,indices,nav):
    records=list(recorded_returns(root,indices))
    x,y,w=[],[],[]
    for _,obs in records:
        x.append(obs)
        y.append(label_trip(obs,nav))
        # Equal mass per return, including unsuccessful ones. Do not let
        # thousands of repeated jam frames dominate moving approaches.
        w.append(np.full(len(obs),1./len(obs)))
    return (torch.tensor(np.concatenate(x)),torch.tensor(np.concatenate(y)),
            torch.tensor(np.concatenate(w),dtype=torch.float32),sorted({s for s,_ in records}))


@torch.no_grad()
def errors(net,batch):
    x,y,w,_=batch
    err=(net(x).tanh()-y).abs()
    axis=(w[:,None]*err).sum(0)/w.sum()
    return dict(mae=float(axis.mean()),axes=axis.tolist(),frames=len(x),trips=round(float(w.sum())))


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def fit(root,seed=8791):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng=np.random.default_rng(seed)
    audit=root.with_name(root.name+"-audit")
    original=audit/"return_drive_v1.pt"
    navpath=Path(json.loads((root/"config.json").read_text())["navigator"])
    nav=ReturnPolicy()
    nav.load_state_dict(load(navpath)["model"],strict=True)
    nav.eval().requires_grad_(False)
    train=pack(root,TRAIN,nav)
    dev=pack(root,DEV,nav)
    held=pack(root,HELD,nav)
    splits=[set(b[-1]) for b in (train,dev,held)]
    if sum(map(len,splits))!=len(set.union(*splits)):
        raise ValueError("Overlapping training and check seeds")
    teacher=network()
    teacher.load_state_dict(load(original),strict=True)
    student=copy.deepcopy(teacher)
    teacher.eval().requires_grad_(False)
    x,y,w,_=train
    # Broader velocity and orientation coverage guards against forgetting.
    # On these perturbed observations, retain the initial network's commands.
    anchors=torch.from_numpy(coverage(8192,rng)[0])
    baseline=teacher(anchors).tanh()
    opt=torch.optim.Adam(student.parameters(),lr=.0003)
    trace=[errors(student,dev)["mae"]]
    best,best_step,stale=copy.deepcopy(student.state_dict()),0,0
    weights=w/w.sum()
    for step in range(1,2401):
        ids=torch.multinomial(weights,256,replacement=True)
        mix=torch.randint(len(anchors),(256,))
        loss=(student(x[ids]).tanh()-y[ids]).square().mean()
        loss=loss+.75*(student(anchors[mix]).tanh()-baseline[mix]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(),.5,error_if_nonfinite=True)
        opt.step()
        if step%40==0:
            error=errors(student,dev)["mae"]
            if error < trace[best_step//40]-.0001:
                best,best_step,stale=copy.deepcopy(student.state_dict()),step,0
            else:
                stale+=1
            trace.append(error)
            if stale>=4:
                break
    student.load_state_dict(best)
    # Original hybrid check: compare actual XY actions, with the historical
    # approximation to missing heading. Never treat this as yaw evidence.
    archive=[data for name,data in trips(root) if 37<=int(name[:4])<=39]
    vx,vy,_=archived(archive,np.random.default_rng(641))
    def results(net):
        with torch.no_grad():
            xy=net(torch.from_numpy(vx)).tanh().numpy()[:,:2]
        return dict(train=errors(net,train),dev=errors(net,dev),held=errors(net,held),
                    archive_xy=np.abs(xy-vy[:,:2]).mean(0).tolist(),
                    slew=rollout_check(net,np.random.default_rng(1351)))
    before,after=results(teacher),results(student)
    # Stage only a converged improvement with no decline in the old
    # kinematic smoke test and at most .005 added error on observed XY.
    ready=(stale>=4 and best_step>0 and after["held"]["mae"]<before["held"]["mae"]
           and np.mean(after["archive_xy"])<=np.mean(before["archive_xy"])+.005
           and after["slew"]["crossed_in_corridor_and_settled"]>=
               before["slew"]["crossed_in_corridor_and_settled"])
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    info=dict(seed=seed,train_seeds=train[-1],dev_seeds=dev[-1],check_seeds=held[-1],
              student_inputs=9,source_sha256=digest(original),navigator_sha256=digest(navpath),
              best_step=best_step,steps=step,dev_mae_every_40_steps=trace,
              before=before,after=after,ready=bool(ready),
              limitations="Offline teacher core only. Missing recorded wheel height, camera residual and live contact response. No evaluation rollouts used.")
    return student.state_dict(),info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    report=args.out.with_suffix(".json")
    if args.out.exists() or report.exists():
        raise FileExistsError(args.out)
    state,info=fit(args.root)
    data=json.dumps(info,indent=2,allow_nan=False)
    with args.out.open("xb") as f:
        torch.save(state,f)
    with report.open("x",encoding="utf8") as f:
        f.write(data)
    print(data)
