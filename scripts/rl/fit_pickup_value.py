"""Offline estimate of low pickup yield from recorded training windows.

A decision to leave censors future pickup observations. Only fully observed
windows enter the fit, regardless of whether the robot later scored.
"""
from __future__ import annotations

import argparse
from itertools import groupby
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frc_rebuilt.rl.pickup_history import pickup_features


def windows(rows, horizon=20):
    for phase, segment in groupby(rows, key=lambda r:r[1]):
        if phase != "collect":
            continue
        trip = list(segment)
        # The handoff state was observed before the first return command.
        after = trip[-1][0]+1
        if after < len(rows) and rows[after][1] == "return":
            trip.append(rows[after])
        loads = [r[4] for r in trip]
        first = next((j for j,v in enumerate(loads) if v > loads[0]), len(trip))
        examples = []
        for i in range(first, len(trip)-horizon, 5):
            if not loads[i]:
                continue
            x = pickup_features(loads[:i+1], trip[:i], trip[i][2], trip[i][3])
            gain = loads[i+horizon]-loads[i]
            examples.append((x,gain))
        # Limit the influence of long trapped episodes and adjacent windows.
        for x,gain in examples:
            yield x, gain, 1./np.sqrt(len(examples))


def training_data(root):
    train, held = [], []
    goals, seconds = 0.,0.
    sources = []
    for path in sorted(root.glob("????_train.json")):
        if not path.stem[:4].isdigit() or int(path.stem[:4]) > 44:
            continue
        doc = json.loads(path.read_text(encoding="utf8"))
        rec = doc["summary"]
        if rec["kind"] != "train" or rec["label"] != path.stem:
            raise ValueError(path)
        if rec["assisted"]:
            continue
        group = train if int(path.stem[:4]) <= 39 else held
        if group is train:
            sources.append(path.stem)
        for ep, rows in zip(doc["episodes"],doc["paths"],strict=True):
            if group is train and rec["stage"] == "match":
                goals += ep["verified"]
                seconds += ep["duration"]
            group.extend(windows(rows))
    if not seconds or not train or not held:
        raise ValueError("Insufficient training or held-out data")
    return train,held,goals/seconds,sources


def fit(root):
    torch.set_num_threads(2)
    train,held,rate,sources = training_data(root)
    def pack(examples):
        x,g,w = zip(*examples)
        y = (np.array(g) < 2.*rate).astype(np.float64)
        return tuple(torch.as_tensor(np.asarray(a),dtype=torch.float64) for a in (x,y,w))
    x,y,w = pack(train)
    model = nn.Linear(x.shape[1],1,dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(),max_iter=150,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        pred = model(x).squeeze(1)
        loss = nn.functional.binary_cross_entropy_with_logits(pred,y,weight=w,reduction="sum")/w.sum()
        loss = loss + .0005*model.weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        prior = (w*y).sum()/w.sum()
        def report(examples):
            xx,yy,ww = pack(examples)
            prob = model(xx).squeeze(1).sigmoid()
            return dict(n=len(examples), low_yield=int(yy.sum()),
                        brier=float((prob-yy).square().mean()),
                        constant_brier=float((prior-yy).square().mean()))
        info = dict(goal_rate=rate, train=report(train), held=report(held),
                    sources=sources, held_batches="0040-0044_train", horizon_ticks=20,
                    weight=model.weight.tolist(), bias=model.bias.tolist())
    return model.float().state_dict(),info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    state,report = fit(args.root)
    with args.output.open("xb") as stream:
        torch.save(state,stream)
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(report)
