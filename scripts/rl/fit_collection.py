"""Learn when productive pickup trips finish, using only committed training data.

The first model estimates a per-decision departure probability from the
collection passes that actually delivered FUEL. The second forecasts poor
pickup yield over five *observed* seconds. We never pad a departure with
zero future pickups or use another field's outcome. Neither label is a
runtime condition. Both models remain trainable by PPO.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from frc_rebuilt.rl.pickup_history import pickup_features
from scripts.rl.fit_pickup_value import windows

HORIZON = 50


def opportunities(events, path):
    """Align exposures to a half-second grid ending at each actual handoff.

    Old drivers did not log every pickup offer. Earlier windows are
    reconstructed measurements of continuing to collect, not logged action
    probabilities. Only the endpoint and future labels see the outcome.
    """
    phases = [e for e in events if "phase" in e]
    start = collect = None
    for j, event in enumerate(phases):
        t = event["t"]
        if event["phase"] == "exit":
            start, collect = t, None
        elif event["phase"] == "collect":
            collect = t
        elif event["phase"] == "return":
            if start is None or collect is None or path[t][1] != "return":
                raise ValueError("Unmatched pickup handoff")
            end = next((e["t"] for e in phases[j+1:] if e["phase"] == "exit"), len(path)-1)
            # Scores per second over the entire trip downweight both tiny
            # deliveries and large hauls that took too long to get home.
            rate = (path[end][6]-path[t][6])*10/(end-start)
            rise = next((i for i in range(collect,t+1)
                         if path[i][4] > path[collect][4]), t)
            rows = []
            for i in reversed(range(t, rise-1, -5)):
                if not path[i][4]:
                    continue
                loads = [row[4] for row in path[collect:i+1]]
                features = pickup_features(loads, path[:i], *path[i][2:4])
                rows.append((*features, (i-collect)/150., i/1600.))
            if rows:
                yield rows, rate


def dataset(root):
    train, hold = [], []
    forecast, test_forecast = [], []
    sources, held = [], []
    scores = seconds = 0.
    for line in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines():
        rec = json.loads(line)
        if rec["kind"] != "train" or rec["assisted"]:
            continue
        label = rec["label"]
        index = int(label[:4])
        if label != f"{index:04d}_train" or not 13 <= index <= 56:
            continue
        valid = 37 <= index <= 39 or 53 <= index <= 56
        doc = json.loads((root/(label+".json")).read_text(encoding="utf8"))
        if rec != doc["summary"]:
            raise ValueError("Uncommitted or altered batch "+label)
        (held if valid else sources).append(label)
        for ep, path in zip(doc["episodes"], doc["paths"], strict=True):
            if not ep["verified"] == path[-1][6] <= ep["shots"] == path[-1][5]:
                raise ValueError("Bad score ledger "+label)
            if not valid:
                scores += ep["verified"]
                seconds += ep["duration"]
            (test_forecast if valid else forecast).extend(windows(path, HORIZON))
            (hold if valid else train).extend(opportunities(ep["events"],path))
    if not (train and hold and forecast and test_forecast and seconds):
        raise ValueError("Incomplete training archive")
    return train,hold,forecast,test_forecast,scores/seconds,sources,held


def logistic(rows, penalty):
    x,y,w = [torch.tensor(np.asarray(a),dtype=torch.float64) for a in zip(*rows)]
    model = nn.Linear(x.shape[1],1,dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(),max_iter=150,line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = model(x).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(z,y,weight=w,reduction="sum")/w.sum()
        loss = loss + penalty*model.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return model.float()


def exposure(trips):
    return [(x, int(j==len(rows)-1), rate) for rows,rate in trips if rate>0
            for j,x in enumerate(rows)]


def fit(root):
    train,hold,forecast,test,rate,sources,held = dataset(root)
    labels = lambda examples: [(x, int(gain < rate*HORIZON/10), w) for x,gain,w in examples]
    examples = exposure(train)
    timing = logistic(examples, .0001)
    yield_model = logistic(labels(forecast), .0005)

    @torch.no_grad()
    def assess(net, fit_rows, held_rows):
        x,y,w = [torch.tensor(np.asarray(a),dtype=torch.float32) for a in zip(*held_rows)]
        prior = sum(y*w for _,y,w in fit_rows)/sum(w for _,y,w in fit_rows)
        brier = lambda p: float(((p-y).square()*w).sum()/w.sum())
        return dict(training=len(fit_rows), holdout=len(held_rows),
                    weighted_brier=brier(net(x).squeeze(-1).sigmoid()),
                    constant_brier=brier(prior), weights=net.weight.tolist(),bias=net.bias.tolist())

    info = dict(training=sources, held=held, horizon=HORIZON, rate=rate,
                timing=assess(timing, examples, exposure(hold)),
                forecast=assess(yield_model,labels(forecast),labels(test)))
    state = {"timing":timing.state_dict(),"forecast":yield_model.state_dict()}
    return state,info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    report = args.output.with_suffix(".json")
    if args.output.exists() or report.exists():
        raise FileExistsError(args.output)
    weights,info = fit(args.root)
    content = json.dumps(info,indent=2,allow_nan=False)
    with args.output.open("xb") as file:
        torch.save(weights,file)
    with report.open("x",encoding="utf8") as file:
        file.write(content)
    print(content)
