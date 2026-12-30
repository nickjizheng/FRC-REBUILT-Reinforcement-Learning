"""CPU behavior cloning from successful first trench exits in the local training log.

The exported field-centric policy receives [x/8, y/8, vx/4, vy/4]. Apply tanh
once to its three outputs. Only the neural weights are required at inference.
There are no synthetic target actions or waypoints in this fit.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32),
                         nn.Tanh(), nn.Linear(32, 3))


@dataclass
class Opening:
    batch: int
    slot: int
    layout: str
    state: np.ndarray
    actions: np.ndarray
    early_drift_m: float
    lateral_span_m: float

    @property
    def key(self):
        return f"{self.batch:04d}_train/{self.slot}"


def examples(root):
    """Keep clean first departures only. Exclude all assisted and evaluation data."""
    for path in sorted(root.glob("????_train.json")):
        if not path.stem[:4].isdigit() or int(path.stem[:4]) > 41:
            continue
        raw = json.loads(path.read_text(encoding="utf8"))
        info = raw["summary"]
        if info["label"] != path.stem or info["kind"] != "train":
            raise ValueError(path.name)
        if info["assisted"] is not False:
            continue
        for ep, rows in zip(raw["episodes"], raw["paths"], strict=True):
            if ep["verified"] <= 0 or rows[0][0:2] != [0, "exit"]:
                continue
            n = next((i for i, row in enumerate(rows) if row[1] != "exit"), None)
            if n is None or not 6 <= n <= 15 or rows[n][1] != "collect":
                continue
            if any(r[0] != k or r[5] or r[6] or r[10] > 0 or r[12] > 0 or r[13] > 0
                   for k, r in enumerate(rows[:n])):
                continue
            xy = np.asarray([r[2:4] for r in rows[:n+1]], dtype=float)
            if np.any(np.diff(xy[:, 1]) <= 0):
                continue
            v = np.diff(xy[:-1], axis=0, prepend=xy[:1])*10.
            state = np.column_stack((xy[:-1]/8., v/4.))
            actions = np.asarray([r[7:10] for r in rows[:n]], dtype=float)
            if not np.isfinite(state).all() or not np.isfinite(actions).all():
                raise ValueError("Invalid trajectory")
            yield Opening(int(path.stem[:4]), ep["slot"], ep["layout"], state, actions,
                          float(np.ptp(xy[:7, 0])), float(np.ptp(xy[:, 0])))


def weights(train):
    # Give preference to paths which avoided early lateral movement and
    # turning, then to quicker, narrower exits. All targets are logged commands.
    def percentile(v):
        a = np.asarray(v)
        return (a[:, None] > a[None, :]).mean(1)

    cost = (5.*percentile([r.early_drift_m for r in train])
            + 2.*percentile([np.abs(r.actions[:7, 2]).mean() for r in train])
            + percentile([len(r.state) for r in train])
            + percentile([r.lateral_span_m for r in train]))
    w = np.exp(-cost)
    layouts = np.asarray([r.layout for r in train])
    for layout in sorted(set(layouts)):
        mask = layouts == layout
        w[mask] /= w[mask].sum()
    return w/w.sum()


@torch.no_grad()
def evaluate(net, records):
    x = np.vstack([r.state for r in records])
    a = np.vstack([r.actions for r in records])
    early = np.concatenate([np.arange(len(r.state)) < 6 for r in records])
    pred = net(torch.as_tensor(x, dtype=torch.float32)).tanh().numpy()
    if not np.isfinite(pred).all():
        raise FloatingPointError("Nonfinite held-out action")
    return dict(exits=len(records), frames=len(x), action_mae_xy_turn=np.abs(pred-a).mean(0).tolist(),
                early_logged_mean_abs=np.abs(a[early]).mean(0).tolist(),
                early_model_mean_abs=np.abs(pred[early]).mean(0).tolist(),
                median_lateral_drift_at_06s_m=float(np.median([r.early_drift_m for r in records])),
                layouts={key: sum(r.layout == key for r in records) for key in ("official", "random")})


def fit(root, out, seed):
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    records = list(examples(root))
    # Split whole batches before ranking training paths.
    train = [r for r in records if r.batch < 37]
    test = [r for r in records if r.batch >= 37]
    if len(train) < 2 or not test:
        raise ValueError("Need eligible training and held-out first exits")
    w = weights(train)
    frame_weight = torch.tensor(np.concatenate([np.full(len(r.state), wi/len(r.state))
                                                for wi, r in zip(w, train)]), dtype=torch.float32)
    state = torch.tensor(np.vstack([r.state for r in train]), dtype=torch.float32)
    target = torch.tensor(np.vstack([r.actions for r in train]), dtype=torch.float32)
    mean, std = state.mean(0), state.std(0).clamp_min(.025)
    inputs = (state-mean)/std
    model = network()
    steps = 1550
    opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.0001)
    # Position rounding and backward differences introduce errors in the
    # observation. Jitter inputs only, retaining the real labels exactly.
    sigma = torch.tensor([.005/8, .009/8, .05/4, .09/4])/std
    for _ in range(steps):
        pred = model(inputs + torch.randn_like(inputs)*sigma).tanh()
        loss = ((pred-target).square().mean(1)*frame_weight).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        before = model(inputs)
        model[0].weight.div_(std)
        model[0].bias.sub_(model[0].weight @ mean)
        torch.testing.assert_close(before, model(state), atol=1.e-5, rtol=1.e-5)
    report = dict(seed=seed, source=str(root), steps=steps, training=evaluate(model, train),
                  held_out=evaluate(model, test), training_weights={r.key: float(v) for r, v in zip(train, w)},
                  held_out_ids=[r.key for r in test],
                  effective_training_exits=float(1./(w@w)),
                  filter="Opening exit to collection within 1.5 s, monotone forward progress, "
                         "unassisted training only, no firing or intake on exit, positive verified score.",
                  holdout="Whole 0037 through 0041 training batches withheld before ranking or fitting.",
                  architecture="Linear(4,32) Tanh Linear(32,32) Tanh Linear(32,3) then external tanh",
                  inputs="x/8 y/8 vx/4 vy/4", outputs="field_x field_y turn",
                  caveats="Offline imitation errors only. Selection excludes failed exits. "
                          "Velocity estimated by backward differences at 10 Hz. Joint positions "
                          "unavailable. Compactness here is lateral path span. No collision tests.")
    torch.save(model.state_dict(), out)
    restored = network()
    restored.load_state_dict(torch.load(out, weights_only=True, map_location="cpu"), strict=True)
    torch.testing.assert_close(restored(state), model(state))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "training_weights"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7273)
    args = parser.parse_args()
    fit(args.root, args.out, args.seed)
