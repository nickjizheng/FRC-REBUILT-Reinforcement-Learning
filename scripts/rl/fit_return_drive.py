"""Offline CPU warm-start for a 9-input, field-centric loaded return policy.

Only successful *_train rollouts up to 0039 may enter this fit. The XY
controls are cloned directly. Heading and yaw rate were absent from the
logs, so turn targets and off-trajectory coverage use a synthetic teacher.
The exported file is a bare state_dict. Apply tanh once to the three outputs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn


def network():
    return nn.Sequential(nn.Linear(9, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, 3))


def trips(root):
    """Whole trips, grouped by source. Never read evaluation files."""
    for src in sorted(root.glob("????_train.json")):
        if not src.stem[:4].isdigit() or int(src.stem[:4]) > 39:
            continue
        doc = json.loads(src.read_text(encoding="utf8"))
        meta = doc["summary"]
        if meta["label"] != src.stem or meta["kind"] != "train":
            raise ValueError(src)
        for rows in doc["paths"]:
            for a in range(1, len(rows)):
                if rows[a][1] != "return" or rows[a-1][1] != "collect":
                    continue
                b = a
                while b < len(rows) and rows[b][1] == "return":
                    b += 1
                c = b
                while c < len(rows) and rows[c][1] == "shoot":
                    c += 1
                if (c == b or b-a > 110 or rows[b][3] > -4.94 or
                        rows[c-1][6] <= rows[a][6] or rows[b][4] < .85*rows[a][4]):
                    continue
                body = np.asarray([r[2:10] for r in rows[a:b]], dtype=float)
                vel = np.diff(np.asarray([r[2:4] for r in rows[a-1:b]]), axis=0)*10
                yield src.stem, np.column_stack((body[:, :3], vel, body[:, 5:7],
                                                np.full(len(body), body[0, 0])))


def pack(x, y, angle, vx, vy, omega, load, x0):
    return np.column_stack((x/8, y/8, np.cos(angle), -np.sin(angle), vx/4,
                            vy/4, omega/6, load/64, x0/8)).astype(np.float32)


def archived(data, rng):
    x, y, load, vx, vy, ax, ay, x0 = np.vstack(data).T
    # Synthetic nuisance variables only. Mask the entire turn component on
    # archived rows, since its physical input was not saved.
    angle = rng.normal(size=len(y))*np.where(y < -1.65, .06, .65)
    omega = rng.normal(size=len(y))*np.where(y < -1.65, .13, .83)
    s = pack(x, y, angle, vx, vy, omega, load, x0)
    a = np.column_stack((ax, ay, np.zeros(len(x))))
    return s, a, np.broadcast_to([1., 1., 0.], a.shape)


def coverage(n, rng):
    """Offline distilled examples around successful approaches and knockbacks.

    The nominal gains follow ReturnTrip.drive. The historical latch cannot
    be observed, so use tighter alignment on approach than mid-crossing.
    """
    mode = rng.integers(0, 6, n)
    x0 = rng.uniform(-3.9, 3.9, n)
    side = np.copysign(1., x0)
    y = np.select([mode == k for k in range(5)],
                  [rng.uniform(-1.9, 4.1, n), rng.uniform(-2.3, -.8, n),
                   rng.uniform(-2.8, -1.7, n), rng.uniform(-4.95, -2.45, n),
                   rng.uniform(-5.92, -4.79, n)], rng.uniform(-5.95, -5.18, n))
    dx = rng.normal(0., np.choose(mode, [1.2, .64, .27, .18, .15, .11]))
    x = (1.52*side - dx).clip(-3.95, 3.95)
    x = np.where(mode == 0, (x0 + rng.normal(0., .41, n)).clip(-3.95, 3.95), x)
    dx = 1.52*side - x
    angle = rng.normal(0., np.choose(mode, [1.6, .77, .31, .15, .10, .08]))
    vx = rng.normal(0., np.choose(mode, [1., .8, .5, .33, .24, .09]))
    omega = rng.normal(0., np.choose(mode, [1.2, 1., .55, .32, .22, .1]))
    vy = np.where(mode == 5, rng.normal(0., .1, n), rng.uniform(-2.25, .35, n))
    vy = np.where(mode == 0, rng.uniform(-2., 1.7, n), vy)
    load = rng.uniform(20, 71, n)
    s = pack(x, y, angle, vx, vy, omega, load, x0)
    err = np.arctan2(s[:, 3], s[:, 2])
    ax = np.clip(1.25*dx - .13*vx, -.72, .72)
    turn = np.clip(1.1*err - .13*omega, -.75, .75)
    ay = np.clip(.98*(-1.96-y) - .12*vy, -.73, .55)
    far = (np.abs(dx) > .53) & (y < -1.65)
    ay[far] = np.maximum(ay[far], np.where(y[far] < -2.1, .12, 0.))
    ay = np.where((y < -1.9) & (abs(err) >= .28), np.maximum(0., ay), ay)
    aligned = (abs(dx) < .26) & (abs(vx) < .63) & (abs(err) < .30)
    moving = (y < -2.10) & (abs(dx) < .46) & (abs(err) < .56)
    crossing = (y < -1.66) & (aligned | moving | (y < -2.74))
    ay[crossing] = -.70
    targets = np.column_stack((ax, ay, turn))
    targets[y <= -5.10] = 0.
    return s, targets, np.ones_like(targets)


@torch.no_grad()
def rollout_check(net, rng, n=1024):
    """Holdout velocity-slew check only. No collisions, RTX or scoring."""
    x = x0 = rng.uniform(-3.55, 3.55, n)
    y = rng.uniform(-1.55, 2.5, n)
    angle = rng.uniform(-np.pi, np.pi, n)
    vx, vy, omega = rng.uniform(-1.25, 1.25, (3, n))
    load = rng.uniform(30, 70, n)
    passage = np.zeros(n, bool)
    done = np.zeros(n, bool)
    ticks = np.zeros(n, int)
    aligned = np.ones(n, bool)
    for t in range(150):
        state = torch.from_numpy(pack(x, y, angle, vx, vy, omega, load, x0))
        cmd = net(state).tanh().numpy()
        cmd[np.max(np.abs(cmd), axis=1) <= .03] = 0.
        tx, ty, tw = (cmd * [2.2491, 2.2491, 2.910]).T
        delta = np.where(np.hypot(tx, ty) < np.hypot(vx, vy), .40, .28)
        ratio = np.minimum(1., delta/np.maximum(1.e-6, np.hypot(tx-vx, ty-vy)))
        vx, vy = vx + (tx-vx)*ratio, vy + (ty-vy)*ratio
        omega += np.clip(tw - omega, -.5, .5)
        x, y, angle = x + .1*vx, y + .1*vy, angle + .1*omega
        ramp = (y < -2.95) & (y > -4.28)
        passage |= ramp
        aligned &= ~ramp | ((np.abs(np.abs(x)-1.52) < .48) & (np.cos(angle) > .90))
        stopped = (y <= -4.94) & (y > -6.6) & (np.hypot(vx, vy) < .18) & (abs(omega) < .2)
        ticks = np.where(stopped, ticks+1, 0)
        done |= ticks >= 5
    return dict(trials=n, settled=int(done.sum()), crossed_in_corridor_and_settled=int(
        (done & passage & aligned).sum()), model="velocity slew only, no terrain, slip or FUEL")


def fit(root, out, steps, seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val, counts = [], [], {}
    for name, segment in trips(root):
        counts[name] = counts.get(name, 0)+1
        (val if int(name[:4]) >= 37 else train).append(segment)
    if not train or not val:
        raise RuntimeError("Missing full-match holdout or earlier training paths")
    print("trips", len(train), len(val), flush=True)
    x, a, w = archived(train, rng)
    tx, ta, tw = coverage(48000, rng)
    tensor = lambda ar: torch.as_tensor(ar, dtype=torch.float32)
    states, actions, weight = map(tensor, (np.vstack((x, tx)), np.vstack((a, ta)), np.vstack((w, tw))))
    # Fold this input scaling into the first linear layer before export.
    scale = tensor([5, 5, 1, 1, 2, 2, 2, .65, 6])
    states *= scale
    mirror = tensor([-1, 1, 1, -1, -1, 1, -1, 1, -1])
    invert = tensor([-1, 1, -1])
    states = torch.cat((states, states*mirror))
    actions = torch.cat((actions, actions*invert))
    weight = torch.cat((weight, weight))
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=.006)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00025)
    n = len(x)+len(tx)
    for i in range(steps):
        indices = torch.cat((torch.randint(0, len(x), (110,)), torch.randint(len(x), n, (402,))))
        ids = torch.cat((indices, indices+n))
        error = net(states[ids]).tanh() - actions[ids]
        loss = (error.square()*weight[ids]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 1000 == 0:
            print("step", i, "loss", loss.item(), flush=True)
    with torch.no_grad():
        net[0].weight.mul_(scale)
        vx, va, _ = archived(val, rng)
        pred = net(tensor(vx)).tanh().numpy()
        cx, ca, _ = coverage(8192, rng)
        cp = net(tensor(cx)).tanh().numpy()
        if not np.isfinite(pred).all() or not np.isfinite(cp).all():
            raise FloatingPointError("Non-finite predictions")
        evidence = dict(seed=seed, steps=steps, source=str(root), source_trips=counts,
                        training_trips=len(train), training_frames=len(x), synthetic_examples=len(tx),
                        held_out_trips=len(val), held_out_frames=len(vx),
                        held_out_batches="0037-0039 train only",
                        held_out_action_mae_xy=np.abs(pred[:, :2]-va[:, :2]).mean(0).tolist(),
                        synthetic_holdout_mae_xy_turn=np.abs(cp-ca).mean(0).tolist(),
                        proxy=rollout_check(net, rng),
                        limitations="Archive has XY, load and commands. Velocity uses backward differences. "
                                    "Heading and turn supervision are synthetic. No Isaac validation.",
                        model="Linear(9,64) Tanh Linear(64,64) Tanh Linear(64,3), external tanh",
                        inputs="x/8 y/8 sin(yaw) cos(yaw) vx/4 vy/4 yaw_rate/6 load/64 handoff_x/8",
                        outputs="field_x field_y turn")
    print(json.dumps(evidence), flush=True)
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    torch.save(net.state_dict(), out)
    out.with_suffix(".json").write_text(json.dumps(evidence, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5600)
    parser.add_argument("--seed", type=int, default=7159)
    args = parser.parse_args()
    fit(args.root, args.out, args.steps, args.seed)
