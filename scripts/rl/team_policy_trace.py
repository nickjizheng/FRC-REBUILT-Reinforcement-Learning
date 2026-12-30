"""Opt-in exact team PPO audit, separate from the physics/video recording.

Use python -m scripts.rl.team_policy_trace FILE --leave-delta 0.2 for
a fixed-input comparison. The candidate lives in memory only. These are
one-step probabilities, never estimates of a counterfactual match score.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from frc_rebuilt.rl.team_ppo import TeamPolicy, _likelihood
from scripts.rl import overnight


def save(out, index, seed, team, rows, gamma):
    directory = out.with_name(out.name+"-audit")/"policy_samples"
    if not directory.is_dir() or not rows:
        return None
    samples, rewards, elapsed = zip(*rows)
    tensors = {key:torch.stack([getattr(s,key) for s in samples]) for key in
               ("state","prior","prior_logits","mask","raw","logp","value")}
    packet = dict(version=1, index=index, seed=seed, gamma=gamma, policy=team.state_dict(),
                  leave_scale=team.leave_scale, elapsed=torch.tensor(elapsed),
                  rewards=torch.as_tensor(np.asarray(rewards),dtype=torch.float32), **tensors)
    path = directory/f"{index:04}_ppo.pt"
    overnight.atomic(path, lambda tmp: torch.save(packet, tmp))
    return path


@torch.no_grad()
def inspect(data, leave_delta=0.):
    if data["version"] != 1 or not math.isfinite(leave_delta):
        raise ValueError("Invalid policy trace or offset")
    with torch.random.fork_rng(devices=[]):
        model = TeamPolicy(data["state"].size(-1))
    model.load_state_dict(data["policy"])
    model.leave_scale = data["leave_scale"]
    inputs = [data[k] for k in ("state","prior","prior_logits","mask")]
    drive, options, value = model(*inputs)
    logp = _likelihood(drive, options, data["raw"]).masked_fill(~data["mask"],0.)
    if not torch.allclose(logp, data["logp"], atol=2e-5, rtol=2e-5):
        raise ValueError("Acting policy likelihood mismatch")
    if not torch.allclose(value, data["value"], atol=2e-5, rtol=2e-5):
        raise ValueError("Acting critic mismatch")
    active = data["mask"][...,2]
    before = options.logits[...,1][active]
    # options[1] is the leave-vs-continue logit. No drive weights change.
    model.options.bias[1].add_(leave_delta)
    after = model(*inputs)[1].logits[...,1][active]
    return dict(seed=data["seed"], ticks=int(data["elapsed"].sum()), offers=before.numel(),
                odds_multiplier=math.exp(leave_delta*model.leave_scale),
                mean_before=float(before.sigmoid().mean()) if before.numel() else None,
                mean_after=float(after.sigmoid().mean()) if after.numel() else None,
                greedy_flips=int(((before>0)!=(after>0)).sum()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--leave-delta",type=float,default=0.)
    args=parser.parse_args()
    packet=torch.load(args.path,map_location="cpu",weights_only=True)
    print(json.dumps(inspect(packet,args.leave_delta),allow_nan=False))
