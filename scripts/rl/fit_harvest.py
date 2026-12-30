"""Stage E post-training step for the shared team actor.

Use independent, finished rollouts for supervision. The following second of
pickup and steering is available ONLY when building offline targets. Inference
still uses the ordinary TeamPolicy. The returned policy is for evaluation and
has no associated optimizer state.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from frc_rebuilt.rl.team_timing import HZ, PAUSE_TICKS, frame_count


def pack_samples(rows):
    """Stack the samples returned by train_team.rollout before any PPO update."""
    keys = ("state", "prior", "prior_logits", "mask", "raw", "option_logits")
    return torch.stack([torch.cat([getattr(s, k).float() for k in keys], -1)
                        for s, _, _ in rows]).detach().cpu().numpy()


def examples(rows, capture):
    """Join actor inputs and physical frames, retaining only active decisions."""
    n = frame_count(PAUSE_TICKS)
    if (rows.ndim != 3 or rows.shape[1:] != (3, 82) or capture.shape != (n, 3)
            or rows.dtype != np.float32 or not np.isfinite(rows).all()):
        raise ValueError("Expected complete Stage E actor rows and a 3-robot recording")
    mask = rows[..., 69:73]
    if not np.isin(mask, [0., 1.]).all() or (mask.sum(-1) > 1).any():
        raise ValueError("Expected at most one decision per robot in each row")
    r, agent = np.where((mask[..., 0] > 0) & (rows[..., 14] > .5))
    t = np.rint(rows[r, agent, 7] * 1600).astype(int) + PAUSE_TICKS
    if np.any((t < 20 * HZ + PAUSE_TICKS) | (t >= n - 1)):
        raise ValueError("Collection labels require a live TELEOP action")
    # Reject traces from a different game even if the frame counts agree.
    expected = np.clip(rows[r, agent, 63:66] + .45 * np.tanh(rows[r, agent, 73:76]), -1, 1)
    if (not np.allclose(capture["state"][t, agent, :2], rows[r, agent, :2], atol=1e-5)
            or not np.allclose(capture["action"][t, agent, :3], expected, atol=1e-5)):
        raise ValueError("Actor trace and physical capture disagree")
    end = np.minimum(t + HZ, n - 1)
    continuous = t + HZ < n
    for j in range(HZ + 1):
        continuous &= capture["phase"][np.minimum(t + j, n - 1), agent] == "collect"
    future = np.stack([capture["action"][np.minimum(t+j, n-1), agent, :3]
                       for j in (2, 3, 4)]).mean(0)
    labels = np.zeros((*rows.shape[:2], 5), np.float32)
    labels[r, agent, :3] = np.where(continuous[:, None], future, 0.)
    labels[r, agent, 3] = (capture["load"][end, agent].astype(float)
                           - capture["load"][t, agent])
    labels[r, agent, 4] = continuous
    if not np.isfinite(labels).all():
        raise ValueError("Invalid collection labels")
    return torch.from_numpy(rows), torch.from_numpy(labels[mask.any(-1)])


def heads(model, x):
    features = model.actor(x)
    return torch.cat((model.steer(features), model.options(features)), -1)


@torch.no_grad()
def targets(model, rows, labels):
    """Build the same actor features as TeamPolicy and a bounded steering target."""
    enabled = rows[..., 69:73].bool().any(-1)
    own = model.own_input(rows[..., :63], rows[..., 63:66], rows[..., 66:69], rows[..., 69:73])
    xy = rows[..., :2]
    rel = xy.unsqueeze(-3) - xy.unsqueeze(-2)
    peers = model.peer(torch.cat((rel, rel.square().sum(-1, keepdim=True)), -1))
    peers = peers.masked_fill(torch.eye(3, dtype=torch.bool).unsqueeze(-1), 0.).sum(-2)
    x = torch.cat((own, peers), -1)[enabled]
    s = rows[enabled]
    active = s[:, 69:73].bool()
    y = heads(model, x)
    cmd = (s[:, 63:66] + .45 * y[:, :3].tanh()).clamp(-1., 1.)
    q = cmd[:, :2]
    speed = q.norm(dim=1)
    unit = q / speed.clamp_min(.15)[:, None]
    forward = (unit * s[:, [3, 2]]).sum(1)

    def ramp(x):
        return x.clamp(0., 1.)

    # Taper near edges, constrained motion, high loads and reverse travel.
    future = 8*s[:, :2] + .22*s[:, 4:6]*4 + .52*unit
    edge = ramp((3.6-future[:, 0].abs())/.38) * ramp((2.68-future[:, 1].abs())/.34)
    clear = ramp(1. - s[:, 45:53].abs().amax(1)*3.)
    allow = edge * clear * (active[:, 0] & (s[:, 14] > .5)) * ramp((.98-s[:, 8])/.18)
    ok = allow * ramp((forward-.28)/.48) * ramp((speed-.08)/.20)
    success = ramp((labels[:, 3]-.5)/4.) * labels[:, 4]
    lead = (labels[:, :2]-q).clamp(-.27, .27)*success[:, None]
    boost = (.72-speed).clamp(0., .24)*(.46+.54*success)
    target = y.clone()
    target[:, :2] += ok[:, None] * (boost[:, None]*unit + .47*lead)/.45
    target[:, 2] += (.23*success*ok/.45) * (labels[:, 2]-cmd[:, 2]).clamp(-.24, .24)
    close = ((s[:, 66:69] + y[:, 3:]).abs() < .4).logical_and(active[:, 1:]).any(1)
    drive = active[:, 0]
    groups = (drive, (ok > .52) & (success > .6), drive & (allow < .2), ~drive, close)
    return x, target, groups


def fit(base, matches, *, steps=860):
    """Fit a CPU TeamPolicy copy on (packed samples, physical capture) pairs."""
    if steps < 1:
        raise ValueError("At least one update required")
    pairs = [examples(*match) for match in matches]
    if not pairs:
        raise ValueError("Supply training matches")
    rows, labels = (torch.cat(parts) for parts in zip(*pairs))
    x, target, masks = targets(base, rows, labels)
    groups = [torch.where(m)[0] for m in masks]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Need drive, productive sweep, protected, option and close-option samples")
    new = deepcopy(base).requires_grad_(False)
    new.actor.requires_grad_(True)
    new.steer.requires_grad_(True)
    optimizer = torch.optim.Adam([*new.actor.parameters(), *new.steer.parameters()], lr=.0018)
    rng = torch.Generator().manual_seed(8011)
    for _ in range(steps):
        sel = torch.cat([g[torch.randint(len(g), (k,), generator=rng)]
                         for g, k in zip(groups, (864, 256, 340, 430, 160))])
        diff = (heads(new, x[sel]) - target[sel]).square()
        norm = sum((q-p.detach()).square().mean() for q, p in
                   zip(new.actor.parameters(), base.actor.parameters()))
        loss = (26*diff[:1460, :2].mean() + 52*diff[:1460, 2].mean()
                + 65*diff[1460:, 3:].mean() + 12*norm)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        # Preserve the original parameter interpolation arithmetic.
        old, trained = base.state_dict(), new.state_dict()
        new.load_state_dict({k: v + (trained[k] - v) for k, v in old.items()})
        new.options.bias[0].sub_(.85)
        if not all(torch.isfinite(v).all() for v in new.state_dict().values()):
            raise FloatingPointError("Non-finite fitted policy")
    return new.eval().requires_grad_(False)
