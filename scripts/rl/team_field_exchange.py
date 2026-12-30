"""One synchronous PPO update across independently simulated physical fields.

Use a dedicated shared directory for each experiment. Per-index packets are
immutable. A crash can be retried with exactly the same input trajectories.
"""
import copy
import hashlib
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from frc_rebuilt.rl import team_ppo


def _digest(data):
    """Fingerprint tensor values, independent of device, storage IDs or file paths."""
    h = hashlib.sha256()

    def add(x):
        if torch.is_tensor(x):
            h.update(f"tensor:{x.dtype}:{tuple(x.shape)}:".encode())
            h.update(x.detach().cpu().numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b"{")
            for key in sorted(x, key=repr):
                add(key)
                add(x[key])
            h.update(b"}")
        elif isinstance(x, (tuple, list)):
            h.update(b"(" if isinstance(x, tuple) else b"[")
            for item in x:
                add(item)
            h.update(b")" if isinstance(x, tuple) else b"]")
        elif x is None or isinstance(x, (bool, str, int, float)):
            h.update((repr(x) + ";").encode())
        else:
            raise TypeError(f"Unsupported exchange value {type(x)}")
    add(data)
    return h.hexdigest()


def _read(path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if _digest(packet["data"]) != packet["digest"]:
        raise ValueError(f"Corrupt exchange packet {path}")
    return packet


def _publish(path, data):
    """Publish a complete file without ever replacing another worker's packet."""
    digest = _digest(data)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            torch.save(dict(digest=digest, data=data), temp)
            try:
                os.link(temp, path)
                return digest
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    if _read(path)["digest"] != digest:
        raise ValueError(f"Stale or conflicting field exchange at {path}")
    return digest


_ARRAYS = ("drive", "ferry", "leave", "receive")
_TENSORS = ("state", "prior", "prior_logits", "mask", "raw", "logp", "value")


def _pack(rows, scale):
    if not rows:
        raise ValueError("Empty field episode")
    samples, rewards, ticks = zip(*rows)
    if any(not s.explore or s.leave_scale != scale for s in samples):
        raise ValueError("Expected exploratory rows with the acting leave scale")
    if (not any(ticks)
            or any(isinstance(t, bool) or not isinstance(t, Integral) or t < 0 for t in ticks)):
        raise ValueError("Invalid field elapsed ticks")
    tensors = {k: torch.stack([getattr(s, k).detach().cpu() for s in samples])
               for k in _TENSORS}
    for k in _ARRAYS:
        tensors[k] = torch.from_numpy(np.stack([getattr(s, k) for s in samples]))
    logits = [s.option_logits for s in samples]
    if any(t is not None for t in logits):
        if any(t is None for t in logits):
            raise ValueError("Incomplete field logits")
        tensors["option_logits"] = torch.stack([t.detach().cpu() for t in logits])
    return dict(samples=tensors, explore=True, leave_scale=float(scale),
                rewards=torch.as_tensor(np.stack(rewards), dtype=torch.float32),
                ticks=torch.tensor(ticks, dtype=torch.int64))


def _unpack(episode):
    columns = episode["samples"]
    rows = []
    for i, t in enumerate(episode["ticks"].tolist()):
        values = {key: col[i].numpy() if key in _ARRAYS else col[i]
                  for key, col in columns.items()}
        sample = team_ppo.Sample(**values, explore=episode["explore"],
                                 leave_scale=episode["leave_scale"])
        rows.append((sample, episode["rewards"][i].numpy(), t))
    return rows


def _wait(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Waiting for field exchange {path}")
        time.sleep(.1)
    return _read(path)


def shared_update(team, opt, rows, *, directory, index, rank, size, seed, gamma, timeout=600):
    """Keep each field's discount sequence separate and synchronize model and Adam."""
    if (any(type(x) is not int for x in (index, rank, size, seed))
            or index < 0 or seed < 0 or size < 2 or not 0 <= rank < size
            or not 0 <= gamma <= 1 or not math.isfinite(timeout) or timeout < 0):
        raise ValueError("Invalid field exchange configuration")
    deadline = time.monotonic() + timeout
    folder = Path(directory) / f"{index:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(version=1, index=index, size=size, gamma=float(gamma),
                     leave_scale=float(team.leave_scale), policy=_digest(team.state_dict()),
                     optimizer=_digest(opt.state_dict()))
    own = dict(signature=signature, rank=rank, seed=seed,
               episode=_pack(list(rows), team.leave_scale))
    local = _publish(folder / f"rank-{rank}.pt", own)
    packets = []
    seeds = set()
    for r in range(size):
        packet = _wait(folder / f"rank-{r}.pt", deadline)
        data = packet["data"]
        if (data["signature"] != signature or data["rank"] != r
                or (r == rank and packet["digest"] != local)):
            raise ValueError(f"Incompatible starting state or schedule on field {r}")
        if data["seed"] in seeds:
            raise ValueError("Duplicate field seed")
        seeds.add(data["seed"])
        packets.append(packet)

    inputs = [p["digest"] for p in packets]
    result = folder / "result.pt"
    if rank == 0 and not result.exists():
        # Work on a copy so even a failed publication cannot partly advance a worker.
        model, optimizer = copy.deepcopy((team, opt))
        episodes = [_unpack(p["data"]["episode"]) for p in packets]
        stats = team_ppo.update_fields(model, optimizer, episodes, gamma=gamma)
        _publish(result, dict(inputs=inputs, policy=model.state_dict(),
                              optimizer=optimizer.state_dict(), stats=stats))

    synced = _wait(result, deadline)["data"]
    if synced["inputs"] != inputs:
        raise ValueError("Stale field update for different trajectories")
    team.load_state_dict(synced["policy"], strict=True)
    opt.load_state_dict(synced["optimizer"])
    return synced["stats"]
