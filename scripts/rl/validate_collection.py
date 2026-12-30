"""One fixed-seed actor-mean collection episode per parallel field."""
from __future__ import annotations

import json

import numpy as np
import torch

from frc_rebuilt.rl import spatial_ppo as ppo

if __package__:
    from .monitor_spatial import collection_summary
else:
    from monitor_spatial import collection_summary


@torch.no_grad()
def validate_collection(env, model, device, seed):
    """Run after training. This deliberately replaces each slot's live episode.

    The policy operates at 10 Hz. The path holds XY in metres at t=0 and
    every 0.5 s until the last pre-reset observation. A terminal step's
    returned pose belongs to the following episode and is never recorded.
    """
    n = env.cfg.num_envs
    if n < 1 or not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise RuntimeError("Validation requires a field and finite policy weights")
    rng, balanced, training = env.rng, env.cfg.balanced_collection_layouts, model.training
    try:
        model.eval()
        env.rng = np.random.default_rng([seed, 2])
        env.cfg.balanced_collection_layouts = True
        obs = env.reset_slots(range(n))
        history = None
        episodes = [dict(slot=i, path=[]) for i in range(n)]
        for tick in range(1, 202):
            frames, state = ppo.inputs(obs, device)
            row, actions = ppo.choose(model, frames, state, history, explore=False)
            if not np.isfinite(actions).all():
                raise RuntimeError(f"Nonfinite validation action at tick {tick}")
            if (tick - 1) % 5 == 0:
                for i, episode in enumerate(episodes):
                    if "terminal" in episode:
                        continue
                    if tick == 1:
                        episode["first_drive"] = actions[i, :3].tolist()
                    episode["path"].append((obs["proprio"][i, :2] * 8).tolist())

            obs, rewards, done, info = env.step(actions)
            if tick % 25 == 0:
                print("VALIDATION_STEP", tick, flush=True)
            events = info["episode_stats"]
            if info["unhealthy"] or not np.isfinite(rewards).all():
                raise RuntimeError(f"Unhealthy validation step at tick {tick}")
            if set(events) != set(np.flatnonzero(done)):
                raise RuntimeError(f"Missing or unexpected terminal events at tick {tick}")
            for i, event in events.items():
                expected = "random" if i % 2 else "official"
                held = event.get("new_held")
                if (tick < 200 or "terminal" in episodes[i]
                        or event.get("terminal_reason") != "horizon"
                        or event.get("fuel_layout") != expected
                        or not isinstance(held, int) or held < 0):
                    raise RuntimeError(f"Invalid collection terminal in slot {i} at tick {tick}")
                episodes[i].update(ticks=tick, terminal=event)
            if all("terminal" in ep for ep in episodes):
                break
            history = ppo.History(row.memory, state, torch.as_tensor(done, device=device))
        else:
            raise RuntimeError("Incomplete collection validation after 201 ticks")

        summary = collection_summary(ep["terminal"] for ep in episodes)
        result = dict(seed=seed, summary=summary, episodes=episodes)
        json.dumps(result, allow_nan=False)
        return result
    finally:
        env.rng = rng
        env.cfg.balanced_collection_layouts = balanced
        model.train(training)
