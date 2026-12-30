"""Drive one local clone from an untrained four-camera policy through a reset.

This checks perception and action plumbing. It neither loads nor saves weights.
Run from the repository with Isaac Python and the contact template.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main():
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "extra_args": list(CAMERA_KIT_ARGS)}
    )
    try:
        import torch

        from frc_rebuilt.rl.drqv2 import DrQV2Agent
        from frc_rebuilt.rl.surround_policy import pack_surround, surround_config
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv, VecEnvCfg

        env = VecCompetitionEnv(
            VecEnvCfg(
                num_envs=1,
                template_usd=str(ROOT / "assets/rl/env_template_contact.usd"),
                cameras=True,
                surround_observation=True,
                episode_len_s=60,
                preload_prob=1,
                seed=51,
            )
        )
        torch.random.default_generator.manual_seed(7)
        agent = DrQV2Agent(surround_config(device="cpu"))
        counts = []
        changes = []
        for _episode in range(2):
            obs = env.reset_slots([0])
            for _ in range(5):
                if obs["rgb"].shape != (1, 3, 360, 640, 3):
                    raise RuntimeError("Unexpected RGB shape")
                frames = pack_surround(obs["surround"])
                counts.append(int(np.count_nonzero(frames[:, 4])))
                action = agent.act(frames, obs["proprio"], explore=False)
                blank = agent.act(np.zeros_like(frames), obs["proprio"], explore=False)
                changes.append(float(np.max(np.abs(action - blank))))
                if action.shape != (1, 7) or not np.isfinite(action).all():
                    raise RuntimeError("Invalid policy output")
                obs, _, done, _ = env.step(action)
                if done.any():
                    raise RuntimeError("Unexpected end of episode")
        if not min(counts) or not min(changes) > 0:
            raise RuntimeError("Missing observation or no response to the map")
        env.close()
        print(
            "SURROUND_POLICY_PASS",
            json.dumps({"visible_cells": counts, "action_delta": changes}),
            flush=True,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        print("SURROUND_POLICY_FAILED", flush=True)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
