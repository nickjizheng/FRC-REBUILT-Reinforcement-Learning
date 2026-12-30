"""Run a fresh CPU agent on a preview_surround.py capture, without Isaac.

Use a synthetic self-transition with zero reward for one optimizer check.
This measures wiring only. No model or replay is saved.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frc_rebuilt.rl.drqv2 import DrQV2Agent
from frc_rebuilt.rl.replay import Batch
from frc_rebuilt.rl.surround_policy import pack_surround, surround_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "capture", type=Path, nargs="?", default=Path("runs/surround/observation.npz")
    )
    args = parser.parse_args()
    with np.load(args.capture, allow_pickle=False) as data:
        frames = pack_surround(data["stride4"][None])
    visible = int(np.count_nonzero(frames[:, 4]))
    if not visible:
        raise ValueError("The capture has no observed cells")
    torch.random.default_generator.manual_seed(7)
    cfg = surround_config(device="cpu")
    agent = DrQV2Agent(cfg)
    pro = np.zeros((1, cfg.proprio_dim), np.float32)
    empty = np.empty((1, 0), np.float32)
    action = agent.act(frames, pro, explore=False)
    blank = agent.act(np.zeros_like(frames), pro, explore=False)
    delta = float(np.max(np.abs(action - blank)))
    if not delta > 0 or action.shape != (1, 7):
        raise RuntimeError("The action did not respond to the map")
    batch = Batch(
        obs=frames,
        proprio=pro,
        privileged=empty,
        action=action,
        reward=np.zeros(1, np.float32),
        discount=np.full(1, 0.99, np.float32),
        next_obs=frames,
        next_proprio=pro,
        next_privileged=empty,
    )
    result = agent.update(batch)
    if result["skipped"] or not np.isfinite(list(result.values())).all():
        raise RuntimeError(f"Invalid optimizer step {result}")
    print(json.dumps(dict(visible_cells=visible, max_abs_action_delta=delta, **result)))


if __name__ == "__main__":
    main()
