"""Frozen camera policy followed by a field-centric, loaded bump return.

The baseline navigator uses only pose, velocity and a load sensor. The evaluator
uses physical ball IDs and chassis height to check crossings and retention.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

PARK = np.array([0, 0, 0, -1, 1, -1, -1], np.float32)


def align_exit(states, actions):
    """Optional diagnostic. Keep the chassis straight only until the roof clears."""
    from frc_rebuilt.competition_robot import BLUE_TRENCH_START_TRANSLATION
    from frc_rebuilt.rl.policy_v2 import PolicyPhase
    leave = states[:, 22 + int(PolicyPhase.LEAVE)] > .5
    s = states[leave]
    dx = BLUE_TRENCH_START_TRANSLATION[0] - s[:, 0] * 8
    actions[leave, 0] = np.clip(dx - .4 * s[:, 4], -.18, .18)
    actions[leave, 1] = .8
    actions[leave, 2] = np.clip(np.arctan2(s[:, 3], s[:, 2]) - .7 * s[:, 6], -.2, .2)


def request_return(state, seconds):
    """Try for 50 total. Give a partial load a chance to come home after 15 s."""
    total = round(float(state[8]) * 8)
    return float(state[1]) * 8 > -2.45 and (total >= 50 or (seconds >= 15 and total >= 23))


class ReturnTrip:
    def __init__(self, start, x, magazine, qualified):
        self.start = start
        self.lane = math.copysign(1.52, x)
        self.initial = set(magazine)
        self.new = self.initial.intersection(qualified)
        self.committed = False
        self.entered = self.exited = False
        self.peak_z = 0.
        self.settled = 0
        self.crossed = False

    def drive(self, state):
        x, y = state[:2] * 8
        vx, vy = state[4:6] * 4
        yaw_error = math.atan2(state[3], state[2])
        dx = self.lane - x
        if y <= -5.10 or self.crossed:
            return PARK.copy()
        if abs(dx) < .22 and abs(vx) < .52 and abs(yaw_error) < .28 and y < -1.68:
            self.committed = True
        a = PARK.copy()
        a[0] = np.clip(1.25 * dx - .13 * vx, -.72, .72)
        a[2] = np.clip(1.1 * yaw_error - .13 * state[6] * 6, -.75, .75)
        if self.committed:
            a[1] = -.70
        else:
            a[1] = np.clip(.98 * (-1.96 - y) - .12 * vy, -.73, .55)
            if abs(dx) > .53 and y < -1.65:
                a[1] = max(a[1], .12 if y < -2.1 else 0.)
            if y < -1.9 and abs(yaw_error) >= .28:
                a[1] = max(0., a[1])
        return a

    def measure(self, state, z):
        x, y = state[:2] * 8
        in_lane = abs(self.lane - x) <= .48
        if not in_lane or y > -3.01:
            self.entered = self.exited = False
            self.peak_z = 0.
        elif y >= -4.28:
            self.exited = False
            if y >= -3.40:
                self.entered = True
            if self.entered:
                self.peak_z = max(self.peak_z, float(z))
        elif y >= -4.70 and self.entered and .06 < self.peak_z < .65:
            self.exited = True
        stopped = np.linalg.norm(state[4:6]) * 4 < .18 and abs(state[6] * 6) < .2
        home = self.exited and y <= -5. and stopped
        self.settled = self.settled + 1 if home else 0
        self.crossed = self.settled >= 5

    def report(self, magazine, seconds):
        retained = len(self.initial.intersection(magazine))
        retained_new = len(self.new.intersection(magazine))
        return dict(handed_off=True, handoff_s=self.start, lane=self.lane,
                    loaded=len(self.initial), new=len(self.new), retained=retained,
                    retained_new=retained_new, crossed=self.crossed, peak_z=self.peak_z,
                    elapsed_s=seconds, return_s=round(seconds - self.start, 2),
                    success=self.crossed and retained_new >= 15)


def results(episodes):
    return dict(trials=len(episodes), handoffs=sum(e["handed_off"] for e in episodes),
                crossings=sum(e["crossed"] for e in episodes),
                zero_loss_crossings=sum(e["crossed"] and e["retained"] == e["loaded"]
                                        for e in episodes),
                successes=sum(e["success"] for e in episodes))


def rollout(env, model, device, seed, *, straight_exit=False):
    import torch
    from frc_rebuilt.rl.spatial_ppo import choose, History, inputs

    n = len(env.slots)
    env.rng = np.random.default_rng([seed, 2])
    obs = env.reset_slots(range(n))
    preloads = [set(s.controller.magazine) for s in env.slots]
    for i, slot in enumerate(env.slots):
        expected = "random" if i % 2 else "official"
        if len(slot.controller.magazine) != 8 or slot.cycle_v2_stats["fuel_layout"] != expected:
            raise RuntimeError(f"Unexpected load or staging on field {i}")
    trips, done = [None] * n, [None] * n
    paths = [[] for _ in range(n)]
    history = None
    model.eval()
    with torch.no_grad():
        for tick in range(336):
            t = tick / 10
            actions = np.tile(PARK, (n, 1))
            if any(trip is None and done[i] is None for i, trip in enumerate(trips)):
                frames, state = inputs(obs, device)
                row, actions = choose(model, frames, state, history, explore=False)
                history = History(row.memory, state, torch.zeros(n, dtype=torch.bool, device=device))
                if straight_exit:
                    align_exit(obs["proprio"], actions)
            for i, slot in enumerate(env.slots):
                if done[i] is not None:
                    actions[i] = PARK
                    continue
                c = slot.controller
                s = obs["proprio"][i]
                if c.shots_fired or not np.isfinite(s).all():
                    raise RuntimeError(f"Invalid robot state on field {i}")
                if trips[i] is None and request_return(s, t):
                    trips[i] = ReturnTrip(t, float(s[0]) * 8, c.magazine,
                                          slot.cycle_v2.qualified_ids - preloads[i])
                trip = trips[i]
                z = float(c.chassis_pose()[0][2])
                if trip is not None:
                    trip.measure(s, z)
                    actions[i] = trip.drive(s)
                    if trip.crossed or t - trip.start >= 13.:
                        done[i] = trip.report(c.magazine, t)
                elif t >= 20.:
                    done[i] = dict(handed_off=False, crossed=False, success=False,
                                   elapsed_s=t, loaded=len(c.magazine),
                                   new=len(slot.cycle_v2.qualified_ids.intersection(c.magazine)
                                           - preloads[i]))
                paths[i].append([t, *s[:9].tolist(), *actions[i, :3].tolist(), bool(trip),
                                 z, len(trip.new.intersection(c.magazine)) if trip else None])
                if done[i] is not None:
                    done[i].update(slot=i, layout=slot.cycle_v2_stats["fuel_layout"])
                    print("RETURN_RESULT", json.dumps(done[i]), flush=True)
                    actions[i] = PARK
            if all(item is not None for item in done):
                return dict(seed=seed, summary=results(done), episodes=done, paths=paths)
            obs, rewards, reset, info = env.step(actions)
            if np.any(reset) or info["unhealthy"] or not np.isfinite(rewards).all():
                raise RuntimeError("Lost continuity of the loaded return")
            if tick % 20 == 0:
                print("RETURN_STEP", tick, [len(s.controller.magazine) for s in env.slots], flush=True)
    raise RuntimeError("Incomplete return pilot")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resume", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--straight-exit", action="store_true")
    args = p.parse_args()
    if args.num_envs < 2 or args.num_envs % 2:
        p.error("An even number of fields is required")
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    check_commit(starting=True, assessment_fields=args.num_envs)
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    app = SimulationApp(dict(headless=True, multi_gpu=False, extra_args=list(CAMERA_KIT_ARGS)))
    try:
        from scripts.rl.train_spatial import environment_config, contract
        from frc_rebuilt.rl.spatial_model import SpatialPolicy
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv
        import torch
        torch.set_num_threads(4)
        cfg = environment_config("sustained_collect", 7511, args.num_envs)
        cfg.stage_d_opener_span_s = 36.
        cfg.defer_usd = True
        cfg.balanced_collection_layouts = True
        env = VecCompetitionEnv(cfg)
        try:
            if env.fuel_per_env != 504 or len(env.cameras) != 4 * args.num_envs:
                raise RuntimeError("Expected all 504 physical balls and four cameras per field")
            saved = torch.load(args.resume, weights_only=True, map_location="cpu")
            if saved["contract"] != contract():
                raise ValueError("Incompatible field, cameras or policy")
            model = SpatialPolicy().to("cuda")
            model.load_state_dict(saved["policy"], strict=True)
            steps = saved["steps"]
            del saved
            print("RETURN_START", steps, env.fuel_per_env, len(env.cameras), flush=True)
            result = rollout(env, model, "cuda", args.seed, straight_exit=args.straight_exit)
            result.update(steps=steps, checkpoint=str(args.resume), driver="bump_baseline",
                          straight_exit=args.straight_exit)
            with (args.out / "return.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
            print("RETURN_COMPLETE", json.dumps(result["summary"]), flush=True)
        finally:
            env.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()
