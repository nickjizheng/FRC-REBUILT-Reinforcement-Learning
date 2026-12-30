"""Train a separate PPO steering correction for the loaded bump and score drill."""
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

from scripts.rl.return_pilot import PARK, ReturnTrip, align_exit, request_return
from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.cycle_v2 import CyclePhase


def enter_return(cycle, magazine, preloads):
    new = cycle.qualified_ids.intersection(magazine) - preloads
    if not new or cycle.phase is not CyclePhase.COLLECT or not cycle.latched:
        raise ValueError("Expected physical pickups during the latched collection drill")
    # Only this pilot ends sustained collection explicitly. The normal cycle
    # machine still detects HOME, arms SCORE and tracks the physical dump.
    cycle._set_phase(CyclePhase.RETURN)
    return new


def shot_action(slot, *, crossed):
    cmd = PARK.copy()
    c = slot.controller
    if (crossed and slot.cycle_v2.phase is CyclePhase.SCORE and c.magazine
            and stage_d.blue_hub_eligible(slot.clock_s, slot.stage_d_first_inactive)
            and c.solve_auto_aim("blue")["valid"]):
        # A valid request starts auto-aim. The existing feeder waits for
        # alignment, spin-up, acceptable tilt, chassis speed and angular rate.
        cmd[5] = 1.
    return cmd


class FlightCredit:
    """One payment per new handoff ball in the robot's verified score ledger."""
    def __init__(self, new, preloads, start_tick):
        self.new = set(new) - set(preloads)
        self.preloads = set(preloads)
        self.start_tick = start_tick
        self.empty_since = None
        self.paid = set()
        self.preload_scores = set()

    def observe(self, tick, verified):
        self.preload_scores.update(self.preloads.intersection(verified))
        fresh = self.new.intersection(verified) - self.paid
        self.paid.update(fresh)
        return len(fresh) * .995 ** (tick - self.start_tick)

    def finished(self, tick, remaining, in_flight):
        if remaining or in_flight:
            self.empty_since = None
        elif self.empty_since is None:
            self.empty_since = tick
        return (tick - self.start_tick >= 120 or
                (self.empty_since is not None and tick - self.empty_since >= 8))


def features(trip, state, base, seconds):
    """Normalized pose, velocity, load, latched route and nominal steering."""
    x, y = state[:2] * 8
    return np.asarray([*state[:7], state[8] / 8, trip.lane / 2,
                       (trip.lane - x) / 4, (-5.1 - y) / 8,
                       float(trip.committed), (seconds - trip.start) / 13, *base[:3]],
                      dtype=np.float32)


def apply_correction(base, delta):
    action = base.copy()
    action[:3] = np.clip(base[:3] + delta, -1., 1.)
    return action


def route_distance(trip, state):
    x, y = state[:2] * 8
    return math.hypot(trip.lane - x, max(0., y + 5.1))


def append_reward(trajectory, reward):
    sample, previous = trajectory[-1]
    trajectory[-1] = sample, previous + float(reward)


class Attempt:
    """One uninterrupted collection, return and shooting episode."""
    def __init__(self, index, layout, preloads):
        self.index, self.layout, self.preloads = index, layout, set(preloads)
        self.trip = self.flight = self.arrival = self.result = None
        self.rows = []
        self.path = []
        self.previous_distance = None
        self.first_score_s = None

    def finish(self, slot, tick):
        c = slot.controller
        verified = len(slot.custody.ever_scored)
        if verified > c.shots_fired or verified > slot.router.scored["blue"]:
            raise RuntimeError("Inconsistent launch attribution")
        self.result = dict(slot=self.index, layout=self.layout,
                           duration_s=tick / 10, handoff=self.trip is not None,
                           first_score_s=self.first_score_s,
                           shots=int(c.shots_fired), verified=verified,
                           blue=int(slot.router.scored["blue"]),
                           scored_new=len(self.flight.paid) if self.flight else 0,
                           scored_preloads=len(self.flight.preload_scores) if self.flight else 0,
                           remaining=len(c.magazine), reward=sum(v for _,v in self.rows))
        if self.trip is not None:
            report = self.arrival or self.trip.report(c.magazine, tick / 10)
            self.result.update(report)
            self.result["return_success"] = self.result.pop("success")
        else:
            self.result.update(crossed=False, return_success=False, loaded=len(c.magazine))
        print("TRIP_DONE", json.dumps(self.result, allow_nan=False), flush=True)
        return PARK.copy()

    def act(self, slot, state, tick, model, explore):
        """Return None when the frozen collector still owns this field."""
        if self.result is not None:
            return PARK.copy()
        seconds = tick / 10
        c = slot.controller
        if self.flight is None and (c.shots_fired or slot.custody.ever_scored):
            raise RuntimeError("Launch before a verified home crossing")
        if self.trip is None:
            if request_return(state, seconds):
                ids = enter_return(slot.cycle_v2, c.magazine, self.preloads)
                self.trip = ReturnTrip(seconds, float(state[0]) * 8, c.magazine, ids)
            elif tick >= 200:
                return self.finish(slot, tick)
            else:
                return None

        if self.flight is None:
            trip = self.trip
            trip.measure(state, c.chassis_pose()[0][2])
            distance = route_distance(trip, state)
            if self.rows:
                append_reward(self.rows, .15 * (self.previous_distance - distance) - .005)
            if trip.crossed:
                # Freeze the crossing and load before the first aim manoeuvre.
                self.arrival = trip.report(c.magazine, seconds)
                self.flight = FlightCredit(trip.new, self.preloads, tick)
                append_reward(self.rows, 1.)
            elif tick - round(trip.start*10) >= 130:
                return self.finish(slot, tick)
            else:
                from frc_rebuilt.rl.return_ppo import decide
                base = trip.drive(state)
                if np.array_equal(base, PARK):
                    self.previous_distance = distance
                    return base
                features_now = features(trip, state, base, seconds)
                delta, sample = decide(model, features_now, explore=explore)
                self.rows.append((sample, 0.))
                self.previous_distance = distance
                return apply_correction(base, delta)

        # No policy samples while the physical auto-aim and feeder own the
        # robot. Discount delayed scores back to the last controllable step.
        flight = self.flight
        scored = slot.custody.ever_scored
        if scored and self.first_score_s is None:
            self.first_score_s = seconds
        append_reward(self.rows, flight.observe(tick, scored))
        if flight.finished(tick, len(c.magazine), bool(slot.custody.launches.airborne)):
            return self.finish(slot, tick)
        if tick - flight.start_tick >= 100:
            return PARK.copy()
        return shot_action(slot, crossed=bool(self.arrival["crossed"]))


def summarize(episodes):
    fields = ("handoff", "crossed", "return_success", "shots", "verified",
              "scored_new", "scored_preloads")
    totals = {key: sum(int(e[key]) for e in episodes) for key in fields}
    return dict(trials=len(episodes), **totals,
                mean_scored_new=totals["scored_new"] / len(episodes))


def play(env, collector, policy, seed, explore, assisted, out, *, recovery=None):
    import torch
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    from frc_rebuilt.rl.spatial_ppo import choose, inputs, History

    env.rng = np.random.default_rng([seed, 2])
    n = len(env.slots)
    obs = env.reset_slots(range(n))
    attempts = []
    for i, slot in enumerate(env.slots):
        layout = slot.cycle_v2_stats["fuel_layout"]
        if (len(slot.controller.magazine) != 8 or slot.router.sandbox or
                layout != ("random" if i % 2 else "official")):
            raise RuntimeError("Unexpected staging, preload or score mode")
        attempts.append(Attempt(i, layout, slot.controller.magazine))
    history = None
    for tick in range(454):
        if tick % 10 == 0:
            check_commit()
            if (out / "STOP").exists():
                raise InterruptedError("Stop requested")
        if any(a.trip is None and a.result is None for a in attempts):
            frames, state = inputs(obs, "cuda")
            with torch.no_grad():
                row, commands = choose(collector, frames, state, history, explore=False)
            history = History(row.memory, state, torch.zeros(n, dtype=torch.bool, device="cuda"))
            if assisted:
                align_exit(obs["proprio"], commands)
        else:
            commands = np.tile(PARK, (n, 1))
        for i, (attempt, slot) in enumerate(zip(attempts, env.slots)):
            s = obs["proprio"][i]
            if attempt.result is not None:
                commands[i] = PARK
                continue
            if not np.isfinite(s).all():
                raise RuntimeError("Nonfinite robot state")
            act = attempt.act(slot, s, tick, policy, explore and recovery is None)
            if act is not None:
                commands[i] = act
            phase = "shoot" if attempt.flight else "return" if attempt.trip else (
                "exit" if slot.cycle_v2.phase is CyclePhase.LEAVE else "collect")
            if recovery is not None:
                # The recovery actor observes onboard data only. The count of
                # qualified IDs measures the outcome for the training reward.
                held = len((set(slot.controller.magazine) - attempt.preloads)
                           & slot.cycle_v2.qualified_ids)
                worker = recovery[i]
                before = len(worker.events)
                commands[i] = worker.step("done" if attempt.result else phase, s, commands[i],
                                          obs["surround"][i], tick, attempt.trip, held)
                if len(worker.events) != before:
                    print("RECOVERY", i, json.dumps(worker.events[-1]), flush=True)
                if attempt.result is not None:
                    worker.finish(attempt.result)
                    attempt.result["recoveries"] = worker.events
            attempt.path.append([tick / 10, phase, *[round(float(v)*8, 4) for v in s[:2]],
                                 len(slot.controller.magazine), int(slot.controller.shots_fired),
                                 len(slot.custody.ever_scored), *commands[i].tolist()])
        if all(a.result is not None for a in attempts):
            return attempts
        obs, reward, reset, info = env.step(commands)
        if info["unhealthy"] or np.any(reset) or not np.isfinite(reward).all():
            raise RuntimeError("Invalid physics, reset or nonfinite reward")
        if tick % 20 == 0:
            print("TRIP_TICK", tick, [(a.path[-1][1], *a.path[-1][4:7]) for a in attempts], flush=True)
    raise RuntimeError("Pilot exceeded its clock")


def run(args, env):
    import torch
    from scripts.rl.train_spatial import contract
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    from frc_rebuilt.rl.return_ppo import ReturnPolicy, update

    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    saved = torch.load(args.collector, map_location="cpu", weights_only=True)
    identity = contract()
    if saved["contract"] != identity:
        raise ValueError("Collector contract mismatch")
    collector = SpatialPolicy().to("cuda")
    collector.load_state_dict(saved["policy"], strict=True)
    collector.eval().requires_grad_(False)
    origin = dict(collector=str(args.collector), steps=saved["steps"],
                  straight_exit=args.straight_exit, contract=identity)
    del saved
    policy = ReturnPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=.0003)
    print("RETURN_PPO_READY", json.dumps(origin), env.fuel_per_env, len(env.cameras), flush=True)
    samples = 0
    for index in range(0, args.updates + 2):
        training = 1 <= index <= args.updates
        label = (f"update_{index:03d}" if training else "baseline" if index == 0 else "evaluation")
        seed = args.seed + index if training else args.eval_seed
        policy.train(training)
        print("BATCH_START", label, seed, flush=True)
        attempts = play(env, collector, policy, seed, training, args.straight_exit, args.out)
        rows = [a.result for a in attempts]
        report = dict(batch=label, seed=seed, training=training, **summarize(rows))
        if training:
            metrics = update(policy, opt, [a.rows for a in attempts])
            samples += metrics["samples"]
            report.update(ppo=metrics, total_samples=samples)
            tmp = args.out / "snapshot.tmp"
            torch.save(dict(**origin, model=policy.state_dict(), optimizer=opt.state_dict(),
                            update=index, samples=samples, rng=torch.get_rng_state()), tmp)
            tmp.replace(args.out / f"{label}.pt")
        with (args.out / f"{label}.json").open("x") as file:
            json.dump(dict(summary=report, episodes=rows, paths=[a.path for a in attempts]),
                      file, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(report, allow_nan=False) + "\n")
        print("BATCH_DONE", json.dumps(report), flush=True)
    print("RETURN_PPO_COMPLETE", samples, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=12100)
    parser.add_argument("--eval-seed", type=int, default=9471)
    parser.add_argument("--straight-exit", action="store_true")
    args = parser.parse_args()
    if (args.num_envs < 2 or args.num_envs % 2 or args.updates < 1 or
            args.seed < 0 or args.eval_seed < 0 or args.seed < args.eval_seed <= args.seed + args.updates):
        parser.error("Use an even number of fields and a separate evaluation seed")
    launch(args, run)


def launch(args, runner):
    """Shared physical field, camera and stop checks for both return pilots."""
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    check_commit(starting=True, assessment_fields=args.num_envs)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, extra_args=list(CAMERA_KIT_ARGS)))
    try:
        from scripts.rl.train_spatial import environment_config
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv
        cfg = environment_config("sustained_collect", 7511, args.num_envs)
        cfg.stage_d_opener_span_s = 48.
        cfg.balanced_collection_layouts = True
        cfg.defer_usd = True
        env = VecCompetitionEnv(cfg)
        try:
            if (env.fuel_per_env != 504 or len(env.cameras) != 4 * args.num_envs
                    or not cfg.stage_d_mask_ineligible_fire or cfg.stage_d_auto_score_press):
                raise RuntimeError("Unexpected field, sensors or shooting contract")
            runner(args, env)
        except InterruptedError:
            if not (args.out / "STOP").exists():
                raise
            print("RETURN_PPO_STOPPED", flush=True)
        finally:
            env.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()
