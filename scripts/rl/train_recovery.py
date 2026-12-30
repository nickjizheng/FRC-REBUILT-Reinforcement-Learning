"""Local PPO for event-driven recovery. Both original driving networks stay frozen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.rl.return_score import launch, play, summarize
from frc_rebuilt.rl.drive_recovery import Recovery


def schedule(batches, start_seed):
    # Begin with historical collection and return failures, then fresh fields.
    warm = [(8206, False), (12101, True), (12104, True), (12105, False)]
    tests = [(9471, True), (18403, False), (18404, True), (18405, False)]
    if batches < 1 or start_seed < 0 or any(
            start_seed <= seed < start_seed + batches for seed, _ in tests):
        raise ValueError("Training must use seeds separate from evaluation")
    for i in range(batches):
        seed, assisted = warm[i] if i < len(warm) else (start_seed+i, i % 3 == 1)
        yield f"train_{i+1:03d}", seed, assisted
    for i, (seed, assisted) in enumerate(tests):
        yield f"baseline_{i:02d}", seed, assisted
        yield f"evaluation_{i:02d}", seed, assisted


def totals(rows):
    result = summarize(rows)
    for phase in ("collect", "return"):
        events = [e for r in rows for e in r["recoveries"] if e["phase"] == phase]
        result[phase+"_decisions"] = len(events)
        result[phase+"_interventions"] = sum(e["choice"] != 0 for e in events)
        stalled = [r for r in rows if any(e["phase"] == phase for e in r["recoveries"])]
        result[phase+"_stalled_trials"] = len(stalled)
        result[phase+"_recovered"] = sum(int(r["handoff" if phase=="collect" else "return_success"])
                                         for r in stalled)
    return result


def load_drivers(args):
    import torch
    from scripts.rl.train_spatial import contract
    from frc_rebuilt.rl.spatial_model import SpatialPolicy
    from frc_rebuilt.rl.return_ppo import ReturnPolicy

    saved = torch.load(args.collector, map_location="cpu", weights_only=True)
    previous = torch.load(args.navigator, map_location="cpu", weights_only=True)
    identity = contract()
    if (previous["contract"] != identity or saved["contract"] != identity
            or previous["steps"] != saved["steps"]
            or Path(previous["collector"]).resolve() != args.collector.resolve()):
        raise ValueError("Return and collection checkpoints do not match")
    collector, navigator = SpatialPolicy(), ReturnPolicy()
    collector.load_state_dict(saved["policy"], strict=True)
    navigator.load_state_dict(previous["model"], strict=True)
    for driver in (collector, navigator):
        driver.eval().requires_grad_(False)
    origin = dict(collector=str(args.collector), navigator=str(args.navigator),
                  steps=saved["steps"], return_update=previous["update"],
                  contract=identity, recovery_version=1)
    return collector, navigator, origin


def run(args, env):
    import torch
    from frc_rebuilt.rl.recovery_ppo import RecoveryPolicy, decide, update

    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    collector, navigator, origin = load_drivers(args)
    collector.to("cuda")
    policy = RecoveryPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=.0015)
    counts = {"collect": 0, "return": 0}
    done = updates = 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (saved["origin"] != origin or saved["seed"] != args.seed
                or args.batches < saved["batch"]):
            raise ValueError("Mismatched recovery resume")
        done, updates, counts = saved["batch"], saved["updates"], saved["samples"]
        policy.load_state_dict(saved["policy"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
    print("RECOVERY_READY", json.dumps(origin), env.fuel_per_env, len(env.cameras), flush=True)
    for i, (label, seed, assisted) in enumerate(schedule(args.batches, args.seed), 1):
        if i <= done:
            continue
        training = label.startswith("train_")
        policy.train(training)
        actor = None if label.startswith("baseline_") else (
            lambda x: decide(policy, x, explore=training))
        workers = [Recovery(actor) for _ in env.slots]
        print("BATCH_START", label, seed, "straight_exit", assisted, flush=True)
        attempts = play(env, collector, navigator, seed, False, assisted, args.out,
                        recovery=workers)
        episodes = [a.result for a in attempts]
        report = dict(batch=label, seed=seed, training=training, straight_exit=assisted,
                      **totals(episodes))
        if training:
            trajectories = [rows for w in workers for rows in w.rows.values()]
            metrics = update(policy, opt, trajectories)
            for key in counts:
                counts[key] += sum(len(w.rows[key]) for w in workers)
            if metrics["samples"] != report["collect_decisions"] + report["return_decisions"]:
                raise RuntimeError("Missing recovery training samples")
            updates += int(metrics["samples"] > 0)
            report.update(ppo=metrics, updates=updates, samples=counts)
            tmp = args.out / "snapshot.tmp"
            torch.save(dict(origin=origin, batch=i, seed=args.seed, updates=updates,
                            samples=counts, policy=policy.state_dict(),
                            optimizer=opt.state_dict(), rng=torch.get_rng_state()), tmp)
            tmp.replace(args.out / f"{label}.pt")
        with (args.out / f"{label}.json").open("x") as f:
            json.dump(dict(summary=report, episodes=episodes, paths=[a.path for a in attempts]),
                      f, allow_nan=False)
        with (args.out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(report, allow_nan=False)+"\n")
        print("BATCH_DONE", json.dumps(report, allow_nan=False), flush=True)
    print("RECOVERY_COMPLETE", updates, counts, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collector", required=True, type=Path)
    p.add_argument("--navigator", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--batches", type=int, default=24)
    p.add_argument("--seed", type=int, default=15100)
    p.add_argument("--num-envs", type=int, default=4)
    args = p.parse_args()
    if args.num_envs < 2 or args.num_envs % 2:
        p.error("Use paired official and randomized fields")
    list(schedule(args.batches, args.seed))
    launch(args, run)


if __name__ == "__main__":
    main()
