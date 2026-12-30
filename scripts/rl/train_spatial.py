"""Local, single-process four-camera collection curriculum and recurrent PPO."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
TEMPLATE = ROOT / "assets/rl/env_template_contact.usd"


DRILLS = ("trench_collect", "sustained_collect")
TRENCH_STARTS = ("full", *DRILLS)


def environment_config(stage, seed, num_envs):
    from frc_rebuilt.rl.vec_env import VecEnvCfg

    match = stage in TRENCH_STARTS
    drill = stage in DRILLS
    sustained = stage == "sustained_collect"
    return VecEnvCfg(
        template_usd=str(TEMPLATE), num_envs=num_envs, seed=seed,
        cameras=True, surround_observation=True, spatial_collection=True, spatial_only=True,
        stagec_v2=True, cycle_v2_reset_modes=("trench_collect" if drill else stage,), stage_d=match,
        sustained_collection=sustained,
        stage_d_preload=match,
        stage_d_first_inactive="rules", sandbox_scoring=not match,
        spawn_under_trench=match, trench_start_jitter=num_envs > 1 and not drill,
        lock_storage_extended=not match,
        episode_len_s=160. if match else {"collect": 10., "return": 20., "postdump": 20.}[stage],
        stage_d_opener_span_s=20. if sustained else 12. if drill else 30.,
        cycle_v2_ramp_bonus=0. if drill else 6.,
        cycle_v2_target_load=15, cycle_v2_reserve_batches=1,
        dump_on_press=True, collect_reward_weight=.3, proprio_noise_std=0.,
    )


def pair_summary(left, right):
    """At +90 degrees, left of the robot is negative field X."""
    left, right = np.asarray(left), np.asarray(right)
    if (left.ndim != 1 or not left.size or left.shape != right.shape
            or not np.isfinite([left, right]).all()):
        raise ValueError("Expected matched, finite steering pairs")
    a, b = left < -.05, right > .05
    return dict(pairs=len(left), correct=int(a.sum() + b.sum()),
                both_correct=int((a & b).sum()), mean_right_minus_left=float((right-left).mean()))


def contract():
    from frc_rebuilt.competition_robot import (
        PHYSICS_CONTRACT, CAMERA_RIG_REVISION, CAMERA_SURROUND_REVISION,
    )
    with TEMPLATE.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(policy="spatial_ppo_v1", physics=PHYSICS_CONTRACT, rig=CAMERA_RIG_REVISION,
                sensors=CAMERA_SURROUND_REVISION, template=digest)


def capture(env, directory, count, pairs, seed):
    """Real reset observations. Paired probes are isolated from fitting."""
    from frc_rebuilt.rl.surround_policy import pack_surround

    for split, size in (("train", count), ("probe", pairs)):
        frames, states = [], []
        for i in range(size):
            for side in (("random",) if split == "train" else ("left", "right")):
                env.cfg.spatial_layout = side
                env.rng = np.random.default_rng([seed, int(split == "probe"), i])
                obs = env.reset_slots([0])
                frame = pack_surround(obs["surround"])[0]
                if not frame[4].any():
                    raise RuntimeError("No visible surfaces")
                frames.append(frame)
                states.append(obs["proprio"][0].copy())
            if (i+1) % 16 == 0:
                print("Captured", split, i+1, flush=True)
        if split == "probe":
            np.testing.assert_allclose(np.asarray(states)[::2, :4],
                                       np.asarray(states)[1::2, :4], atol=.001)
        np.savez_compressed(directory / (split + ".npz"), frames=frames, state=states,
                            contract=json.dumps(contract()), seed=seed)


def save(path, model, optimizer, identity, steps, updates):
    """Atomic replace inside this run only. Live simulation state is never pickled."""
    import torch
    tmp = path.with_suffix(".tmp")
    torch.save(dict(contract=identity, policy=model.state_dict(), optimizer=optimizer.state_dict(),
                    steps=steps, updates=updates, rng=torch.get_rng_state(),
                    cuda_rng=(torch.cuda.get_rng_state() if model.log_std.is_cuda else None)), tmp)
    tmp.replace(path)


def load(path, model, optimizer, identity):
    """Weight-only initialization discards optimizer, counters and random state."""
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("contract") != identity:
        raise ValueError("Expected matching spatial policy, cameras, physics and template")
    model.load_state_dict(ckpt["policy"], strict=True)
    if optimizer is None:
        return 0, 0
    optimizer.load_state_dict(ckpt["optimizer"])
    torch.set_rng_state(ckpt["rng"])
    if model.log_std.is_cuda and ckpt["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
    return ckpt["steps"], ckpt["updates"]


def record(out, **row):
    line = json.dumps(row, allow_nan=False, default=str)
    print(line, flush=True)
    with (out / "metrics.jsonl").open("a", encoding="utf8") as f:
        f.write(line + "\n")


def robot_status(state):
    """Log measured field pose and mechanism state from the actor observation."""
    return dict(x_m=float(state[0]*8), y_m=float(state[1]*8),
                yaw_deg=float(np.degrees(np.arctan2(state[2], state[3]))),
                clock_s=float(state[7]*160), load=round(float(state[8]*8)),
                intake=bool(state[9]), storage=float(state[10]),
                shots=round(float(state[13]*20)), scored=round(float(state[14]*20)))


def learner(args):
    import torch
    from frc_rebuilt.rl.spatial_model import SpatialPolicy

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = SpatialPolicy().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5)
    steps = updates = 0
    identity = contract()
    if args.init or args.resume:
        steps, updates = load(args.init or args.resume, model,
                              optimizer if args.resume else None, identity)
    record(args.out, contract=identity, parameters=sum(p.numel() for p in model.parameters()),
           steps=steps, updates=updates, effective_lr=optimizer.param_groups[0]["lr"])
    return model, optimizer, identity, steps, updates


def bootstrap_step(model, optimizer, data):
    import torch
    from frc_rebuilt.rl.spatial_ppo import auxiliary_loss

    frames, state, *targets = data
    mean, _, logits, _ = model(frames, state, model.initial_memory(len(frames), state.device))
    visual, guide = auxiliary_loss(mean, logits, state, *targets)
    optimizer.zero_grad(set_to_none=True)
    (.35 * visual + 3. * guide).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return dict(density=float(visual.detach()), imitation=float(guide.detach()))


def probe(model, frames, state):
    """Reset history, clamp both members to identical proprioception, disable exploration."""
    import torch

    if len(state) == 0 or len(state) % 2:
        raise ValueError("Need left/right pairs")
    fixed = state[::2].repeat_interleave(2, dim=0)
    with torch.no_grad():
        h = model.initial_memory(len(frames), state.device)
        x = model(frames, fixed, h)[0].tanh()[:, 0].cpu().numpy()
    return pair_summary(x[::2], x[1::2])


def bootstrap(args):
    import torch
    from frc_rebuilt.rl.spatial_targets import collection_targets

    model, opt, identity, steps, updates = learner(args)

    def read(split):
        with np.load(args.data / (split + ".npz"), allow_pickle=False) as dataset:
            if json.loads(str(dataset["contract"])) != identity:
                raise ValueError("Capture does not match camera and field contract")
            return dataset["frames"], dataset["state"]

    frames, states = read("train")
    # Reflect the reconstructed metric image, then regenerate drive targets
    # in field coordinates. No pixel shifts relative to the measured pose.
    frames = np.concatenate((frames, frames[:, :, :, ::-1]))
    states = np.concatenate((states, states))
    targets = collection_targets(frames, states)
    if not np.any(targets[-1] > 0):
        raise ValueError("No confident visible fuel patches available for imitation")
    data = tuple(torch.as_tensor(x, device=args.device) for x in (frames, states, *targets))
    test = tuple(torch.as_tensor(x, device=args.device) for x in read("probe"))
    record(args.out, before=probe(model, *test), confident=float((targets[-1] > 0).mean()))
    for k in range(args.updates):
        indices = torch.randint(len(states), (args.batch,), device=args.device)
        losses = bootstrap_step(model, opt, tuple(x[indices] for x in data))
        if k == 0 or (k+1) % 50 == 0:
            record(args.out, update=updates+k+1, **losses)
    save(args.out / "latest.pt", model, opt, identity, steps, updates+args.updates)
    record(args.out, after=probe(model, *test))
    print("SPATIAL_PASS bootstrap", flush=True)


def evaluate(args, env, model):
    """Fresh memory per trial. No training targets, exploration or optimizer updates."""
    import torch
    from frc_rebuilt.rl.spatial_ppo import History, choose, inputs

    model.eval()
    rows = []
    sides = ("left", "right") if args.paired else ("random",)
    for i in range(args.episodes):
        for side in sides:
            env.cfg.spatial_layout = side
            env.rng = np.random.default_rng([args.seed, 2, i])
            obs = env.reset_slots([0])
            if args.stage in TRENCH_STARTS:
                record(args.out, episode=i, match_start=robot_status(obs["proprio"][0]))
            history, peak = None, len(env.slots[0].controller.magazine)
            terminal = None
            limit = args.eval_steps or round(env.cfg.episode_len_s * 10) + 1
            for k in range(limit):
                frames, state = inputs(obs, args.device)
                row, actions = choose(model, frames, state, history, explore=False)
                if k == 0:
                    first = actions[0, :3].tolist()
                obs, _, done, info = env.step(actions)
                if done[0]:
                    terminal = info["episode_stats"][0]
                    peak = max(peak, terminal["final_magazine"])
                    break
                history = History(row.memory, state, torch.as_tensor(done, device=args.device))
                peak = max(peak, len(env.slots[0].controller.magazine))
            data = dict(episode=i, layout=side, first_drive=first, peak_load=peak, ticks=k+1,
                        terminal=terminal, unhealthy=bool(info["unhealthy"]))
            rows.append(data)
            record(args.out, **data)
    record(args.out, summary=evaluation_summary(rows, args.paired))


def evaluation_summary(rows, paired):
    healthy = [r for r in rows if not r["unhealthy"]]
    finished = [r["terminal"] for r in healthy if r["terminal"]]
    summary = dict(trials=len(rows), healthy=len(healthy), completed=len(finished),
                   mean_peak_load=float(np.mean([r["peak_load"] for r in healthy])) if healthy else None,
                   mean_score=float(np.mean([t["scored"] for t in finished])) if finished else None)
    summary["successes"] = sum(t["terminal_reason"] == "skill_success" for t in finished)
    if finished and all(t.get("sustained_collection") for t in finished):
        from scripts.rl.monitor_spatial import collection_summary
        summary["collection"] = collection_summary(finished)
        summary["successes"] = summary["collection"]["reached_15"]
    if paired:
        left, right = ({r["episode"]: r["first_drive"][0] for r in healthy if r["layout"] == s}
                       for s in ("left", "right"))
        keys = sorted(left.keys() & right.keys())
        summary["excluded_pairs"] = len(rows) // 2 - len(keys)
        summary["first_drive"] = pair_summary(
            [left[i] for i in keys], [right[i] for i in keys]
        ) if keys else None
    return summary


def guide_weight(steps, decay_steps):
    return max(0., 1. - steps / decay_steps) if decay_steps else 0.


def train(args, env, model, opt, identity, steps, updates):
    """On-policy updates. Start a fresh episode and blank memory on process restart."""
    import torch
    from frc_rebuilt.rl.spatial_ppo import History, Transition, choose, inputs, update

    rehearsal = None
    if args.stage == "sustained_collect":
        if args.data:
            from frc_rebuilt.rl.spatial_rehearsal import Rehearsal
            rehearsal = Rehearsal(args.data, identity, args.device)
            record(args.out, step=steps, steering_probe=rehearsal.probe(model))
        if not args.resume:
            # Narrow drive exploration on transfer. Resume preserves learned noise.
            with torch.no_grad():
                model.log_std[:3].clamp_(max=-1.05)
    env.rng = np.random.default_rng([args.seed, 3, steps])
    obs = env.reset_slots(range(args.num_envs))
    if args.stage in TRENCH_STARTS:
        for slot, state in enumerate(obs["proprio"]):
            record(args.out, step=steps, slot=slot, match_start=robot_status(state))
    history = None
    model.train()
    for k in range(args.updates):
        start = time.perf_counter()
        rows = []
        for _ in range(args.steps):
            frames, state = inputs(obs, args.device)
            decision, actions = choose(model, frames, state, history, explore=True)
            obs, reward, done, info = env.step(actions)
            for slot, event in info["episode_stats"].items():
                record(args.out, step=steps + (len(rows)+1)*args.num_envs, slot=slot, episode=event)
                if args.stage in TRENCH_STARTS:
                    record(args.out, step=steps + (len(rows)+1)*args.num_envs, slot=slot,
                           match_start=robot_status(obs["proprio"][slot]))
            if info["unhealthy"] or not np.isfinite(reward).all():
                raise RuntimeError("Discarding unhealthy rollout before optimization")
            reset = torch.tensor(done, device=args.device, dtype=torch.bool)
            history = History(decision.memory, state, reset)
            rows.append(Transition(frames, state, decision,
                                   torch.tensor(reward * .1, device=args.device), reset))
        # The final observation is consumed by the next rollout. Do not
        # overwrite its history with the bootstrap forward pass.
        frames, state = inputs(obs, args.device)
        last, _ = choose(model, frames, state, history, explore=False)
        rollout_end = time.perf_counter()
        weight = guide_weight(steps, args.guide_steps)
        metrics = update(model, opt, rows, last.value, seq_len=args.seq_len,
                         epochs=args.epochs, imitation=weight,
                         trench_collect=args.stage in DRILLS, rehearsal=rehearsal)
        if state.is_cuda:
            torch.cuda.synchronize(state.device)
        end = time.perf_counter()
        if args.stage in TRENCH_STARTS:
            metrics["robots"] = [robot_status(s) for s in obs["proprio"]]
        steps += args.num_envs * args.steps
        updates += 1
        record(args.out, update=updates, steps=steps, guide_weight=weight,
               mean_reward=float(torch.stack([r.reward for r in rows]).mean()) * 10.,
               rollout_s=rollout_end-start, learn_s=end-rollout_end,
               steps_per_s=args.num_envs*args.steps/(end-start), **metrics)
        stop = args.validation_seed is not None and (args.out.parent / "STOP").exists()
        if stop or (k+1) % args.save_every == 0 or k+1 == args.updates:
            if rehearsal is not None:
                record(args.out, step=steps, steering_probe=rehearsal.probe(model))
            save(args.out / "latest.pt", model, opt, identity, steps, updates)
        if stop:
            print("SUSTAINED_STOP", steps, flush=True)
            return
    if args.validation_seed is not None:
        validate_checkpoint(args, env, model, steps)


def validate_checkpoint(args, env, model, steps):
    from scripts.rl.validate_collection import validate_collection
    print("VALIDATION_START", steps, flush=True)
    check = validate_collection(env, model, args.device, args.validation_seed)
    check["steps"] = steps
    with (args.out / "validation.json").open("x") as f:
        f.write(json.dumps(check, indent=2, allow_nan=False))
    print("VALIDATION_PASS", json.dumps(check["summary"]), flush=True)


def online(args, env):
    model, opt, identity, steps, updates = learner(args)
    if args.mode == "validate":
        validate_checkpoint(args, env, model, steps)
    elif args.mode == "evaluate":
        evaluate(args, env, model)
    else:
        train(args, env, model, opt, identity, steps, updates)


def run_isaac(args):
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "multi_gpu": False, "extra_args": list(CAMERA_KIT_ARGS)})
    try:
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv

        cfg = environment_config(args.stage, args.seed, args.num_envs)
        cfg.defer_usd = args.defer_usd
        env = VecCompetitionEnv(cfg)
        try:
            print("SPATIAL_RUNTIME", dict(fields=len(env.slots), cameras=len(env.cameras),
                  fuel_per_field=env.fuel_per_env, defer_usd=args.defer_usd,
                  physics_device=env.sim.device, learner_device=args.device), flush=True)
            env.cfg.spatial_distractors = args.competing
            if args.mode == "capture":
                capture(env, args.out, args.samples, args.pairs, args.seed)
            else:
                online(args, env)
        finally:
            env.close()
        print("SPATIAL_PASS", args.mode, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        print("SPATIAL_FAILED", flush=True)
        raise
    finally:
        app.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["capture", "bootstrap", "train", "evaluate", "validate"])
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--stage", choices=["collect", "return", "postdump", *TRENCH_STARTS],
                   help="Default: full trench match. Capture and paired probes use collect.")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--defer-usd", action="store_true",
                   help="Update USD at render boundaries while preserving every physics tick")
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--pairs", type=int, default=16)
    p.add_argument("--episodes", type=int, default=4, help="Evaluation episodes per layout")
    p.add_argument("--eval-steps", type=int, default=0, help="Optional evaluation time limit in ticks")
    p.add_argument("--paired", action="store_true", help="Evaluate mirrored fuel at identical starts")
    p.add_argument("--competing", action="store_true", help="Keep a smaller patch on the opposite side")
    p.add_argument("--data", type=Path, help="Directory made by capture")
    p.add_argument("--validation-seed", type=int,
                   help="End a sustained training block with one balanced deterministic batch")
    p.add_argument("--updates", type=int, default=100)
    p.add_argument("--steps", type=int, default=64, help="Policy ticks per field per rollout")
    p.add_argument("--seq-len", type=int, default=8, help="Recurrent gradient unroll length")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--guide-steps", type=int, default=5000, help="Imitation fades to zero over this many transitions")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--lr", type=float, default=3e-5)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--init", type=Path, help="Transfer weights, start a new optimizer")
    source.add_argument("--resume", type=Path, help="Restore optimizer and counters at new episodes")
    args = p.parse_args(argv)
    if args.stage is None:
        args.stage = "collect" if args.mode in ("capture", "bootstrap") or args.paired else "full"
    if args.competing and not (args.paired or args.mode == "capture"):
        p.error("Competing patches apply only to paired probes")
    if args.mode == "validate" and (args.resume is None or args.validation_seed is None):
        p.error("Standalone validation requires --resume and --validation-seed")
    if args.validation_seed is not None and (
            args.mode not in ("train", "validate") or args.stage != "sustained_collect" or
            args.num_envs % 2 or args.validation_seed < 0):
        p.error("Balanced validation requires sustained_collect and an even field count")
    if args.steps < 2 or min(args.epochs, args.save_every, args.seq_len) < 1 or args.guide_steps < 0:
        p.error("Invalid rollout or guidance schedule")
    if args.paired and (args.mode != "evaluate" or args.stage != "collect"):
        p.error("Use --paired only for collection evaluation")
    if args.mode == "evaluate" and (args.num_envs != 1 or args.episodes < 1 or args.eval_steps < 0):
        p.error("Evaluation needs one field and positive episode count")
    if min(args.updates, args.batch, args.num_envs) < 1 or not 0 < args.lr < 1:
        p.error("Invalid training dimensions or learning rate")
    if args.mode == "bootstrap" and not args.data:
        p.error("bootstrap needs --data from capture")
    if args.mode == "capture" and (args.stage != "collect" or args.num_envs != 1
                                  or min(args.pairs, args.samples) <= 0):
        p.error("capture requires one collection field and positive sample/pair counts")
    return args


def main():
    args = parse_args()
    if args.mode == "validate":
        from frc_rebuilt.rl.auxiliary_memory import check_commit
        check_commit(starting=True, assessment_fields=args.num_envs)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if args.mode == "bootstrap":
        bootstrap(args)
    else:
        run_isaac(args)


if __name__ == "__main__":
    main()
