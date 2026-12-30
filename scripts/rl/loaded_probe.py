"""Bounded A/B stress test of frozen learned returns under a physical load.

Run one short Isaac process per template. Two fields approach the same crowded
pile from mirrored starts. A fixture drives straight with the intake on until
the measured load crosses the target. Only the subsequent return uses the
frozen policy. No commanded route, synthetic sensor, shot, PPO update or
published match score. Keep failed loads and incomplete attempts separate.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.rl import drive_probe, match_manifest
from scripts.rl.overnight import Driver, PARK
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE
from frc_rebuilt.rl.surround_policy import SURROUND_SHAPE

TEMPLATES = {"v6": ("env_template_contact.usd", drive_probe.V6),
             "v7": ("env_template_contact_v7.usd", drive_probe.V7),
             "v8": GUARDED_TEMPLATE}
DEFAULT_MANIFEST = ROOT / "runs/diagnostics/manifest.json"
SETTLE = drive_probe.SETTLE
FILL_LIMIT = 48


def stage(env, slot, preload):
    """Use the approved LIVE reset slots and no teleports after the first frame."""
    from frc_rebuilt.rl.vec_env import _neutral_floor_ids
    case = drive_probe.Case("loaded", "carpet", 1.52, -2.07, 90, preload, (0., .55, 0.), FILL_LIMIT)
    selected = drive_probe._stage(env, slot, case)
    if slot.index:
        # Reflect the carpet pile too, including gaps for the same preload IDs.
        ids = np.setdiff1d(_neutral_floor_ids(env._fuel_home), selected)
        floor = env._fuel_home[ids].copy()
        floor[:, 0] *= -1
        slot.fuel.set_world_poses(positions=floor, indices=ids)
        slot.controller.sync_magazine(slot.fuel)
    if set(selected) != set(slot.controller.magazine) or slot.router.sandbox:
        raise RuntimeError("Unsafe preload or unexpected scoring setup")
    slot.router.strict_eligibility = True
    slot.router.rng.seed(int(slot.stage_d_episode_seed))
    slot.cycle_v2._set_phase(CyclePhase.COLLECT)
    slot.cycle_v2_progress_phase = CyclePhase.COLLECT
    return selected


def validate(obs, rewards, done, info):
    drive_probe.check_step(obs, rewards, done, info)
    frames = obs["surround"]
    if ("privileged" in obs or obs["proprio"].shape != (2, 30)
            or frames.shape != (2, *SURROUND_SHAPE) or not np.isfinite(frames).all()
            or not frames[:, 4].any(axis=(1, 2)).all()):
        raise RuntimeError("Expected two complete, public surround observations")


class Return:
    """Keep motion measurements and physical IDs out of the actor input."""
    def __init__(self, slot, actor, initial):
        self.driver = Driver(slot, actor, slot.index, "probe", False, 1, pace=actor.pace)
        self.driver.enter("collect", 0)
        self.record = dict(slot=slot.index, initial_ids=initial, measured_load=[])
        self.start = None
        self.finished = False

    def step(self, slot, tick, prop, image, target, ticks):
        if self.finished:
            return PARK.copy()
        s = prop.copy()
        s[27:29] = 0.  # Drop the route-qualified ratio and curriculum load.
        c = slot.controller
        mag = set(c.magazine)
        if int(round(float(s[8])*8)) != len(mag) or c.shots_fired:
            raise RuntimeError("Inventory mismatch or unexpected launch")
        d, r = self.driver, self.record
        r["measured_load"].append(len(mag))
        if tick < SETTLE:
            return PARK.copy()
        if tick == SETTLE:
            r["settled"] = len(mag)
        if self.start is None:
            if len(mag) < target:
                if tick < SETTLE + FILL_LIMIT and s[1]*8 < 1.35:
                    cmd = PARK.copy()
                    cmd[1], cmd[3] = .55, 1.
                    return cmd
                self.finished = True
                r.update(outcome="insufficient_load", end_tick=tick, load=len(mag))
                return PARK.copy()
            if not mag.intersection(slot.cycle_v2.qualified_ids):
                raise RuntimeError("No physical pickup registered")
            self.start, self.ids = tick, mag
            r.update(departure=tick, load=len(mag), departure_ids=sorted(mag),
                     start_xy=(s[:2]*8).tolist(), retained=[])
            # Reproduce the COLLECTION-mode handoff. No forced lane, nominal
            # navigation or recurrent collector output enters this return head.
            d.handoff_x = float(s[0])
            slot.cycle_v2._set_phase(CyclePhase.RETURN)
            d.points.depart(c.magazine)
            d.handoffs = 1
            d.enter("return", tick)
        r["retained"].append(len(self.ids & mag))
        cmd = d.act(slot, s, image, tick, PARK.copy())
        if d.phase == "shoot" or tick >= self.start + ticks:
            self.finished = True
            r.update(outcome="arrived" if d.phase == "shoot" else "timeout",
                     end_tick=tick, end_xy=(s[:2]*8).tolist(), end_load=len(mag),
                     retained_end=len(self.ids & mag), elapsed_s=(tick-self.start)/10,
                     retained_ids=sorted(self.ids & mag), events=d.events)
            return PARK.copy()  # Never apply a fire command, even if the gate opens at arrival.
        if d.phase != "return" or np.any(cmd[5:] > 0):
            raise RuntimeError("Non-return action")
        d.path.append([tick, d.phase, round(float(s[0])*8, 4), round(float(s[1])*8, 4),
                       len(mag), 0, 0, *[round(float(v), 4) for v in cmd]])
        d.motion.append([round(float(v), 5) for v in s[2:7]])
        return cmd


def summarize(path, records):
    """Use only native return ticks for the standard stall and wheel audit."""
    from scripts.rl.match_motion_audit import _slot_report
    with np.load(path, allow_pickle=False) as data:
        for r in records:
            if r["outcome"] == "insufficient_load":
                continue
            i, start, stop = r["slot"], r["departure"], r["end_tick"]
            tr = {key: data[key][start:stop, i] for key in data.files
                  if key not in ("version", "module_order", "tick")}
            if (stop <= start or not np.all(tr["phase"] == "return")
                    or len(tr["phase"]) != stop-start or tr["shots"].any()
                    or not np.array_equal(tr["load_before"], r["measured_load"][start:stop])):
                raise RuntimeError("Bad or incomplete return trace")
            motion = _slot_report(tr, i)
            if any(motion[k] != stop-start for k in ("wheel_ticks", "wheel_pose_ticks", "fuel_ticks")):
                raise RuntimeError("Missing wheel or carpet telemetry")
            r.update(motion=motion, nearby_first=int(tr["fuel_near"][0]),
                     pan_ticks=int(np.sum(tr["fuel_under_pan"] > 0)),
                     peak_tilt_deg=float(tr["tilt_deg"].max()),
                     progress_home_m=r["start_xy"][1] - r["end_xy"][1])
    return records


def trial(args, env, actor, label, progress):
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    from scripts.rl.match_motion_audit import MatchMotionAudit
    env.rng = np.random.default_rng([args.seed, 2])
    initial = [stage(env, s, args.preload) for s in env.slots]
    fields = [Return(s, actor, ids) for s, ids in zip(env.slots, initial, strict=True)]
    trace = MatchMotionAudit()
    # No observation exists before the first physics tick. No model runs at reset.
    obs = None
    try:
        for tick in range(SETTLE + FILL_LIMIT + args.ticks + 1):
            drive_probe.check_stop(args)
            if tick % 10 == 0:
                check_commit()
                print("LOADED_TICK", label, tick, [(f.driver.phase, len(s.controller.magazine))
                      for f, s in zip(fields, env.slots)], flush=True)
                if progress:
                    progress()
            if tick == 0:
                # Capture one regular rendered reset frame at the new pose.
                env._action_frame(render=True)
                obs = env._observe(None)
                validate(obs, np.zeros(2), np.zeros(2), {"unhealthy": []})
            cmd = np.stack([f.step(s, tick, obs["proprio"][i], obs["surround"][i],
                                   args.target, args.ticks)
                            for i, (s, f) in enumerate(zip(env.slots, fields))])
            if all(f.finished for f in fields):
                break
            if not np.isfinite(cmd).all() or np.max(np.abs(cmd)) > 1.00001:
                raise RuntimeError("Invalid drive command")
            trace.before(tick, env.slots, [f.driver for f in fields], obs["proprio"], cmd)
            obs, rewards, done, info = env.step(cmd)
            validate(obs, rewards, done, info)
            trace.after(tick, env.slots, obs["proprio"])
        else:
            raise RuntimeError("Incomplete trial")
    except Exception:
        trace.save_fault_tail(args.out / (label + "_incomplete.npz"))
        raise
    path = args.out / (label + ".npz")
    trace.save(path)
    return summarize(path, [f.record for f in fields])


def frozen(args, label):
    from scripts.rl import match_diagnostic, unified_trial
    import torch
    path = Path(args.source_run) / (label + ".pt")
    match_manifest.check_digest(path, match_manifest.SOURCES[label])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["history"][-1]["label"] != label or ck["origin"]["contract"] != args.contract
            or unified_trial.has_unified(ck["policy"])):
        raise ValueError("Expected the original V5 return policy and sensor contract")
    model = unified_trial.inference(ck["policy"])
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Non-frozen actor")
    actor = match_diagnostic.actor_for(model, args.mode == "sample",
                                      bool(ck["history"][-1].get("turn_recovery")))
    return actor, model, ck["policy"]


def run(args, env, progress=None):
    import torch
    from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES
    drive_probe.check_stop(args)
    match_manifest.check_digest(env.cfg.template_usd, TEMPLATES[args.variant][1])
    if (not args.physx_dispatcher or args.physics_threads != 4 or len(env.slots) != 2
            or len(env.cameras) != 8 or env.fuel_per_env != 504 or not env.cfg.spatial_only
            or tuple(env.camera_names) != tuple(CAMERA_SURROUND_NAMES)
            or os.environ.get("FRC_REQUIRE_VIEW_DEPTH") != "1"):
        raise RuntimeError("Unexpected physics or camera configuration")
    torch.set_num_threads(3)
    result = {}
    for label in args.labels:
        drive_probe.check_stop(args)
        actor, model, original = frozen(args, label)
        torch.manual_seed(args.seed)
        with torch.no_grad():
            fields = trial(args, env, actor, label, progress)
        if any(not torch.equal(t, original[k]) for k, t in model.state_dict().items()):
            raise RuntimeError("Frozen model changed")
        result[label] = fields
        drive_probe.save(args.out / (label + ".json"), fields)
        print("LOADED_RESULT", label, [(r["outcome"], r["load"], r.get("retained_end"),
              r.get("elapsed_s"), r.get("motion", {}).get("stalled_s")) for r in fields], flush=True)
    drive_probe.check_stop(args)
    drive_probe.save(args.out / "summary.json", dict(**args.report, fields=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=TEMPLATES, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=int, nargs="+", choices=(68, 80), default=[68, 80])
    parser.add_argument("--mode", choices=("mean", "sample"), default="mean")
    parser.add_argument("--seed", type=int, default=827130001)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--target", type=int, default=55)
    parser.add_argument("--preload", type=int, default=32)
    args = parser.parse_args()
    if (not 55 <= args.target <= 60 or not 8 <= args.preload <= 32 or not 12 <= args.ticks <= 200
            or len(set(args.source)) != len(args.source) or not 0 <= args.seed < 2**31):
        parser.error("Expected 55–60 target, 8–32 staged, 12–200 return ticks, unique actors and valid seed")
    from scripts.rl import overnight, train_spatial
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    args.out = args.out.resolve()
    args.num_envs = 2
    args.labels = [f"{i:04d}_train" for i in args.source]
    args.source_run = json.loads(args.manifest.read_text(encoding="utf8"))["source_run"]
    check_commit(starting=True)
    drive_probe.check_stop(args)
    args.contract = train_spatial.contract()
    if args.contract["template"] != drive_probe.V6:
        raise ValueError("Expected the original checkpoint contract")
    filename, digest = TEMPLATES[args.variant]
    template = ROOT / "assets/rl" / filename
    match_manifest.check_digest(template, digest)
    args.report = dict(variant=args.variant, template_sha256=digest, source_contract=args.contract,
                       training=False, mode=args.mode, seed=args.seed, horizon_ticks=args.ticks,
                       initial_preload=args.preload, target=args.target,
                       sources={label: match_manifest.SOURCES[label] for label in args.labels})
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f).exists() for f in ("summary.json", "metrics.jsonl", "config.json",
                                             "manifest.json", "COMPLETE", "DAY_COMPLETE")):
        raise FileExistsError("Use a dedicated, fresh probe directory")
    repair = args.out / "match_repairs.json"
    if not repair.exists() and args.variant == "v8":
        drive_probe.save(repair, dict(version=1, template=args.variant))
    if repair.is_file():
        args.report["repairs"] = json.loads(repair.read_text(encoding="utf-8-sig"))
        if args.report["repairs"].get("template") != args.variant:
            raise ValueError("Probe variant disagrees with match_repairs.json")
    drive_probe.save(args.out / "probe_config.json", args.report)
    plan = args.out / "cycle_plan.json"
    if not plan.exists():
        drive_probe.save(plan, dict(challenger="neural_return_v5", physics_threads=4))
    if not (args.out / "USE_PHYSX_DISPATCHER").exists():
        (args.out / "USE_PHYSX_DISPATCHER").touch(exist_ok=False)
    # Without an explicit repair plan, select the fixture for this one
    # isolated process only. The source identity was read before the override.
    if not repair.exists() and args.variant == "v7":
        train_spatial.TEMPLATE = template
    overnight.simulate(args, run)


if __name__ == "__main__":
    main()
