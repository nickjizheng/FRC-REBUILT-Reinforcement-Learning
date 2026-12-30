"""Replay recorded drive inputs in Isaac to check for FUEL under the pan.

Open-loop stress test, never a policy score. Positions can diverge immediately
from the original trajectory. Retain both fields and each complete trace.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from frc_rebuilt.competition_robot import BELLY_PAN_COLLIDER, BUMPER_CENTER_X_M
from frc_rebuilt.robot_model import quat_wxyz_to_matrix
from frc_rebuilt.rl.match_contacts import pan_contact
from frc_rebuilt.swerve import MODULE_ORDER
from scripts.rl import drive_probe as probe, overnight


def measure(slot):
    c = slot.controller
    pos, q = c.chassis_pose()
    rot = quat_wxyz_to_matrix(q)
    fuel = slot.fuel.get_world_poses()[0]
    local = (fuel - pos) @ rot
    half, center = BELLY_PAN_COLLIDER
    delta = local - center
    under = ((np.abs(delta[:, :2]) < half[:2]).all(1)
             & (delta[:, 2] < -half[2]) & (delta[:, 2] > -.2))
    joints = slot.articulation.get_joint_positions()
    steer = np.array([joints[c._steer_indices[m]] for m in MODULE_ORDER])
    low = probe.wheel_bottom(float(pos[2]), rot, steer, offset=BUMPER_CENTER_X_M)
    if not (np.isfinite(local).all() and np.isfinite(low).all()) or c.shots_fired:
        raise RuntimeError("Invalid pose, missing FUEL telemetry or unexpected shot")
    return dict(pos=pos, quat=q, load=len(c.magazine), low=low,
                fold_deg=np.degrees(joints[c._mechanism_indices["intake_fold"]]),
                fuel=local, under=under, pan_contact=pan_contact(local),
                tilt=np.degrees(np.arccos(np.clip(rot[2,2], -1., 1.))))


def describe(under, wheel_bottom):
    """10 Hz geometric proxy on flat carpet. Ramp heights are not wheel loads."""
    count = under.sum(-1)
    elevated = (wheel_bottom > .01).sum(-1) >= 2
    series = (count > 0) & elevated
    edges = np.flatnonzero(np.diff(np.r_[False, series, False]))
    intervals = edges[1::2] - edges[::2]
    return dict(pan_ticks=int((count > 0).sum()), max_under=int(count.max()),
                lifted_with_fuel_ticks=int(series.sum()),
                longest_lift_with_fuel_s=int(intervals.max(initial=0))/10)


def clearance_time(y, tires, direction):
    """Use the drive probe thresholds and require all tires near the carpet."""
    past = y >= -2.45 if direction > 0 else y <= -4.84
    hits = np.flatnonzero(past & (np.abs(tires) <= .010).all(1))
    return (int(hits[0]) + 1)/10 if hits.size else None


def execute(args, env, name, commands, progress, *, crossing=None):
    rows = []
    for tick, cmd in enumerate(commands):
        if tick % 10 == 0:
            probe.check_stop(args)
            progress()
        step = env.step(cmd)
        probe.check_step(*step)
        rows.append([measure(s) for s in env.slots])
        if tick % 20 == 19:
            print("PROBE", name, tick+1, [(r['load'], int(r['under'].sum()),
                  [round(float(x), 2) for x in r['pos'][:2]]) for r in rows[-1]], flush=True)
    data = {k: np.asarray([[r[k] for r in pair] for pair in rows]) for k in rows[0][0]}
    np.savez_compressed(args.out / (name + ".npz"), **data)
    report = []
    for i in range(2):
        report.append(dict(peak_load=int(data["load"][:,i].max()),
            **describe(data["under"][:,i], data["low"][:,i]),
            # Preserve the original center-only metric for historical comparisons.
            pan_contact=describe(data["pan_contact"][:,i], data["low"][:,i]),
            peak_tilt_deg=round(float(data["tilt"][:,i].max()), 2),
            final_xy=data["pos"][-1,i,:2].tolist()))
        if crossing is not None:
            t = clearance_time(data["pos"][probe.SETTLE:,i,1],
                               data["low"][probe.SETTLE:,i], crossing)
            report[-1].update(cleared=t is not None, clearance_s=t)
    print("MEASURED", name, report, flush=True)
    return report


def run(args, env, progress):
    if not args.contact_contract or args.contact_contract["template"] == "v6":
        raise ValueError("Requires the CAD axle positions and match contacts")
    results = {}
    for label in args.batches:
        saved = json.loads((args.source_run / f"{label:04}_train.json").read_text())
        paths = saved["paths"]
        if len(paths) != 2 or min(map(len, paths)) < args.ticks:
            raise ValueError("Expected two recorded matches")
        if any(p[k][0] != k for p in paths for k in range(args.ticks)):
            raise ValueError("Incomplete command trace")
        commands = np.asarray([[p[k][7:] for p in paths] for k in range(args.ticks)], np.float32)
        if (commands.shape != (args.ticks,2,7) or not np.isfinite(commands).all()
                or np.max(np.abs(commands)) > 1.0001 or (commands[:,:,5:] > 0).any()):
            raise ValueError("Expected finite pre-volley drive and mechanism commands")
        seed = saved["summary"]["seed"]
        env.rng = np.random.default_rng([seed,2])
        env.reset_slots(range(2))
        for s in env.slots:
            s.router.strict_eligibility = True
            s.router.rng.seed(int(s.stage_d_episode_seed))
        name = f"replay_{label:04}"
        results[name] = execute(args, env, name, commands, progress)
    if args.crossings:
        for case in probe.fixtures():
            if case.name not in ("bump_24_in", "bump_24_out", "trench_8_in", "trench_8_out"):
                continue
            for s in env.slots:
                probe._stage(env, s, case)
            # The usual 2.4 s fixture can end with the rear tires on the
            # downslope. Allow an extra second and report first full clearance.
            commands = [probe.actions(case, k) for k in range(-probe.SETTLE, case.ticks + 10)]
            results[case.name] = execute(args, env, case.name, commands, progress,
                                         crossing=case.drive[1])
    probe.save(args.out / "summary.json", dict(physics=args.contact_contract,
               source=str(args.source_run), ticks=args.ticks, results=results))
    print("PROBE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--batches", nargs="*", type=int, default=[84, 83])
    parser.add_argument("--ticks", type=int, default=140)
    parser.add_argument("--crossings", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.ticks <= 1600 and (args.batches or args.crossings)
            and (args.out / "match_repairs.json").is_file()
            and len(set(args.batches)) == len(args.batches)
            and not any(args.out.glob("*.pt")) and not any(args.out.glob("*.npz"))
            and not (args.out / "metrics.jsonl").exists()):
        parser.error("Use a fresh isolated probe directory with match_repairs.json")
    args.num_envs = 2
    overnight.simulate(args, run)
