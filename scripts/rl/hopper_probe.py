"""Measure real FUEL uptake, retention and optional discharge in one Isaac field.

Only the initial reset arranges FUEL. Thereafter a fixture drives the standard
7-axis controls. No network, invented custody, feeder override or training IO.
Use the local Isaac Python from the project root, for example:
python scripts/rl/hopper_probe.py --version v10 --out runs/fill10 --discharge
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
REFERENCE = ROOT / "runs/team_reference"
START, END = -3.18, 3.02
LANES = (.96, -.96)
PER_LANE = 34 * 4


def carpet(count, radius, passes=2):
    """Two independent 136-ball lanes. Park spare bodies away from both routes."""
    sites = [(-2.28 + .16*i, y + .16*j) for y in LANES[:passes]
             for i in range(34) for j in (-1.5, -.5, .5, 1.5)]
    if passes == 1:
        # Keep the single-pass discharge route clear of the unused second lane.
        sites.extend((-.4-.16*i, -1.2-.16*j) for j in range(8) for i in range(17))
    sites.extend((.16*(i-16.5), 1.97 + .16*j) for j in range(4) for i in range(34))
    if not 2*PER_LANE <= count <= len(sites) or 2*radius + .005 > .16:
        raise ValueError("Unexpected neutral inventory or FUEL diameter")
    return np.array([(x, y, radius+.002) for x, y in sites[:count]], np.float32)


def prepare(args):
    src, out = args.src.resolve(), args.out.resolve()
    if out == src or src in out.parents or out.exists():
        raise ValueError("Use a new probe directory outside the training folder")
    spec = json.loads((src/"match_repairs.json").read_text(encoding="utf-8-sig"))
    if spec not in ({"version": 1, "template": "v10"}, {"version": 1, "template": "v11"}):
        raise ValueError("Expected the guarded training contact contract")
    if not (src/"cycle_plan.json").is_file():
        raise ValueError("Missing training cycle plan")
    out.mkdir(parents=True)
    args.out, args.num_envs = out, 1
    for name in ("cycle_plan.json", "USE_PHYSX_DISPATCHER"):
        if (src/name).is_file():
            shutil.copyfile(src/name, out/name)
    (out/"match_repairs.json").write_text(json.dumps(dict(spec, template=args.version)))
    (out/"fixture.json").write_text(json.dumps(vars(args), default=str, indent=2))


def environment(cfg):
    from scripts.rl import route_trials
    cfg.catch_lobs = True  # The shared training field always includes both catch screens.
    return route_trials.environment(cfg)


def stage(env, slot, passes, preload_count):
    from frc_rebuilt.rl.cycle_v2 import CyclePhase
    from frc_rebuilt.rl.vec_env import _neutral_floor_ids
    from frc_rebuilt.rules import FUEL_RADIUS_M
    from scripts.rl import drive_probe

    case = drive_probe.Case("hopper", "carpet", START, LANES[0], 0, preload_count, (0., 0., 0.), 0)
    preload = drive_probe._stage(env, slot, case)
    ids = np.setdiff1d(_neutral_floor_ids(env._fuel_home), preload)
    slot.fuel.set_world_poses(positions=carpet(len(ids), FUEL_RADIUS_M, passes), indices=ids)
    c = slot.controller
    c.sync_magazine(slot.fuel)
    if (slot.router.sandbox or slot.cycle_v2_reserved_ids or len(preload) != preload_count
            or set(preload) != set(c.magazine) or c.intake_transit):
        raise RuntimeError("Unexpected reset inventory, throat or rule configuration")
    slot.router.strict_eligibility = True
    slot.router.rng.seed(int(slot.stage_d_episode_seed))
    slot.cycle_v2._set_phase(CyclePhase.COLLECT)
    slot.cycle_v2_progress_phase = CyclePhase.COLLECT
    return ids.tolist()


class Recorder:
    """Tap the last applied roller targets and measured 30 Hz sensor state."""
    def __init__(self, slot):
        from frc_rebuilt.rollers import ROLLERS

        self.slot = slot
        self.rows, self.local = [], []
        c = slot.controller
        art = c.articulation
        axes = [r for r in ROLLERS if r.group in ("intake", "transfer") or
                r.name in ("bridge", "guide_1", "kicker", "launch_rear")]
        joints = [c._motor_indices[r.joint] for r in axes]
        from frc_rebuilt.rollers import UPPER_RADIUS_M
        radii = np.array([UPPER_RADIUS_M if c.large_hopper and r.name == "transfer"
                          else r.radius for r in axes])
        self.original_action, self.original_step = art.apply_action, c.step_intake
        self.targets = None

        def action(request):
            self.original_action(request)
            v = getattr(request, "joint_velocities", None)
            if v is not None and np.isfinite(v[joints[0]]):
                self.targets = np.asarray(v)[joints] * radii

        def sample(*args, **kwargs):
            result = self.original_step(*args, **kwargs)
            velocity = art.get_joint_velocities()
            measured = velocity[joints] * radii
            pos, _ = c.chassis_pose()
            local = c._previous_local
            if not np.isfinite(local).all() or self.targets is None:
                raise RuntimeError("Invalid sensor or roller sample")
            self.local.append(np.asarray(local, np.float32).copy())
            self.rows.append(dict(
                time_s=round(float(slot.clock_s), 6), phase=self.phase, cmd=self.cmd,
                xyz=pos.tolist(), yaw=float(c.chassis_yaw()), load=len(c.magazine),
                magazine=list(c.magazine), transit=list(c.intake_transit), shots=int(c.shots_fired),
                enabled=bool(c.intake_on), deployed=bool(c.intake_deployed),
                running=bool(c.intake_running), retry=c.intake_retry_phase,
                stall_s=float(c._intake_stall_s), feeding=bool(c._feed),
                hub=int(slot.router.scored["blue"]), parity=slot.stage_d_first_inactive,
                guide_mps=float(c._guide_mps), target_rps=float(c.flywheel_command_rps),
                drum_rps=-float(velocity[c._motor_indices["roller_launch_rear"]])/math.tau,
                request_pitch=float(c._pitch_deg), range_m=float((c.last_aim_solution or {}).get("distance_m",0.)),
                dump_ticks=int(slot.dump_ticks), dumping=bool(slot.dumping),
                fold_rad=float(art.get_joint_positions()[c._mechanism_indices["intake_fold"]]),
                extension=float(c.container_extension),
                roller_mps={r.name: [float(t), float(m)] for r, t, m in zip(axes, self.targets, measured)},
            ))
            return result

        art.apply_action, c.step_intake = action, sample

    def close(self):
        c = self.slot.controller
        c.articulation.apply_action, c.step_intake = self.original_action, self.original_step


def steer(c, x, y, speed):
    """Field-centric approach with heading hold and measured velocity damping."""
    p, _ = c.chassis_pose()
    v, omega = c.chassis_velocity()
    xy = np.clip(1.1*([x, y]-p[:2]) - .18*v[:2], -speed, speed)
    turn = np.clip(-.95*c.chassis_yaw() - .12*omega, -.35, .35)
    return [*xy, turn]


def summary(rows):
    active = [r for r in rows if r["phase"].startswith(("fill", "hold"))]
    peak = max(active, key=lambda r: r["load"])
    preload = set(rows[0]["magazine"])
    at_peak = set(peak["magazine"])
    at_rest = set(rows[-1]["magazine"])
    result = dict(peak=peak["load"], peak_s=peak["time_s"], retained=rows[-1]["load"],
                  preload=len(preload), new_at_peak=len(at_peak-preload), retained_ids=sorted(at_rest),
                  new_retained=len(at_rest-preload), retained_from_peak=len(at_peak & at_rest),
                  unique_ids_seen=len({i for r in rows for i in r["magazine"]}),
                  unique_throat_ids=len({i for r in rows for i in r["transit"]}),
                  blocked_s=sum(r["retry"] == "blocked" for r in active)/30,
                  intake_off_ticks=sum(not r["enabled"] for r in active),
                  passes={}, transfer={})
    for name in ("fill1", "hold1", "fill2", "hold2", "settle"):
        part = [r for r in rows if r["phase"] == name]
        if part:
            last = part[-1]
            result["passes"][name] = dict(end=last["load"], peak=max(r["load"] for r in part),
                                          end_xyz=last["xyz"], transit=len(last["transit"]))
    for lo, hi in ((0, 40), (40, 55), (55, 60), (60, 70), (70, 80), (80, 90), (90, math.inf)):
        samples = [r["roller_mps"]["transfer"] for r in active if lo <= r["load"] < hi]
        powered = [m for t, m in samples if t > .1]
        result["transfer"][lo] = dict(samples=len(samples), forward=len(powered),
                                      backdriven=sum(m < 0 for m in powered))
    return result


def return_targets(bay_x):
    if not 1.0 <= bay_x <= 3.1:
        raise ValueError("Choose a bay on the flat home carpet")
    path = [(1.52, -1.92), (1.52, -5.74)]
    if bay_x != 1.52:
        path.append((bay_x, -5.74))
    return path


def trial(args, env, speed, folder, progress, profile=None, bay_x=1.52):
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    from scripts.rl import drive_probe, overnight, route_phases

    env.replay_seed = 7511
    slot = env.slots[0]
    ids = stage(env, slot, args.passes, args.preload)
    c = slot.controller
    c.score_roller_scale = args.drum_scale
    c.compressed_shot = profile
    recorder = Recorder(slot)
    tick, prev = 0, None

    def step(phase, drive=(0., 0., 0.), intake=False, fire=False):
        nonlocal tick, prev
        if tick % 10 == 0:
            check_commit()
            drive_probe.check_stop(args)
            progress()
            print("HOPPER", args.version, speed, tick, phase, len(c.magazine),
                  len(c.intake_transit), c.shots_fired, flush=True)
        cmd = np.array([*drive, 1 if intake else -1, 1, 1 if fire else -1, -1], np.float32)
        if phase in ("return", "shoot"):
            route_phases.sync(slot, phase, prev, cmd, tick)
        prev = phase
        recorder.phase, recorder.cmd = phase, cmd.tolist()
        drive_probe.check_step(*env.step(cmd[None, :]))
        tick += 1
        if len(recorder.rows) != tick*3:
            raise RuntimeError("Expected three 30 Hz observations per policy tick")
        if phase != "shoot" and c.shots_fired:
            raise RuntimeError(f"Uncommanded discharge at {slot.clock_s:.3f}s")

    def approach(phase, x, y, limit, ticks, intake=False):
        for _ in range(ticks):
            p, _ = c.chassis_pose()
            if math.hypot(x-p[0], y-p[1]) < .14:
                return True
            step(phase, steer(c, x, y, limit), intake=intake)
        return False

    def save():
        (folder/"samples.json").write_text(json.dumps(recorder.rows, allow_nan=False))
        np.save(folder/"local_fuel.npy", np.asarray(recorder.local), allow_pickle=False)

    try:
        for _ in range(5):
            step("start")
        if len(c.magazine) != args.preload:
            raise RuntimeError("Preload retention failed before drive")
        completed = []
        for i, y in enumerate(LANES[:args.passes], 1):
            if i == 2 and not all(approach("reposition", x, y0, .58, 65)
                                  for x, y0 in ((END, 0.), (START, 0.), (START, y))):
                break
            reached = approach(f"fill{i}", END, y, speed, math.ceil(42/speed), intake=True)
            completed.append(reached)
            for _ in range(15):
                step(f"hold{i}", intake=True)
            if not reached:
                break
        for _ in range(15):
            step("settle")
        report = summary(recorder.rows)
        report.update(speed=speed, drum_scale=args.drum_scale, bay_x=bay_x,
                      profile=vars(profile) if profile else None, max_dump_ticks=env.cfg.max_dump_ticks,
                      lanes_completed=sum(completed), lanes_requested=args.passes,
                      lane_ids=ids[:PER_LANE*args.passes],
                      contact_contract=args.contact_contract, physics_threads=args.physics_threads,
                      physx_dispatcher=args.physx_dispatcher)
        overnight.write_json(folder/"result.json", report)
        print("HOPPER_CAPACITY", speed, report["peak"], report["retained"], completed, flush=True)
        if args.discharge:
            home = all(approach("return", x, y, .68, 60)
                       for x, y in return_targets(bay_x))
            before = len(c.magazine)
            carried = len(set(report["retained_ids"]).intersection(c.magazine))
            if home:
                # Permit a live window to open and the last shot to reach the sensor.
                for _ in range(420):
                    step("shoot", fire=True)
                    if not c.magazine and not c.intake_transit and not slot.dumping:
                        for _ in range(16):
                            step("shoot")
                        break
            report["discharge"] = dict(home=home, load_home=before, retained_at_home=carried,
                                       shots=int(c.shots_fired),
                                       hub=int(slot.router.scored["blue"]), remaining=len(c.magazine),
                                       throat=len(c.intake_transit), status=overnight.launch_status(slot))
            overnight.write_json(folder/"result.json", report)
            print("HOPPER_DISCHARGE", speed, report["discharge"], flush=True)
        return report
    finally:
        recorder.close()
        save()


def run(args, env, progress):
    from scripts.rl import overnight, shift_play
    from frc_rebuilt.compressed_shot import ShotProfile
    if (args.contact_contract["template"] != args.version or env.cameras or len(env.slots) != 1
            or env.slots[0].controller.large_hopper != (args.version == "v11")
            or args.physx_dispatcher != (args.out/"USE_PHYSX_DISPATCHER").is_file()):
        raise RuntimeError("Unexpected probe environment")
    shift_play.configure(env, True)
    results = []
    profiles = [ShotProfile(**d) if d is not None else None for d in args.profiles]
    if args.dump_ticks is not None:
        env.cfg.max_dump_ticks = args.dump_ticks
    for i, speed in enumerate(args.speeds):
        folder = args.out/f"trial{i:02}"
        folder.mkdir()
        profile = profiles[i % len(profiles)]
        print("SENDER", i, profile, flush=True)
        results.append(trial(args, env, speed, folder, progress, profile, args.bays[i % len(args.bays)]))
        overnight.write_json(args.out/"results.json", results)
    print("HOPPER_COMPLETE", args.version, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", required=True, choices=("v10", "v11", "v12", "v13", "v14", "v15"))
    parser.add_argument("--speeds", nargs="+", type=float, default=[.24, .44])
    parser.add_argument("--bays", nargs="+", type=float, default=[1.52],
                        help="Target x positions in the shooting zone, cycled over the trials")
    parser.add_argument("--passes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--discharge", action="store_true")
    parser.add_argument("--drum-scale", type=float, default=1.)
    parser.add_argument("--profiles", type=Path, help="JSON list of per-trial scoring profiles")
    parser.add_argument("--dump-ticks", type=int, choices=(90, 180))
    parser.add_argument("--preload", type=int, choices=(0, 8), default=8)
    args = parser.parse_args()
    for x in args.bays:
        return_targets(x)
    if args.profiles:
        if args.version not in ("v12","v13","v14","v15") or args.drum_scale != 1. or not args.discharge:
            parser.error("Profiles require calibrated foam, --discharge and no additional drum scaling")
        args.profiles = json.loads(args.profiles.read_text(encoding="utf-8-sig"))
        if not isinstance(args.profiles, list) or not args.profiles or len(args.speeds)%len(args.profiles):
            parser.error("Supply one speed per profile or an exact multiple")
        from frc_rebuilt.compressed_shot import ShotProfile
        for d in args.profiles:
            if d is not None:
                ShotProfile(**d)
    else:
        args.profiles = [None]
    if not .85 <= args.drum_scale <= 1.:
        parser.error("Bench drum calibration must be between .85 and 1.")
    if any(not .15 <= s <= .65 for s in args.speeds):
        parser.error("Use normalized driver commands between .15 and .65")
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    from scripts.rl import overnight
    check_commit(starting=True, assessment_fields=1)
    prepare(args)
    overnight.simulate(args, run, route_factory=environment)


if __name__ == "__main__":
    main()
