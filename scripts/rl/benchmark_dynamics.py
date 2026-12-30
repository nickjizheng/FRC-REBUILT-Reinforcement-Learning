"""Replay a matched trench drive and ball impact probe, without training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rl.train_spatial import environment_config


def check_solver(status, gpu):
    if (status["gpu"] != gpu or (status["solver_bytes"] > 0) != gpu
            or status["broadphase"] != ("GPU" if gpu else "MBP")
            or not status["readback"] or status["bodies"] < 504
            or status["hz"] != 240 or status["solver"] != "TGS"):
        raise RuntimeError(f"Unverified physics backend {status}")


def runtime(env):
    from omni.physx import get_physx_statistics_interface, get_physx_interface
    from omni.physx.bindings._physx import PhysicsSceneStats
    from pxr import PhysicsSchemaTools, UsdUtils

    ctx = env.sim.get_physics_context()
    stats = PhysicsSceneStats()
    stage_id = UsdUtils.StageCache.Get().Insert(env.stage).ToLongInt()
    path = PhysicsSchemaTools.sdfPathToInt("/World/PhysicsScene")
    if not get_physx_statistics_interface().get_physx_scene_statistics(stage_id, path, stats):
        raise RuntimeError("PhysX scene is not active")
    return dict(gpu=ctx.is_gpu_dynamics_enabled(), solver_bytes=stats.gpu_mem_heap_solver,
                broadphase=ctx.get_broadphase_type(), solver=ctx.get_solver_type(),
                bodies=stats.nb_dynamic_rigids, ccd=ctx.is_ccd_enabled(),
                hz=round(1/env.sim.get_physics_dt()),
                readback=not get_physx_interface().is_readback_suppressed(),
                override=get_physx_interface().get_overwrite_gpu_setting())


def impacts(env):
    """Move one loose ball per field above clear carpet. Measure at 240 Hz."""
    env.reset_all()
    speeds = np.linspace(5., 14., len(env.slots))
    for slot, speed in zip(env.slots, speeds):
        slot.fuel.set_world_poses(positions=[[-1.5, -5.5, .46]], indices=[0])
        slot.fuel.set_linear_velocities([[0, 0, -speed]], indices=[0])
    z = []
    for _ in range(48):
        env.sim.step(render=False)
        z.append([float(slot.fuel.get_world_poses()[0][0, 2]) for slot in env.slots])
    heights = np.array(z)
    return dict(speed_m_s=speeds.tolist(), min_center_z=heights.min(0).tolist(),
                peak_after_impact=heights[20:].max(0).tolist(),
                through_floor=int((heights.min(0) < 0).sum()))


def benchmark(env, args):
    from frc_rebuilt.rl.policy_v2 import apply_executed_action_policy
    from frc_rebuilt.rl.surround_policy import pack_surround

    n = len(env.slots)
    obs = env.reset_slots(range(n))
    status = runtime(env)
    print("SOLVER", json.dumps(status), flush=True)
    check_solver(status, args.gpu)
    if env.fuel_per_env != 504 or len(env.cameras) != 4*n:
        raise RuntimeError("Expected full 504-ball fields and four views per robot")
    results = [None] * n
    starts = [slot.cycle_v2_stats["fuel_layout"] for slot in env.slots]
    states, times = [obs["proprio"].copy()], []
    for tick in range(args.ticks):
        # Identical drive commands in both runs. The standard interlock and
        # phase controller still govern mechanisms in every field.
        drive = ([0, .72, 0] if tick < 10 else [-.45, .36, .28] if tick < 16
                 else [-.54, .35, .20] if tick < 25 else [-.55, .22, 0])
        action = np.tile(np.array([*drive, 0, 0, -1, -1], np.float32), (n, 1))
        action = apply_executed_action_policy(action, obs["proprio"])
        t = time.perf_counter()
        obs, _, _, info = env.step(action)
        frames = pack_surround(obs["surround"])
        times.append(time.perf_counter()-t)
        if info["unhealthy"] or not frames[:, 4].any(axis=(1, 2)).all():
            raise RuntimeError(f"Unhealthy field or empty camera map at tick {tick}")
        states.append(obs["proprio"].copy())
        for slot, event in info["episode_stats"].items():
            if results[slot] is None:
                results[slot] = dict(event, tick=tick+1)
    runs = []
    for i, slot in enumerate(env.slots):
        entry = results[i] or slot.cycle_v2_stats
        runs.append(dict(layout=starts[i], clear_s=entry["clear_s"],
                         first_pickup_s=entry["first_pickup_s"], held=entry["new_held"],
                         peak=entry["peak_new_held"], success_tick=entry.get("tick")))
    data = dict(solver=status, fields=n, ticks=args.ticks, seed=args.seed,
                steps_s=n/float(np.mean(times[3:])), drives=runs, impacts=impacts(env))
    np.savez_compressed(args.out/"trace.npz", states=states, times=times)
    (args.out/"result.json").write_text(json.dumps(data, indent=2, allow_nan=False))
    print("DYNAMICS_PASS", json.dumps(data), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fields", type=int, default=8)
    p.add_argument("--ticks", type=int, default=45)
    p.add_argument("--seed", type=int, default=3902)
    args = p.parse_args()
    if args.fields < 1 or args.ticks < 4:
        p.error("Need a field and at least four ticks")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "multi_gpu": False, "extra_args": list(CAMERA_KIT_ARGS)})
    try:
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv
        cfg = environment_config("trench_collect", args.seed, args.fields)
        cfg.defer_usd, cfg.gpu_solver = True, args.gpu
        env = VecCompetitionEnv(cfg)
        try:
            benchmark(env, args)
        finally:
            env.close()
    except Exception:
        import traceback
        traceback.print_exc()
        print("DYNAMICS_FAILED", flush=True)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
