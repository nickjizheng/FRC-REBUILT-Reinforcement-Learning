"""Smoke-test the vectorized competition env: shapes, rewards, resets, tx/s.

Runs N envs with random 7-D actions for a fixed number of policy steps,
verifies observation/reward/done plumbing, saves sample camera frames, and
reports aggregate policy-transitions/s INCLUDING camera rendering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np

from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS, to_policy_frames


def _drive_sensitivity(agent, cameras, frames, proprio):
    """Measure deterministic action sensitivity, with the rollout held fixed."""
    baseline = agent.act(frames, proprio, explore=False)[:, :3]
    results = {}
    for index, name in enumerate(cameras):
        masked = frames.copy()
        view = masked[:, 3 * index : 3 * index + 3]
        view[:] = np.rint(view.mean(axis=(-2, -1), keepdims=True))
        drive = agent.act(masked, proprio, explore=False)[:, :3]
        results[name] = float(np.mean(np.abs(drive - baseline)))
    return results


def _audit_prefix(path, expected_sha256, cameras, samples, episode_len_s):
    import torch
    from frc_rebuilt.rl.drqv2 import DrQConfig, DrQV2Agent
    from frc_rebuilt.rl.stage_d import pin_prefix_view

    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if digest != expected_sha256.lower():
            raise ValueError(f"Prefix SHA-256 mismatch for {path}")
        checkpoint.seek(0)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    agent = DrQV2Agent(DrQConfig(device="cpu"))
    agent.encoder.load_state_dict(payload["encoder"], strict=True)
    agent.actor.load_state_dict(payload["actor"], strict=True)
    frames = np.concatenate([item[0] for item in samples])
    proprio = pin_prefix_view(
        np.concatenate([item[1] for item in samples]), episode_len_s=episode_len_s
    )
    return {
        "prefix_sha256": digest,
        "prefix_camera_rig": payload.get("stagec_v2", {}).get(
            "camera_rig_revision", "unversioned_front_center"
        ),
        "observations": len(frames),
        "mean_absolute_drive_delta": _drive_sensitivity(agent, cameras, frames, proprio),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument(
        "--template",
        default=str(PROJECT_ROOT / "assets" / "rl" / "env_template_contact.usd"),
    )
    ap.add_argument("--no-cameras", action="store_true")
    ap.add_argument("--episode-len-s", type=float, default=12.0)
    ap.add_argument(
        "--audit-prefix", type=Path,
        help="Measure a Stage-C prefix's camera sensitivity on random rollout frames. "
             "The prefix never controls the robot.",
    )
    ap.add_argument("--expected-prefix-sha256", help="Expected digest for --audit-prefix")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "runs" / "vec_env_smoke")
    args = ap.parse_args()
    if args.num_envs < 1 or args.steps < 1 or args.episode_len_s <= 0:
        ap.error("num-envs, steps and episode-len-s must be positive")
    if args.audit_prefix and (args.no_cameras or not args.expected_prefix_sha256):
        ap.error("--audit-prefix requires cameras and --expected-prefix-sha256")

    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp({
        "headless": True,
        "extra_args": list(CAMERA_KIT_ARGS) if not args.no_cameras else [],
    })
    report: dict[str, object] = {
        "num_envs": args.num_envs,
        "steps": args.steps,
        "episode_len_s": args.episode_len_s,
        "template": args.template,
        "cameras": not args.no_cameras,
    }
    try:
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv, VecEnvCfg
        from frc_rebuilt.competition_robot import CAMERA_RIG_REVISION

        env = VecCompetitionEnv(
            VecEnvCfg(
                num_envs=args.num_envs,
                template_usd=args.template,
                cameras=not args.no_cameras,
                episode_len_s=args.episode_len_s,
            )
        )
        print("SMOKE_ENV_READY", flush=True)
        rng = np.random.default_rng(7)

        # drive-forward bias so the robot actually moves and intakes
        def random_actions() -> np.ndarray:
            a = rng.uniform(-1.0, 1.0, (args.num_envs, 7)).astype(np.float32)
            a[:, 3] = 1.0  # intake on
            return a

        obs, rewards, dones, info = env.step(random_actions())
        shapes = {k: list(v.shape) for k, v in obs.items()}
        report["obs_shapes"] = shapes
        print(f"SMOKE_SHAPES {json.dumps(shapes)}", flush=True)

        args.out.mkdir(parents=True, exist_ok=True)
        samples = []
        if "rgb" in obs:
            report["camera_rig"] = CAMERA_RIG_REVISION
            max_lag_ms = {name: 0.0 for name in env.camera_names}
            from PIL import Image

            for cam_index, name in enumerate(env.camera_names):
                frame = obs["rgb"][0, cam_index]
                Image.fromarray(frame).save(args.out / f"smoke_env0_{name}.png")
                print(
                    f"SMOKE_FRAME {name} std={float(frame.std()):.1f}",
                    flush=True,
                )

        total_reward = np.zeros(args.num_envs, np.float32)
        reset_count = 0
        t0 = time.perf_counter()
        for step in range(args.steps):
            obs, rewards, dones, info = env.step(random_actions())
            if "rgb" in obs:
                now = float(env.sim.current_time)
                for (_, name), camera in env.cameras.items():
                    stamp = camera.get_current_frame()["rendering_time"]
                    max_lag_ms[name] = max(max_lag_ms[name], 1000 * abs(now - stamp))
                # Bound memory when running the longer throughput smoke.
                if args.audit_prefix and step * args.num_envs < 128:
                    count = min(args.num_envs, 128 - step * args.num_envs)
                    samples.append((
                        to_policy_frames(obs["rgb"][:count]), obs["proprio"][:count].copy()
                    ))
            total_reward += rewards
            reset_count += int(dones.sum())
        dt = time.perf_counter() - t0
        if "rgb" in obs:
            report["max_camera_time_error_ms"] = max_lag_ms
        if args.audit_prefix:
            report["camera_sensitivity"] = _audit_prefix(
                args.audit_prefix, args.expected_prefix_sha256, env.camera_names,
                samples, args.episode_len_s,
            )
        tx = args.steps * args.num_envs / dt
        report.update(
            {
                "policy_tx_per_s": round(tx, 2),
                "wall_s": round(dt, 1),
                "episode_resets": reset_count,
                "sum_reward_per_env": [round(float(r), 2) for r in total_reward],
                "gate_8_tx_per_s_cleared": bool(tx >= 8.0),
            }
        )
        print("SMOKE_RESULT " + json.dumps(report), flush=True)
        report_dir = args.out.parent if args.out == PROJECT_ROOT / "runs/vec_env_smoke" else args.out
        (report_dir / "vec_env_smoke.json").write_text(
            json.dumps(report, indent=2)
        )
        env.close()
    except Exception as exc:
        # Kit can suppress a pending exception while shutting down.
        print(f"SMOKE_FAILED {exc!r}", flush=True)
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
