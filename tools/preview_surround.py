"""Record four synchronized simulated RGB-D feeds and a robot-relative observation.

Run with the project's Isaac Python. No depth or fourth view is requested on
the standard three-view RGB policy path. This is an observation experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

if __package__:
    from .validate_robot_drive_intake import ValidationRig
else:
    from validate_robot_drive_intake import ValidationRig

from frc_rebuilt.competition_robot import (
    CAMERA_PRIM_PATHS,
    CAMERA_RESOLUTION,
    CAMERA_SURROUND_NAMES,
    CAMERA_SURROUND_REVISION,
)
from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS, read_camera_batch
from frc_rebuilt.rl.surround import birdseye, reconstruct


def scattered_floor():
    rng = np.random.default_rng(6724)
    xy = []
    while len(xy) < 88:
        pt = rng.uniform([-3.0, -2.5], [3.0, 2.5])
        if np.linalg.norm(pt) > 0.94 and all(np.linalg.norm(pt - q) > 0.19 for q in xy):
            xy.append(pt)
    return xy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/surround"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("FRC_FIELD", "official")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "extra_args": list(CAMERA_KIT_ARGS)})
    try:
        from isaacsim.sensors.camera import Camera
        from PIL import Image

        xy = scattered_floor()
        rig = ValidationRig(len(xy))
        rig.reset(0, 0, 0, xy, preload=True)
        sensors = {}
        for name in CAMERA_SURROUND_NAMES:
            camera = Camera(prim_path=CAMERA_PRIM_PATHS[name], resolution=CAMERA_RESOLUTION)
            camera.initialize()
            camera.add_distance_to_image_plane_to_frame()
            sensors[0, name] = camera
        for _ in range(26):
            rig.sim.step(render=True)
        rgb = read_camera_batch(sensors, CAMERA_SURROUND_NAMES, CAMERA_RESOLUTION, 1, sim=rig.sim)[
            0
        ]
        depth = []
        stamps = []
        for i, name in enumerate(CAMERA_SURROUND_NAMES):
            frame = sensors[0, name].get_current_frame()
            z = np.asarray(frame["distance_to_image_plane"], dtype=np.float32).copy()
            if z.shape[:2] != rgb[i].shape[:2] or not np.isfinite(z).any():
                raise ValueError(f"Invalid projected depth from {name}")
            stamps.append(float(frame["rendering_time"]))
            depth.append(z)
            Image.fromarray(rgb[i]).save(out / f"{name}.png")
        if np.ptp(stamps) > 1e-6:
            raise ValueError("Camera frames out of sync")
        c = rig.controller
        joints = rig.robot.get_joint_positions()
        slides = {key: float(joints[index]) for key, index in c._mechanism_indices.items()}
        xyz, colors, source, bev = reconstruct(rgb, depth, slides, 1)
        three = birdseye(xyz[source < 3], colors[source < 3])
        added = bev.observed & ~three.observed
        timings = []
        for _ in range(12):
            start = time.perf_counter()
            sx, sc, ss, sb = reconstruct(rgb, depth, slides, 4)
            small = sb.features()
            timings.append((time.perf_counter() - start) * 1000)
        sampled_three = birdseye(sx[ss < 3], sc[ss < 3])
        np.savez_compressed(out / "cloud.npz", xyz=xyz, rgb=colors, camera=source)
        np.savez_compressed(out / "observation.npz", features=bev.features(), stride4=small)
        rows, cols = np.indices(bev.observed.shape)
        local = np.hypot(rows - 79.5, cols - 79.5) <= 40
        report = {
            "sensor_revision": CAMERA_SURROUND_REVISION,
            "sim_time_s": stamps[0],
            "sensors": list(CAMERA_SURROUND_NAMES),
            "slides": slides,
            "finite_points": np.bincount(source, minlength=4).tolist(),
            "cell_m": bev.cell_m,
            "features": list(bev.features().shape),
            "cells_3": int(three.observed.sum()),
            "cells_4": int(bev.observed.sum()),
            "cells_added": int(added.sum()),
            "added_within_2m": int((local & added).sum()),
            "local_3": int((local & three.observed).sum()),
            "local_4": int((local & bev.observed).sum()),
            "stride4_local_3": int((local & sampled_three.observed).sum()),
            "stride4_local_4": int((local & sb.observed).sum()),
            "stride4_cells_3": int(sampled_three.observed.sum()),
            "stride4_cells_4": int(sb.observed.sum()),
            "median_fusion_ms_stride4": float(np.median(timings[1:])),
            "floor_height_percentiles_m": np.percentile(xyz[:, 2], [1, 5, 10, 25]).tolist(),
        }
        (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print("SURROUND_OK", report, flush=True)
        rig.sim.stop()
    finally:
        app.close()


if __name__ == "__main__":
    main()
