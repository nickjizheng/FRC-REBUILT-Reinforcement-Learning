"""Re-render synchronized RGB-D observations at one pose or over a match.

The public archive records physical state, not camera pixels. This diagnostic
uses the same lens mounts, depth convention, slide encoders and rasterizer as
the policy. No live physics is advanced and no FUEL labels enter the map.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.rl import render_team_record as replay
from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES, CAMERA_RESOLUTION
from frc_rebuilt.rl.surround import reconstruct


def observations(app, data, slot, ticks, *, video=False):
    import omni.usd
    import omni.replicator.core as rep

    ctx = omni.usd.get_context()
    ctx.new_stage()
    scene = replay.Scene(ctx.get_stage(), field_only=True)
    eyes, _ = replay.spectator(data["chassis_xyz"])
    scene.place(data[ticks[0]], slot, eyes[ticks[0]])
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(8):
        app.update()

    products, sensors = [], []
    for name in CAMERA_SURROUND_NAMES:
        path = replay.mounted_path(slot, name)
        replay.validate_camera_prim(ctx.get_stage(), path, name)
        product = rep.create.render_product(path, CAMERA_RESOLUTION)
        products.append(product)
        pair = []
        for kind in ("rgb", "distance_to_image_plane"):
            annotator = rep.AnnotatorRegistry.get_annotator(kind)
            annotator.attach([product])
            pair.append(annotator)
        sensors.append(pair)
    for _ in range(16):
        app.update()

    for tick in ticks:
        if video and tick % 30 == 0:
            replay.guard(4700)
        row = data[tick, slot]
        scene.place(data[tick], slot, eyes[tick])
        # Resolve temporal history at this fixed pose before reading all views.
        for _ in range(12 if not video or tick == ticks[0] else 3):
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=True)
        rgb = np.stack([color.get_data()[..., :3] for color, _ in sensors])
        depth = np.stack([depth.get_data().squeeze() for _, depth in sensors])
        shape = (len(CAMERA_SURROUND_NAMES), *CAMERA_RESOLUTION[::-1])
        if (rgb.shape != (*shape, 3) or depth.shape != shape
                or not np.all(rgb.any(axis=(1, 2, 3)))):
            raise RuntimeError("Incomplete RGB-D observation")
        slides = {key: float(row[key]) for key in replay.SLIDES}
        xyz, _, source, grid = reconstruct(rgb, depth, slides, stride=4, require_depth_for_slot=slot)
        report = dict(tick=tick, robot=slot+1, phase=str(row["phase"]), held=int(row["load"]),
                      slides=slides, camera_order=CAMERA_SURROUND_NAMES,
                      point_counts=np.bincount(source, minlength=4).tolist(), points=len(xyz),
                      observed_cells=int(grid.observed.sum()), cells=grid.observed.size,
                      cell_m=grid.cell_m, stride=4, resolution=CAMERA_RESOLUTION)
        yield tick, rgb, depth, grid, report


def render(app, data, slot, ticks, out):
    from PIL import Image

    for tick, rgb, depth, grid, report in observations(app, data, slot, ticks):
        directory = out / f"r{slot+1}-{tick:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        for name, frame in zip(CAMERA_SURROUND_NAMES, rgb, strict=True):
            Image.fromarray(frame).save(directory / (name + ".png"))
        Image.fromarray(grid.rgb).save(directory / "map.png")
        np.savez_compressed(directory / "sensors.npz", rgb=rgb, depth=depth, grid=grid.features())
        (directory / "observation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("OBSERVATION", json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="Save RGB-D snapshots and arrays")
    target.add_argument("--video", type=Path, help="Render a full 10 Hz camera and map MP4")
    p.add_argument("--robot", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--ticks", type=int, nargs="+", help="Snapshot frames, default 282")
    args = p.parse_args()
    if args.video and args.ticks:
        p.error("--ticks selects snapshots. Use --out with --ticks")
    args.ticks = args.ticks or [282]
    data = np.load(args.archive, mmap_mode="r", allow_pickle=False)
    replay.validate(data)
    if any(t < 0 or t >= len(data) for t in args.ticks):
        p.error("Tick outside recording")
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=640, height=360,
                             extra_args=list(replay.CAMERA_KIT_ARGS)))
    try:
        if args.video:
            from scripts.rl.stage_e_vision import movie
            rows = observations(app, data, args.robot-1, range(len(data)), video=True)
            movie(args.video, data, args.robot-1, rows)
        else:
            render(app, data, args.robot-1, args.ticks, args.out)
        print("STAGE_E_VIEWS_OK", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
