"""Render a saved 10 Hz overnight path with Isaac's field and four mounted cameras.

Only the transforms in a private USD session change. Never starts a simulation
timeline, connects to a worker, opens a checkpoint, or writes to the run.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from record_motion import robot_poses
from record_fuel import fuel_poses, reset_layout
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib
from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS, validate_camera_prim

TEMPLATE = Path(__file__).resolve().parents[2] / "assets/rl/env_template_contact.usd"


def guard(limit):
    free = available_commit_mib()
    if free is not None and free < limit:
        raise RuntimeError(f"Exiting replay to protect training, {free} MiB commit left")


def render(app, trace, slot, out, capture=None):
    rows = capture.rows if capture is not None else trace["paths"][slot]
    import omni.usd
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux, Sdf
    from frc_rebuilt.competition_robot import (
        CAMERA_PRIM_PATHS, CAMERA_SURROUND_NAMES, ROBOT_ROOT_PATH, camera_orientation_wxyz,
    )

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    template = TEMPLATE
    if capture is not None and getattr(capture,"metadata",{}).get("control")=="route":
        from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE, author_fuel_skirt
        template = template.with_name(GUARDED_TEMPLATE[0])
    UsdGeom.Xform.Define(stage, "/World").GetPrim().GetReferences().AddReference(template.as_posix())
    if template!=TEMPLATE:
        author_fuel_skirt(stage, "/World")
    UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(850)
    for _ in range(5):
        app.update()
    body = stage.GetPrimAtPath(ROBOT_ROOT_PATH)
    translate = body.GetAttribute("xformOp:translate")
    orientation = body.GetAttribute("xformOp:orient")
    def link(name):
        return UsdGeom.Xformable(stage.GetPrimAtPath(ROBOT_ROOT_PATH + "/" + name))
    slide, lift, launcher = [link("CADMechanisms/" + part).AddTranslateOp()
                             for part in ("HorizontalExtension", "VerticalExtension", "ShooterRetract")]
    net = link("chassis/NetMotion").AddTranslateOp()
    roller = link("CADMechanisms/Intake").AddRotateYOp()
    balls = [p for p in stage.Traverse() if p.GetName().startswith("Fuel_")]
    positions = [p.GetAttribute("xformOp:translate") for p in balls]
    home = np.array([a.Get() for a in positions])
    if capture is not None:
        # Use measured transforms even for bodies held in the HUB queue.
        # No count-to-ball matching or inferred motion on this path.
        poses = np.zeros((len(rows),6))
        poses[:,:3] = capture.xyz
        poses[:,5] = [float(row[11] > 0) for row in rows]
        fuel = capture.fuel
    else:
        poses = robot_poses(rows, trace["motion"][slot] if "motion" in trace else None)
        staged = reset_layout(home, trace, slot)
        fuel = fuel_poses(rows, poses, staged)
    print("REPLAY", trace["episodes"][slot]["layout"], "measured heading", "motion" in trace, flush=True)
    assert fuel.shape == (len(rows), len(balls), 3) and np.isfinite(fuel).all()
    print("SCENE", poses.shape, fuel.shape, flush=True)

    cam = UsdGeom.Camera.Define(stage, "/World/Spectator")
    cam.CreateFocalLengthAttr(20.955/1.23)
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955/2)
    cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 200.))
    eye_op = cam.AddTranslateOp()
    orient_op = cam.AddOrientOp()
    products, sensors = [], []
    def sensor(path, resolution):
        product = rep.create.render_product(path, resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        products.append(product)
        sensors.append(rgb)
    sensor("/World/Spectator", (1152, 576))
    for name in CAMERA_SURROUND_NAMES:
        path = CAMERA_PRIM_PATHS[name]
        validate_camera_prim(stage, path, name)
        sensor(path, (288, 162))

    # Smooth the spectator only. Keep both hub and robot visible on returns.
    focus = poses[:, :2].copy()
    for i, row in enumerate(rows):
        if row[1] == "shoot":
            focus[i] = .58 * focus[i] + .42 * np.array([0., -3.6449])
    kernel = np.hanning(17)
    focus = np.stack([np.convolve(np.pad(a, 8, mode="edge"), kernel/kernel.sum(), "valid")
                      for a in focus.T], axis=1)
    previous = home
    def place(i):
        nonlocal previous
        x, y, z, angle, tilt, extension = poses[i]
        ca, sa = math.cos(angle/2), math.sin(angle/2)
        cp, sp = math.cos(tilt/2), math.sin(tilt/2)
        closed = 1. - extension
        folded = 1. - min(extension, poses[max(0, i-3), 5])
        changed = np.flatnonzero(np.any(fuel[i] != previous, axis=1))
        dx, dy = focus[i]
        eye = np.array([dx + 5.15, dy - 1.55, 5.9])
        aim = np.array([dx - .24, dy + .15, .22])
        q = camera_orientation_wxyz(aim - eye)
        with Sdf.ChangeBlock():
            if capture is not None:
                translate.Set(Gf.Vec3d(*map(float,capture.xyz[i])))
                orientation.Set(Gf.Quatf(*map(float,capture.wxyz[i])))
            else:
                translate.Set(Gf.Vec3d(float(x), float(y), float(z + .01)))
                orientation.Set(Gf.Quatf(ca*cp, sa*sp, -ca*sp, sa*cp))
            dx,dz,shooter = -.145*closed, -.208*closed, -.140*closed
            if getattr(capture, "slides", None) is not None:
                dx,dz,shooter = map(float,capture.slides[i])
            slide.Set(Gf.Vec3d(dx, 0., 0.))
            lift.Set(Gf.Vec3d(0., 0., dz))
            launcher.Set(Gf.Vec3d(0., 0., shooter))
            net.Set(Gf.Vec3d(dx*(.07/.145), 0., dz))
            roller.Set(math.degrees(capture.intake_rad[i]) if capture is not None else float(-72.*folded))
            eye_op.Set(Gf.Vec3d(*map(float, eye)))
            orient_op.Set(Gf.Quatf(*map(float, q)))
            for j in changed:
                positions[j].Set(Gf.Vec3d(*map(float, fuel[i, j])))
        previous = fuel[i]

    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    place(0)
    rep.orchestrator.set_capture_on_play(False)
    def read_pixels():
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        images = [s.get_data() for s in sensors]
        if any(a is None or a.ndim != 3 or a.size == 0 or not a[:, :, :3].any() for a in images):
            return None
        return np.vstack([images[0][:, :, :3], np.hstack([a[:, :, :3] for a in images[1:]])])
    for _ in range(15):
        app.update()
    for retry in range(25):
        if read_pixels() is not None:
            break
        if retry % 5 == 0:
            print("CAMERA_INIT", [(a.shape, a.max(initial=0)) for a in (s.get_data() for s in sensors)], flush=True)
    else:
        raise RuntimeError("Waiting for the five RGB cameras timed out")
    pending = {i for i in range(len(rows)) if not (frames / f"{i:04d}.jpg").exists()}
    start = time.monotonic()
    total = len(pending)
    # Render previews at phase boundaries early, then fill in order.
    preview = [0, len(rows)-1] + [i for i in range(1, len(rows)) if rows[i][1] != rows[i-1][1]]
    request = out / "seek.txt"
    last_request = None
    next_i = 0
    while pending:
        n = total - len(pending)
        if n % 10 == 0:
            guard(4700)
            if (out / "cancel").exists():
                return
            if request.is_file():
                try:
                    content = request.read_text()
                    if content != last_request:
                        next_i = int(content.split()[0])
                        last_request = content
                except (OSError, IndexError, ValueError):
                    pass
        if preview:
            i = preview.pop(0)
            if i not in pending:
                continue
        else:
            i = next_i if next_i in pending else min(pending, key=lambda j: (j-next_i) % len(rows))
            next_i = i + 1
        place(i)
        for _ in range(6):
            data = read_pixels()
            if data is not None:
                break
        if data is None or data.shape != (738, 1152, 3):
            raise RuntimeError(f"Missing RGB pixels at tick {i}")
        temp = frames / "new.tmp"
        Image.fromarray(data).save(temp, "JPEG", quality=91)
        temp.replace(frames / f"{i:04d}.jpg")
        pending.remove(i)
        if n % 50 == 0:
            print("FRAME", i, n+1, "of", total, round((n+1)/(time.monotonic()-start), 2),
                  "fps", available_commit_mib(), "MiB free", flush=True)
    (out / "complete").write_text(str(len(rows)))
    print("RENDER_COMPLETE", len(rows), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, required=True)
    recorded = p.add_mutually_exclusive_group()
    recorded.add_argument("--sidecar", type=Path, help="Render the measured final 40 ticks only")
    recorded.add_argument("--archive", type=Path, help="Require a full physical FUEL recording")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    measured = None
    if args.sidecar is not None:
        from original_tail import load_tail
        measured = load_tail(args.trace, args.sidecar, args.slot)
    elif args.archive is not None:
        from physical_archive import load_match
        measured = load_match(args.trace, args.archive, args.slot)
    rows = measured.rows if measured is not None else trace["paths"][args.slot]
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = args.out / "path.json"
    if (args.out/"physical.json").exists():
        raise ValueError("Cannot render into a live physics rerun")
    if any((args.out/"frames").glob("*.jpg")):
        marker = "original_tail.json" if args.sidecar else "recorded.json" if args.archive else None
        existing = [name for name in ("original_tail.json","recorded.json") if (args.out/name).exists()]
        if (existing != ([marker] if marker else []) or not manifest.exists()
                or (marker and json.loads((args.out/marker).read_text()) != measured.metadata)):
            raise ValueError("Choose a separate directory for this recording")
    if manifest.exists() and json.loads(manifest.read_text()) != rows:
        raise ValueError("Choose a fresh output directory for a different match")
    if measured is None and any((args.out/n).exists() for n in ("recorded.json","original_tail.json")):
        raise ValueError("This replay requires measured body positions")
    if measured is not None:
        measured.save(args.out)
    else:
        manifest.write_text(json.dumps(rows))
    guard(14500)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=640, height=360,
                             extra_args=list(CAMERA_KIT_ARGS)))
    try:
        render(app, trace, args.slot, args.out, measured)
    except Exception:
        traceback.print_exc()
        (args.out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
