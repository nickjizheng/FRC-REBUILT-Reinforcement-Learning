"""RTX inspection of a 30 Hz hopper bench archive without re-simulating it.

FUEL positions are measured in the chassis frame. The flat-carpet camera uses
the recorded translation and heading, with tilt recovered from both depots.
The fold angle is recorded. Reconstruct rope contours from the local pile as
in the full-field replay. The CAD sheets stay visible throughout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rl import render_team_record as team


def plan(rows):
    result = []
    for i, r in enumerate(rows):
        if len(set(r["magazine"])) != r["load"] or (
                i and abs(r["time_s"]-rows[i-1]["time_s"]-1/30) > .001):
            raise ValueError(f"Inconsistent occupancy or sampling time at {i}")
        result.append(dict(frame=i, **{k:r[k] for k in ("time_s","load","phase","shots")}))
    return result


def attitude(row, local):
    # The original probe logged only heading. The 48 stationary DEPOT
    # centers lie on one plane, whose normal gives the missing roll/pitch.
    roll = pitch = 0.
    if len(local) == 504:
        depot = local[360:408].astype(float)
        _, values, axes = np.linalg.svd(depot-depot.mean(0),full_matrices=False)
        if values[1] < .1 or values[2] > .002:
            raise ValueError("DEPOT reference FUEL did not remain on the carpet")
        n = axes[-1]*np.sign(axes[-1,2])
        roll, pitch = math.atan2(n[1],n[2]), -math.asin(n[0])
    angles = .5*np.array([roll, pitch, row["yaw"]])
    a,b,c = np.cos(angles)
    d,e,f = np.sin(angles)
    return np.array([a*b*c+d*e*f, d*b*c-a*e*f, a*e*c+d*b*f, a*b*f-d*e*c])


def placement(row, local):
    t, yaw = row["time_s"], row["yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c,s,0], [-s,c,0], [0,0,1.]])
    xyz = np.asarray(row["xyz"])
    # Start with the pickup and arc around to the low, open side.
    angle = .39 + .35*math.cos(t*.31)
    aim = np.array([.045, 0., .358])
    eye = aim + [2.07*math.sin(angle), -2.07*math.cos(angle), .88 + .39*math.cos(t*.31)]
    return local@team.quat_wxyz_to_matrix(attitude(row,local)).T + xyz, eye@rot + xyz, aim@rot + xyz


def render(app, args, rows, positions):
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, UsdLux, UsdShade, Gf, Sdf
    from PIL import Image
    from scripts.rl.foam_surface import Display
    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    world.GetReferences().AddReference(team.TEMPLATE.as_posix())
    team.author_fuel_skirt(stage, "/World")
    display = Display(stage)
    root = team.ROOTS[0]
    robot = team.Robot(stage, root)
    fuel = [stage.GetPrimAtPath(f"/World/Fuel/Fuel_{i:03d}").GetAttribute("xformOp:translate")
            for i in range(team.FUEL)]
    light = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    light.CreateIntensityAttr(780)
    key = UsdLux.DistantLight.Define(stage, "/World/Lights/Key")
    key.CreateIntensityAttr(920)
    key.CreateAngleAttr(14.)
    key.AddRotateXYZOp().Set(Gf.Vec3f(36., 23., 10.))
    camera = UsdGeom.Camera.Define(stage, "/World/Observer")
    camera.CreateFocalLengthAttr(23.)
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(20.955*9/16)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 65.))
    eye_op, quat_op = camera.AddTranslateOp(), camera.AddOrientOp()

    def place(i):
        r = rows[i]
        balls, eye, aim = placement(r,positions[i])
        q = attitude(r,positions[i])
        state = dict(chassis_xyz=np.array(r["xyz"]), chassis_wxyz=q, intake_rad=r["fold_rad"],
            horizontal_retract=0., vertical_lower=0., shooter_lower=0.)
        with Sdf.ChangeBlock():
            eye_op.Set(Gf.Vec3d(*eye.tolist()))
            quat_op.Set(Gf.Quatf(*map(float, team.camera_orientation_wxyz(aim-eye))))
            robot.place(state, balls)
            for attr, value in zip(fuel, balls, strict=True):
                attr.Set(Gf.Vec3d(*value.tolist()))
        display.place(positions[i], balls, team.quat_wxyz_to_matrix(q).T)
    place(0)
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(6):
        app.update()
    product = rep.create.render_product("/World/Observer", (1600,900))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(15):
        app.update()
    indices = [0, min(143,len(rows)-1), len(rows)-1]
    if not args.preview:
        indices += list(range(len(rows)))
    frames = args.out/"frames"
    start = time.monotonic()
    for j, i in enumerate(indices):
        if (args.out/"cancel").exists():
            return
        if j % 10 == 0:
            team.guard(4200)
        target = frames/f"{i:04d}.jpg"
        if target.exists():
            continue
        place(i)
        for attempt in range(20):
            rep.orchestrator.step(rt_subframes=2 if j < 4 or i == 90 else 1,
                                  delta_time=0., pause_timeline=True)
            raw = rgb.get_data()
            if raw is not None and raw.shape[:2] == (900,1600) and raw[:,:,:3].any():
                if attempt >= (3 if j < 4 else 0):
                    break
        else:
            raise RuntimeError(f"No RGB frame at {i}")
        tmp = frames/"new.tmp"
        Image.fromarray(raw[:,:,:3]).save(tmp, "JPEG", quality=95)
        tmp.replace(target)
        if j < 4 or not i%60:
            print("FRAME", i, "of", len(rows), round((j+1)/(time.monotonic()-start),1),
                  "fps", team.available_commit_mib(), "MiB", flush=True)
    if not args.preview:
        (args.out/"complete").write_text(str(len(rows)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trial", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    source = args.trial
    report = json.loads((source/"result.json").read_bytes())
    rows = json.loads((source/"samples.json").read_bytes())
    positions = np.load(source/"local_fuel.npy", mmap_mode="r", allow_pickle=False)
    if (report["contact_contract"]["template"] not in ("v10","v12")
            or team.digest(team.TEMPLATE) != team.GUARDED_TEMPLATE[1]
            or positions.shape != (len(rows), 504, 3) or not np.isfinite(positions).all()
            or not all(r["deployed"] and r["extension"] > .999 for r in rows)):
        raise ValueError("Requires an original, fully deployed hopper capture")
    last = max(i for i,r in enumerate(rows) if r["phase"]=="settle")
    rows, positions = rows[:last+1],positions[:last+1]
    (args.out/"frames").mkdir(parents=True, exist_ok=True)
    for key, data in (("plan",plan(rows)), ("source", dict(
            source=str(source.resolve()), samples=team.digest(source/"samples.json"),
            positions=team.digest(source/"local_fuel.npy")))):
        dest = args.out/f"{key}.json"
        if dest.exists() and json.loads(dest.read_bytes()) != data:
            raise ValueError("Different archive at this destination")
        dest.write_text(json.dumps(data))
    team.guard(14500)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=640, height=360,
                             extra_args=list(team.CAMERA_KIT_ARGS)))
    try:
        render(app, args, rows, positions)
    finally:
        app.close()


if __name__ == "__main__":
    main()
