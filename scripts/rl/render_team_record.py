"""Render three measured robots on one physical FUEL field. No simulation steps.

python scripts/rl/render_team_record.py --archive seed_9918_example.npy --out replay

The four lower views use a single robot per frame. focus.json holds zero-based
robot indices. screen.json is [tick][robot][x,y] in the 1152x576 upper view.
Use --plan-only to validate a full recording and export these two arrays on CPU.
Use --field-only in a separate output directory for a 1152x576 spectator-only
render. Both modes save the same camera plan for downstream exports.
Keep recordings in the original <run>-audit/full_physics directory next to
their run's capture and result files to identify the recorded hopper.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from frc_rebuilt.competition_robot import (
    CAD_HORIZONTAL_RETRACT_M,
    CAMERA_PRIM_PATHS, CAMERA_SURROUND_NAMES, NET_EXTENDED_CORNERS,
    ROBOT_ROOT_PATH, camera_orientation_wxyz, quat_wxyz_to_matrix, rope_points,
)
from frc_rebuilt.rl.auxiliary_memory import available_commit_mib
from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS, validate_camera_prim
from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE, author_fuel_skirt
from frc_rebuilt.rl.team_timing import AUTO_TICKS, MATCH_FRAMES, frame_count

TEMPLATE = ROOT/"assets"/"rl"/GUARDED_TEMPLATE[0]
CONTACT_OVERLAYS = {
    "v15": "fuel_foam_roller_contact_v1",
    "v13": "fuel_skirt_retry_clearance_foam_core_v1",
    "v14": "fuel_skirt_retry_clearance_foam_core_v2",
    "v12": "fuel_skirt_retry_clearance_foam_v1",
    "v9": "fuel_skirt_retry_v1",
    "v10": "fuel_skirt_retry_clearance_v1",
    "v11": "fuel_skirt_retry_clearance_hopper_v1",
}
TICKS, ROBOTS, FUEL = MATCH_FRAMES, 3, 504
HOLD_TICKS = 40
SLIDES = ("horizontal_retract", "vertical_lower", "shooter_lower")
WIDTH_RATIO = 1.23  # horizontal aperture / focal length, matching the solo spectator
BACK = np.array([.48, 0., math.sqrt(1.-.48**2)])  # towards the spectator
RIGHT = np.array([0., 1., 0.])
UP = np.cross(BACK, RIGHT)
AXES = np.stack((RIGHT, UP, BACK), axis=1)
ROOTS = (ROBOT_ROOT_PATH, *[ROBOT_ROOT_PATH.replace("/Robot/", f"/RobotMate{i}/", 1)
                             for i in range(1, ROBOTS)])


def mounted_path(index, name):
    return CAMERA_PRIM_PATHS[name].replace(ROBOT_ROOT_PATH, ROOTS[index], 1)


def validate(data):
    pause = len(data) - TICKS
    if data.shape != (frame_count(pause), ROBOTS) or not data.dtype.names:
        raise ValueError("Expected a full three-robot physical recording")
    if not np.all(data["tick"] == np.arange(len(data))[:,None]):
        raise ValueError("Incomplete or out-of-order recording tick")
    disabled = np.zeros(len(data), bool)
    disabled[AUTO_TICKS:AUTO_TICKS+pause] = True
    if not np.all((data["phase"] == "disabled") == disabled[:,None]):
        raise ValueError("Missing or misplaced disabled frames")
    if pause:
        parked = data["action"][disabled]
        # The storage posture may be held. Drive, intake, feeder and ferry
        # must be off, and a previous feed may not launch after the horn.
        if (not np.isfinite(parked).all() or np.any(parked[:,:,:3]!=0)
                or np.any(parked[:,:,[3,5,6]]>=0)
                or np.any(np.diff(data["shots"][AUTO_TICKS:AUTO_TICKS+pause+1],axis=0))):
            raise ValueError("Active command or physical release during AUTO pause")
    for name in ("chassis_xyz", "chassis_wxyz", "intake_rad", *SLIDES):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Invalid {name} in physical recording")
    if not np.allclose(np.linalg.norm(data["chassis_wxyz"], axis=2), 1., atol=1.e-4):
        raise ValueError("Invalid chassis quaternion")
    fuel = data["fuel"]
    if (fuel.shape != (len(data), ROBOTS, FUEL, 3) or not np.isfinite(fuel[:,0]).all()
            or any(not np.array_equal(fuel[:,0], fuel[:,i]) for i in range(1, ROBOTS))):
        raise ValueError("Expected one shared set of 504 measured FUEL positions")


def choose_focus(data):
    """Maximize coverage of real volleys, passes and pickups with 4 s minimum shots."""
    def activity(key):
        # Include one second before the first release and a brief tail.
        delta = np.maximum(0, np.diff(data[key], axis=0, prepend=data[key][:1]))
        window = np.lib.stride_tricks.sliding_window_view(
            np.pad(delta, ((6,10),(0,0))), 17, axis=0)
        return np.minimum(1., np.sum(window, axis=2)/7.)

    phase = data["phase"]
    score = (4.*activity("shots") + .7*activity("goals") + 2.75*activity("load")
             + .16*np.isin(phase, ("collect", "ferry", "home")))
    # At each boundary either hold another tick or take a complete minimum
    # shot on a new robot. Ties stay put, including idle stretches.
    n = len(data)
    sums = np.vstack([np.zeros(ROBOTS), score.cumsum(axis=0)])
    best = np.full_like(sums, -np.inf)
    best[HOLD_TICKS] = sums[HOLD_TICKS]
    cut = np.full(best.shape, -1, dtype=int)
    for end in range(HOLD_TICKS+1, n+1):
        best[end] = best[end-1]+score[end-1]
        start = end-HOLD_TICKS
        if start < HOLD_TICKS:
            continue
        prev = int(np.argmax(best[start]))
        switch = best[start,prev]+sums[end]-sums[start]-27.
        take = switch > best[end]
        best[end,take] = switch[take]
        cut[end,take] = prev
    choice = np.empty(n, dtype=int)
    end, robot = n, int(np.argmax(best[n]))
    while end > 0:
        other = cut[end,robot]
        start = end - (HOLD_TICKS if other >= 0 else 1)
        choice[start:end] = robot
        if other >= 0:
            robot = other
        end = start
    return choice


def bounds(xyz):
    """Keep the full robot footprints and the scoring structure in frame."""
    corners = np.array(list(product((-.88,.88),(-.88,.88),(-.08,1.2))))
    robots = (xyz[:,:,None,:]+corners).reshape(len(xyz), -1, 3)
    hub = np.array(list(product((-.82,.82),(-4.47,-2.82),(0.,2.3))))
    return np.concatenate([robots, np.broadcast_to(hub,(len(xyz),*hub.shape))], axis=1)


def smooth(values, radius):
    weights = np.hanning(2*radius+1)
    return np.convolve(np.pad(values, radius, mode="edge"), weights/weights.sum(), "valid")


def spectator(xyz):
    """Fit perspective frusta in a fixed camera basis, smoothing only the spectator."""
    camera = bounds(xyz) @ AXES
    x, y, z = np.moveaxis(camera,-1,0)
    hx, hy = WIDTH_RATIO*.46, WIDTH_RATIO*.217

    def fit(v, slope):
        # Solve z_eye >= z + abs(v - v_eye)/slope for all corners.
        hi, lo = (z+v/slope).max(axis=1), (z-v/slope).max(axis=1)
        return (hi-lo)*slope/2, (hi+lo)/2

    cx, dx = fit(x,hx)
    cy, dy = fit(y,hy)
    # When the robots span both trenches, use spare width for the neutral
    # zone instead of centering a wide view behind the alliance wall.
    slack = np.maximum(0, dy-dx)*hx
    cx = smooth(cx-np.clip(cx,-slack,slack), 22)
    cy = smooth(cy, 22)
    required = np.maximum(9., (z+np.maximum(
        np.abs(x-cx[:,None])/hx, np.abs(y-cy[:,None])/hy)).max(axis=1))
    # Each window contributing to the smoothed zoom includes the current
    # frame, guaranteeing headroom even when a robot changes direction.
    radius = 16
    peak = np.lib.stride_tricks.sliding_window_view(
        np.pad(required, radius, mode="edge"), 2*radius+1).max(axis=1)
    distance = smooth(peak, radius)
    eye = np.column_stack((cx,cy,distance)) @ AXES.T
    local = (xyz+[0.,0.,.35]-eye[:,None,:]) @ AXES
    pixels = [576,288] + local[...,:2]/-local[...,2:]*[1,-1]*(1152/WIDTH_RATIO)
    return eye, np.rint(pixels).astype(int)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(path, info):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(info, allow_nan=False), encoding="utf8")
    temp.replace(path)


def recorded_contract(path):
    """Read the contact version for this exact recording, never today's run settings."""
    archive = path.resolve()
    audit = archive.parent.parent
    if archive.parent.name != "full_physics" or not audit.name.endswith("-audit"):
        return None  # Legacy standalone recording.
    run = audit.with_name(audit.name.removesuffix("-audit"))
    captures = list(run.glob("????_capture.json"))
    if not captures:
        return None
    matches = []
    for capture in captures:
        # Seeds can repeat after a restart. Only the full recording path is unique.
        source = Path(json.loads(capture.read_bytes())["archive"])
        if source.name == archive.name and source.resolve() == archive:
            matches.append(capture.name[:4])
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous recording provenance")
    index = matches[0]
    result = json.loads((run/f"{index}_result.json").read_bytes())
    if result.get("index") != int(index):
        raise ValueError("Recording result index mismatch")
    contract = result.get("contact_contract")
    if contract is None:
        return None  # Pre-contract team matches used the original hopper.
    if (not isinstance(contract, dict) or contract.get("version") != 1
            or contract.get("template") not in CONTACT_OVERLAYS
            or contract.get("overlay") != CONTACT_OVERLAYS[contract["template"]]
            or contract.get("sha256") != GUARDED_TEMPLATE[1]):
        raise ValueError("Unsupported recording contact contract")
    return contract


def prepare(path, out, *, field_only=False):
    contract = recorded_contract(path)
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    validate(data)
    focus = choose_focus(data)
    eye, pixel = spectator(data["chassis_xyz"])
    info = dict(version=1, archive=path.name, sha256=digest(path), template=GUARDED_TEMPLATE[1],
                frames=len(data), cameras=[] if field_only else list(CAMERA_SURROUND_NAMES),
                robot_order=["right", "left", "hub"], scores=data["goals"][-1].tolist())
    # Keep old five-view metadata byte-compatible. A spectator-only render
    # has a distinct marker so a resume can never mix frame dimensions.
    if contract is not None:
        info["contact_contract"] = contract
    if field_only:
        info["field_only"] = True
    marker = out/"team_render.json"
    # A supervisor started before contact metadata was introduced still
    # verifies its own exact field-only marker. Its original robot is v10.
    # Pin the verified contract separately before the first frame, so either
    # version can revisit this plan without losing the archive/mode checks.
    pin = out/"team_render_contract.json"
    if (field_only and contract is not None and contract["template"] == "v10"
            and marker.is_file() and json.loads(marker.read_bytes()) ==
            {k: v for k, v in info.items() if k != "contact_contract"}):
        marker = pin
    elif pin.exists():
        raise ValueError("Inconsistent legacy team render mode or recording contract")
    if marker.exists():
        if json.loads(marker.read_bytes()) != info:
            raise ValueError("Use a different directory for a different team archive or render mode")
    elif (out/"complete").exists() or (out/"ready.json").exists() or any((out/"frames").glob("*")):
        raise ValueError("Unrelated frames in output directory")
    (out/"frames").mkdir(parents=True, exist_ok=True)
    publish(marker, info)
    publish(out/"focus.json", focus.tolist())
    publish(out/"screen.json", pixel.tolist())
    print("TEAM_PLAN", info, "focus", np.bincount(focus, minlength=3).tolist(), flush=True)
    return data, eye, focus


def recorded_net(dx, dz, local, *, hopper_v11):
    """Rebuild the knots from the two measured slides, including their relative lag."""
    if hopper_v11:
        from frc_rebuilt.rl.hopper import SAG_M, measured_corners
        anchors = measured_corners(dx, dz)
        if dx >= -.5 * CAD_HORIZONTAL_RETRACT_M:
            return anchors, rope_points(anchors, local, sag_m=SAG_M), True
    else:
        anchors = NET_EXTENDED_CORNERS.copy()
        anchors[:2, 2] += dz
        anchors[2:, 0] += dx
    return anchors, rope_points(anchors, local), False


class Robot:
    """Bindings to exactly one measured articulation in the display stage."""

    def __init__(self, stage, root, *, hopper_v11=False):
        from pxr import UsdGeom
        body = stage.GetPrimAtPath(root)
        self.xyz = body.GetAttribute("xformOp:translate")
        self.quat = body.GetAttribute("xformOp:orient")
        def link(part):
            return UsdGeom.Xformable(stage.GetPrimAtPath(root+"/CADMechanisms/"+part))
        self.slide = link("HorizontalExtension").AddTranslateOp()
        self.lift = link("VerticalExtension").AddTranslateOp()
        self.launcher = link("ShooterRetract").AddTranslateOp()
        self.fold = link("Intake").AddRotateYOp()
        net = root + "/chassis/NetMotion"
        self.ropes = stage.GetPrimAtPath(net+"/Ropes").GetAttribute("points")
        self.knots = [stage.GetPrimAtPath(net+f"/CornerKnot_{i}").GetAttribute("xformOp:translate")
                      for i in range(4)]
        self.curtain = None
        if hopper_v11:
            path = root + "/CADMechanisms/VerticalExtension/NetColliders/FrontCurtain"
            self.curtain = stage.GetPrimAtPath(path).GetAttribute("visibility")

    def place(self, state, fuel):
        from pxr import Gf, Vt
        xyz, q = state["chassis_xyz"], state["chassis_wxyz"]
        self.xyz.Set(Gf.Vec3d(*map(float,xyz)))
        self.quat.Set(Gf.Quatf(*map(float,q)))
        dx, dz, lower = (float(state[key]) for key in SLIDES)
        self.slide.Set(Gf.Vec3d(dx,0.,0.))
        self.lift.Set(Gf.Vec3d(0.,0.,dz))
        self.launcher.Set(Gf.Vec3d(0.,0.,lower))
        self.fold.Set(math.degrees(state["intake_rad"]))
        # Use the existing CAD net display function with measured anchors
        # and ball positions. Individual rope deflections are not archived.
        local = (fuel-xyz) @ quat_wxyz_to_matrix(q)
        corners, points, deployed = recorded_net(dx, dz, local, hopper_v11=self.curtain is not None)
        if self.curtain is not None:
            self.curtain.Set("inherited" if deployed else "invisible")
        for knot, corner in zip(self.knots, corners, strict=True):
            knot.Set(Gf.Vec3d(*map(float,corner)))
        self.ropes.Set(Vt.Vec3fArray.FromNumpy(points))


class Scene:
    """One field, three robot roots and optional mounted camera proxies."""
    spectator_path = "/World/Spectator"

    def __init__(self, stage, *, field_only=False, hopper_v11=False):
        from pxr import Sdf, UsdGeom, UsdLux, Gf
        if digest(TEMPLATE) != GUARDED_TEMPLATE[1]:
            raise ValueError("Team contact template digest mismatch")
        self.stage = stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
        world.GetReferences().AddReference(TEMPLATE.as_posix())
        author_fuel_skirt(stage, "/World")
        if hopper_v11:
            from frc_rebuilt.rl.hopper import author_hopper
            author_hopper(stage, "/World")
        # As in TeamEnv, the first robot is already present. Copy only the
        # articulation and all its mounts, never the field or FUEL prims.
        source = stage.Flatten()
        for root in ROOTS[1:]:
            if not Sdf.CopySpec(source, "/World/Robot", stage.GetRootLayer(), root.rsplit("/",1)[0]):
                raise RuntimeError(f"Could not clone {root}")
        del source
        UsdLux.DomeLight.Define(stage, "/World/Lights/Dome").CreateIntensityAttr(850)
        self.robots = [Robot(stage, root, hopper_v11=hopper_v11) for root in ROOTS]
        self.positions = [stage.GetPrimAtPath(f"/World/Fuel/Fuel_{i:03d}").GetAttribute("xformOp:translate")
                          for i in range(FUEL)]
        self.previous = None
        camera = UsdGeom.Camera.Define(stage, self.spectator_path)
        camera.CreateFocalLengthAttr(20.955/WIDTH_RATIO)
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(20.955/2)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.05, 200.))
        self.eye_op = camera.AddTranslateOp()
        camera.AddOrientOp().Set(Gf.Quatf(*map(float,camera_orientation_wxyz(-BACK))))
        self.mounts, self.feeds, self.lenses = [], [], []
        if field_only:
            return
        for i in range(ROBOTS):
            row = []
            for name in CAMERA_SURROUND_NAMES:
                path = mounted_path(i, name)
                validate_camera_prim(stage, path, name)
                row.append(stage.GetPrimAtPath(path))
            self.mounts.append(row)
        for name, prim in zip(CAMERA_SURROUND_NAMES, self.mounts[0], strict=True):
            # Copy the actual optics once. The mount's composed world matrix
            # supplies chassis tilt, fold motion and lens alignment each tick.
            path = f"/World/Focus_{name}"
            proxy = UsdGeom.Camera.Define(stage, path)
            for attr in ("horizontalAperture", "verticalAperture", "focalLength", "clippingRange"):
                value = prim.GetAttribute(attr).Get()
                if any(arm[len(self.feeds)].GetAttribute(attr).Get() != value for arm in self.mounts):
                    raise ValueError(f"Mismatched {name} optics across the team")
                proxy.GetPrim().GetAttribute(attr).Set(value)
            self.feeds.append(path)
            self.lenses.append(proxy.AddTransformOp())

    def place(self, frame, focus, eye):
        from pxr import Sdf, UsdGeom, Gf
        fuel = frame["fuel"][0]
        changed = (range(FUEL) if self.previous is None
                   else np.flatnonzero(np.any(fuel!=self.previous,axis=1)))
        with Sdf.ChangeBlock():
            self.eye_op.Set(Gf.Vec3d(*map(float,eye)))
            for arm, row in zip(self.robots, frame, strict=True):
                arm.place(row, fuel)
            for j in changed:
                self.positions[j].Set(Gf.Vec3d(*map(float,fuel[j])))
        self.previous = fuel
        if not self.feeds:
            return
        # Rebuild the transform cache after committing the measured pose.
        cache = UsdGeom.XformCache()
        transforms = [cache.GetLocalToWorldTransform(p) for p in self.mounts[focus]]
        with Sdf.ChangeBlock():
            for op, world in zip(self.lenses, transforms, strict=True):
                op.Set(world)


def guard(threshold):
    free = available_commit_mib()
    if free is not None and free < threshold:
        raise RuntimeError(f"Stop optional team rendering to protect training, {free} MiB commit free")


def combine(images, *, field_only=False):
    if len(images) != (1 if field_only else 5):
        return None
    for i, frame in enumerate(images):
        shape = (576,1152) if i == 0 else (162,288)
        if (frame is None or frame.ndim != 3 or frame.shape[:2] != shape
                or frame.shape[2] < 3 or frame.dtype != np.uint8 or not frame[:,:,:3].any()):
            return None
    top = images[0][:,:,:3]
    if field_only:
        return top
    return np.vstack([top,np.hstack([a[:,:,:3] for a in images[1:]])])


def render(app, out, data, eyes, focus, *, field_only=False, hopper_v11=False):
    import omni.usd
    import omni.replicator.core as rep
    from PIL import Image
    context = omni.usd.get_context()
    context.new_stage()
    scene = Scene(context.get_stage(), field_only=field_only, hopper_v11=hopper_v11)
    scene.place(data[0],focus[0],eyes[0])
    rep.orchestrator.set_capture_on_play(False)
    for _ in range(6):
        app.update()
    products, sensors = [], []
    for i, path in enumerate([scene.spectator_path,*scene.feeds]):
        render_product = rep.create.render_product(path, (1152,576) if i == 0 else (288,162))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([render_product])
        products.append(render_product)
        sensors.append(rgb)

    def capture(attempts, tick):
        for _ in range(attempts):
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=True)
            pixels = combine([s.get_data() for s in sensors], field_only=field_only)
            if pixels is not None:
                return pixels
        raise RuntimeError(f"Missing or empty RGB image at tick {tick}")

    for _ in range(15):
        app.update()
    capture(25,0)
    frames = out/"frames"
    temp = frames/"new.tmp"
    start, count = time.monotonic(), 0
    for i, frame in enumerate(data):
        if i%10 == 0:
            guard(4700)
            if (out/"cancel").exists():
                return
        dest = frames/f"{i:04d}.jpg"
        if dest.exists():
            continue
        scene.place(frame,focus[i],eyes[i])
        if not field_only and i and focus[i] != focus[i-1]:
            # Clear temporal history after a camera cut with a second
            # read of the same archived frame, never a simulation tick.
            capture(6,i)
        pixels = capture(6,i)
        Image.fromarray(pixels).save(temp, "JPEG", quality=93)
        temp.replace(dest)
        count += 1
        if count%50 == 1:
            fps = count/max(.001,time.monotonic()-start)
            print("FRAME",i,"of",len(data),"focus",focus[i],round(fps,2),"fps",
                  available_commit_mib(),"MiB free",flush=True)
    publish(out/"complete", len(data))
    print("RENDER_COMPLETE",len(data),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--plan-only",action="store_true")
    parser.add_argument("--field-only",action="store_true",
                        help="Render only the 1152x576 field view without the onboard camera strip")
    args = parser.parse_args()
    plan = prepare(args.archive, args.out, field_only=args.field_only)
    if args.plan_only:
        return
    info = json.loads((args.out/"team_render.json").read_bytes())
    hopper_v11 = info.get("contact_contract", {}).get("template") == "v11"
    guard(14500)
    os.environ["FRC_FIELD"] = "official"
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, width=640, height=360,
                             extra_args=list(CAMERA_KIT_ARGS)))
    try:
        render(app, args.out, *plan, field_only=args.field_only, hopper_v11=hopper_v11)
    except Exception:
        traceback.print_exc()
        (args.out/"error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
