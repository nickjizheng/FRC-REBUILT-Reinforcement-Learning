"""Chassis-frame contact geometry and finite-torque motor drives.

All dimensions in metres. The proxy layout fits the split CAD envelope. The
compressed gaps, traction, motor inertias and torque limits are estimates to
calibrate on the actual mechanism. No FUEL body is a child of these links.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PHYSICS_HZ = 240


def _axes():
    """Analytic cylinders of the local 1678 STEP in the runtime CAD frame."""
    path = Path(__file__).resolve().parents[2] / "assets/robot_runtime/roller_axes.csv"
    with path.open(encoding="utf-8") as source:
        return {
            row["subassembly"]: tuple(float(row[col]) / 1000 for col in
                                     ("x_mm", "z_mm", "radius_mm", "y_min_mm", "y_max_mm"))
            for row in csv.DictReader(source)
        }


AXES = _axes()
DRUM_X, DRUM_Z, DRUM_RADIUS, _, _ = AXES["Drum _1_april2"]
DRUM = (DRUM_X, 0., DRUM_Z)
HOOD_ANGLE = math.atan2(AXES["Hood Roller _1_"][1] - DRUM_Z,
                        AXES["Hood Roller _1_"][0] - DRUM_X)
MUZZLE = (-.33647, 0., .55051)
SURFACE_SPEED_RATIO = 1.30
MAX_SURFACE_MPS = 13.
HOOD_ZERO_DEG = 71.
# The first packed rows load the drum differently from later, separated balls.
# Keep both sides of the vertical feed at the same surface speed.
GUIDE_BASE_MPS = 5.0
GUIDE_STREAM_MPS = 6.25
# Run the deck just below guide surface speed so the tunnel pulls the
# stream apart. A slower first row avoids overloading the common drum.
BED_NOMINAL_MPS = 2.35
BED_BASE_MPS = 1.93875
BED_STREAM_MPS = 6.0865
BED_PACKED_MPS = 3.29
BED_FOLD_MPS = .60
PICKUP_FEED_RATIO = 1.85
UPPER_RADIUS_M = .0254  # 2 in OD on the v11 compact transfer shaft.
SUSTAINED_SPEED_TRIM_MPS = .20

# Added to the measured bed. The last five shafts and the kicker stay fixed
# so the compression gap and the entry angle into the shooter do not change.
BED_PIVOT = (AXES["Wheel Roller _1_"][0], 0., AXES["Wheel Roller _1_"][1])
TILT_SHAFTS = frozenset(("bridge", "bed_0", "bed_1", "bed_2"))
TILT_MASS_KG = .42
TILT_LIMIT_DEG = 12.
GATE_CENTER = (-.268, 0., .351)
GATE_RADIUS = .011
GATE_STROKE = .087
GATE_MASS_KG = .16


def surface_speed(exit_mps: float) -> float:
    return max(0., min(exit_mps * SURFACE_SPEED_RATIO, MAX_SURFACE_MPS))


@dataclass(frozen=True)
class Roller:
    name: str
    x: float
    z: float
    radius: float
    surface_mps: float
    group: str
    torque_nm: float = 4.0
    mass_kg: float = 0.22
    y: float = 0.
    width: float = .630

    @property
    def joint(self):
        return f"roller_{self.name}"


def measured(part, name, speed, group, torque=4., mass=.22):
    x, z, radius, lo, hi = AXES[part]
    if part.startswith("Hood"):
        # Convert the deployed CAD centers to the pitch carrier's zero frame.
        x, z = x - DRUM_X, z - DRUM_Z
        c, s = math.cos(HOOD_ANGLE), math.sin(HOOD_ANGLE)
        x, z = c * x + s * z, -s * x + c * z
    return Roller(name, x, z, radius, speed, group, torque, mass, (lo + hi) / 2, hi - lo)


# Positive Y rotation moves the bottom of a roller towards -X. The front
# pair lifts a ball over the bumper. At the rear a second pair feeds a
# pivoting flywheel assembly. The two shooter offsets are in the hood frame.
ROLLERS = (
    Roller("pickup", .493, .161, .031, 2.6, "intake", 9.),
    Roller("outer", .493, .246, .031, 2.6, "intake", 9.),
    Roller("transfer", .469, .342, .033, 2.9, "transfer", 8.),
    Roller("scoop", .326, .071, .030, -3.0, "intake", 9.),
    Roller("inner", .299, .161, .025, -2.8, "transfer", 12.),
    Roller("crest", .300, .245, .028, -2.4, "transfer", 9.),
    # Added driven transfer shaft between the last intake roller and the
    # first measured tube. Their original 93 mm gap swallowed compressed
    # FUEL below the deck. Its crown is level with the first tube (249 mm).
    Roller("bridge", .228, .230, .019, -BED_NOMINAL_MPS, "bed", 4., width=.60),
    *(measured(part, f"bed_{i}", -BED_NOMINAL_MPS, "bed") for i, part in enumerate((
        "Tube Roller _3_", "Tube Roller _2_", "Tube Roller _1_", "Wheel Roller _1_",
        "Drive Wheel Roller _1_", "Wheel Roller _2_", "Tube Roller _4_", "Tube Roller _5_",
    ))),
    *(measured(part, f"guide_{i}", -GUIDE_BASE_MPS, "feed", 5.) for i, part in enumerate((
        "Drive Bed Roller _1_april2", "Bed Roller _1_april2", "Bed Roller _2_april2",
        "Bed Roller _3_april2", "Bed Roller _4_april2",
    ))),
    measured("Kicker _1_april2", "kicker", GUIDE_BASE_MPS, "feed", 7.),
    measured("Drum _1_april2", "launch_rear", -1., "launch", 24., .85),
    measured("Hood Roller _1_", "launch_front", 1., "launch", 8., .32),
    measured("Hood Roller _2_", "launch_top", 1., "launch", 8., .32),
)


def motor_targets(*, intake: bool, feed: bool, exit_mps: float, pitch_deg: float,
                  score_feed: bool = False, clear_bridge: bool = False,
                  guide_mps: float = GUIDE_BASE_MPS, clear_pickup: bool = False,
                  load: int = 0, intake_deployed: bool = True, clear_throat: bool = False,
                  small_transfer: bool = False, bed_override_mps: float | None = None,
                  stage_for_fold: bool = False, slide_relief: bool = False):
    """Return hood radians and axle rad/s. Braked axles still have finite torque."""
    # The floor brakes when collecting. Spinning it even at low duty packs
    # the first row into the idle kicker and preloads the launch wheels.
    speeds = {"intake": float(intake), "transfer": float(intake), "bed": float(feed),
              "feed": float(feed), "launch": surface_speed(exit_mps)}
    if (stage_for_fold and not feed and not intake and intake_deployed
            and not clear_pickup and 0 < load <= 2):
        # Lift off the crest, then walk the ball behind the folding arc.
        # Keep the pickup, guides and kicker braked throughout.
        speeds["transfer"] = .65
        speeds["bed"] = BED_FOLD_MPS / BED_NOMINAL_MPS
    if score_feed and feed:
        # Meter the packed first row at slower guide settings, then let
        # the faster guides pull the stream clear. Reverse only upstream.
        bed_mps = BED_BASE_MPS if guide_mps < GUIDE_STREAM_MPS else BED_STREAM_MPS
        # With the hood off its upper stop, meter the packed rows to limit
        # wheel droop. Blend back to stream speed as two rows leave the bed.
        if bed_override_mps is not None:
            bed_mps = bed_override_mps
        elif pitch_deg < HOOD_ZERO_DEG - .1 and load > 32:
            blend = max(0, 40 - load) / 8
            bed_mps = min(bed_mps, BED_PACKED_MPS + blend * (BED_STREAM_MPS - BED_PACKED_MPS))
        speeds["bed"] = (bed_mps / BED_NOMINAL_MPS) * (-.6 if clear_bridge else 1.)
        # A packed arch can rest entirely on the crest and transfer shaft,
        # above the tilting bed. Unload these internal rollers during a shot
        # even when the field pickup was switched off by a pending fold.
        speeds["intake"] = float(intake) * PICKUP_FEED_RATIO
        speeds["transfer"] = float(intake_deployed) * PICKUP_FEED_RATIO
        speeds["feed"] = guide_mps / GUIDE_BASE_MPS
        if clear_throat and load == 1:
            # A single pinched ball needs relief on both sides of the
            # vertical channel. The drum and hood stay at firing speed.
            speeds["feed"] = -.75 / GUIDE_BASE_MPS
    # Both sides of the front pinch have to back off together. This is a
    # low-speed outward roller command, independent of the bed and guides.
    if (slide_relief and intake and intake_deployed and not feed
            and not (clear_pickup or clear_throat or clear_bridge or stage_for_fold)):
        speeds["intake"] = speeds["transfer"] = -.35
    reverse_inner = clear_pickup or (score_feed and feed and clear_bridge)
    return {
        r.joint: r.surface_mps * speeds[r.group] /
        (UPPER_RADIUS_M if small_transfer and r.name == "transfer" else r.radius) *
        (-1 if reverse_inner and r.name in ("inner", "crest", "scoop") else 1)
        for r in ROLLERS
    }, math.radians(min(0., pitch_deg - HOOD_ZERO_DEG))


def _build_gate(sb, root: str):
    """Spring-return stop across the throat, below first drum contact."""
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = sb.stage
    path = f"{root}/throat_gate_body"
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*GATE_CENTER))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(GATE_MASS_KG)
    bar = UsdGeom.Cylinder.Define(stage, f"{path}/stop")
    bar.CreateAxisAttr("Y")
    bar.CreateHeightAttr(.626)
    bar.CreateRadiusAttr(GATE_RADIUS)
    prim = bar.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    sb.PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.003)
    sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        sb._preview_material("feeder_stop", (.22, .25, .28, 1.))
    )
    joint = UsdPhysics.PrismaticJoint.Define(stage, f"{root}/joints/throat_gate")
    joint.CreateBody0Rel().SetTargets([f"{root}/chassis"])
    joint.CreateBody1Rel().SetTargets([path])
    joint.CreateAxisAttr("X")
    joint.CreateLocalPos0Attr(Gf.Vec3f(*GATE_CENTER))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLowerLimitAttr(0.)
    joint.CreateUpperLimitAttr(GATE_STROKE)
    sb.PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateMaxJointVelocityAttr(2.)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateTargetPositionAttr(0.)
    drive.CreateStiffnessAttr(8500.)
    drive.CreateDampingAttr(75.)
    drive.CreateMaxForceAttr(120.)


def build_rollers(sb, root: str, intake_pivot) -> None:
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = sb.stage
    material = sb.UsdShade.Material.Define(stage, "/World/PhysicsMaterials/Grip")
    rubber = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    rubber.CreateStaticFrictionAttr(1.4)
    rubber.CreateDynamicFrictionAttr(1.2)
    rubber.CreateRestitutionAttr(0.0)

    def axle(name, center, parent, anchor, mass, effort, damping, stiffness=0.0):
        path = f"{root}/{name}_body"
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(mass)
        sb.PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim()).CreateMaxAngularVelocityAttr(45000.0)
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/{name}")
        joint.CreateBody0Rel().SetTargets([parent])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, anchor)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetVelocityAttr(0)
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(effort)
        return path, joint

    hood, hinge = axle("hood_pitch", DRUM, f"{root}/chassis",
                       DRUM, .4, 50., 3., 150.)
    hinge.CreateLowerLimitAttr(-45.)
    hinge.CreateUpperLimitAttr(0.)
    # The carrier has no collision of its own. Give it a finite inertia.
    inertia = UsdPhysics.MassAPI(stage.GetPrimAtPath(hood))
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(.014, .006, .014))
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
    _build_gate(sb, root)
    bed, hinge = axle("bed_tilt", BED_PIVOT, f"{root}/chassis",
                      BED_PIVOT, TILT_MASS_KG, 20., 10., 400.)
    hinge.CreateLowerLimitAttr(-TILT_LIMIT_DEG)
    hinge.CreateUpperLimitAttr(0.)
    sb.PhysxSchema.PhysxJointAPI.Apply(hinge.GetPrim()).CreateMaxJointVelocityAttr(60.)
    frame = UsdPhysics.MassAPI(stage.GetPrimAtPath(bed))
    frame.CreateDiagonalInertiaAttr(Gf.Vec3f(.014, .003, .017))
    frame.CreateCenterOfMassAttr(Gf.Vec3f(.12, 0., .025))
    for roller in ROLLERS:
        center = np.array([roller.x, roller.y, roller.z])
        parent, anchor = f"{root}/chassis", center
        if roller.group == "launch" and roller.name != "launch_rear":
            parent, center = hood, center + DRUM
        elif roller.name in TILT_SHAFTS:
            parent, anchor = bed, center - BED_PIVOT
        elif roller.group in ("intake", "transfer"):
            # Keep the transfer axle on the folding carrier or the outer
            # roller passes through it during the first 20 degrees of travel.
            parent, anchor = f"{root}/CADMechanisms/Intake", center - intake_pivot
        path, _ = axle(roller.joint, center, parent, anchor,
                       roller.mass_kg, roller.torque_nm, .35)
        if roller.group == "launch":
            # Reflected inertia of shaft, drums and geared motor at the axle.
            UsdPhysics.MassAPI(stage.GetPrimAtPath(path)).CreateDiagonalInertiaAttr(
                Gf.Vec3f(.032, .009, .032) if roller.name == "launch_rear" else Gf.Vec3f(.011, .00045, .011)
            )
        shape = UsdGeom.Cylinder.Define(stage, f"{path}/rubber")
        shape.CreateAxisAttr("Y")
        shape.CreateRadiusAttr(roller.radius)
        shape.CreateHeightAttr(roller.width)
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        contact = sb.PhysxSchema.PhysxCollisionAPI.Apply(prim)
        contact.CreateContactOffsetAttr(.003)
        contact.CreateRestOffsetAttr(0.)
        sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
        if roller.name == "bridge":
            # This additional shaft has no matching mesh in the original CAD.
            look = sb._preview_material("transfer_rubber", (.016, .020, .024, 1.))
            sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(look)
        elif not sb.debug_colliders:
            shape.MakeInvisible()

def step_frame(sim, *, render: bool):
    """Advance 1/60 s. A Kit render steps rendering_dt, a bare step physics_dt."""
    if render:
        sim.step(render=True)
    else:
        for _ in range(PHYSICS_HZ // 60):
            sim.step(render=False)
