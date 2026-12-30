"""Passive hopper net supports. PhysX integrates gravity, spring and ball loads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Support:
    name: str
    axis: str
    mass: float
    stiffness: float
    damping: float
    travel: tuple[float, float]

    @property
    def drop(self):
        # Build above the static profile. An unloaded panel reaches it at
        # mg/k under normal gravity. No controller commands this movement.
        return self.mass * 9.81 / self.stiffness if self.axis == "Z" else 0.0


# Six hanging sections under tension between the two edge rows. Side
# lacing moves transversely under pressure. Travel limits approximate
# finite rope length, compliant contact handles smaller local deflections.
SUPPORTS = tuple(
    Support(
        f"net_roof_{row}_{col}",
        "Z",
        0.065,
        30.0 if col == 1 else 46.0,
        2.0,
        (-0.030, 0.014) if col == 1 else (-0.022, 0.014),
    )
    for row in range(2)
    for col in range(3)
) + (
    Support("net_lace_left", "Y", 0.045, 650.0, 6.0, (-0.016, 0.002)),
    Support("net_lace_right", "Y", 0.045, 650.0, 6.0, (-0.002, 0.016)),
)
TOTAL_MASS_KG = sum(s.mass for s in SUPPORTS)
_DROPS = np.array([s.drop for s in SUPPORTS[:6]], dtype=np.float32)


def panel_for_tile(index: int) -> Support | None:
    """Map 36 roof tiles and two side curtains to their dynamic supports."""
    if not 0 <= index < 38:
        raise ValueError("Unexpected net tile")
    if index >= 36:
        return SUPPORTS[index - 30]
    u, v = divmod(index, 6)
    if u in (0, 5):
        return None
    return SUPPORTS[3 * ((u - 1) // 2) + v // 2]


def deflections(positions):
    """Measured local travel relative to the gravity-settled roof surface."""
    q = np.asarray(positions, np.float32)
    return (q[:6] + _DROPS).reshape(2, 3), q[6:]


def build_supports(sb, robot_path: str, vertical_path: str, root: str):
    """Connect light collision panels to the moving rear rail of the hopper."""
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = sb.stage
    UsdGeom.Xform.Define(stage, root)
    for spec in SUPPORTS:
        path = f"{root}/{spec.name}"
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, spec.drop))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(spec.mass)
        joint = UsdPhysics.PrismaticJoint.Define(stage, f"{robot_path}/joints/{spec.name}")
        joint.CreateBody0Rel().SetTargets([vertical_path])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateAxisAttr(spec.axis)
        joint.CreateLowerLimitAttr(spec.travel[0])
        joint.CreateUpperLimitAttr(spec.travel[1])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, spec.drop))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateDampingAttr(spec.damping)
        drive.CreateStiffnessAttr(spec.stiffness)
        drive.CreateMaxForceAttr(60.0)
