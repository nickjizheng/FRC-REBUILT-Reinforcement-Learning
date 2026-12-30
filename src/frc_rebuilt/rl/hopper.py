"""v11 hardware option for the pinned split-CAD training articulation.

All dimensions are in metres. Keep the real pickup, pinch, shooter and
transport drives. Change the usable envelope, never the FUEL bodies.
"""
from __future__ import annotations

import numpy as np

from frc_rebuilt import net_suspension
from frc_rebuilt.competition_robot import (
    CAD_HORIZONTAL_RETRACT_M, CAD_VERTICAL_LOWER_M, CAD_INTAKE_PIVOT,
    _box_triangles, _four_corner_soft_net_collision_blocks,
)
from frc_rebuilt.rollers import BED_PIVOT, ROLLERS, UPPER_RADIUS_M

SAG_M = .022


def corners(extension):
    """The front rail telescopes up with the back, returning to the short net."""
    folded = np.array([[.1892, -.35, .519], [.1892, .35, .519],
                       [.355, -.35, .528], [.355, .35, .528]], np.float32)
    open_ = np.array([[.1892, -.359, .735], [.1892, .359, .735],
                      [.514, -.359, .735], [.514, .359, .735]], np.float32)
    return folded + float(extension) * (open_ - folded)


def measured_corners(horizontal_offset, vertical_offset):
    """Account for the two slides settling at slightly different times."""
    amount = float(np.clip(1. + vertical_offset / CAD_VERTICAL_LOWER_M, 0., 1.))
    result = corners(amount)
    result[2:, 0] += horizontal_offset + CAD_HORIZONTAL_RETRACT_M * (1. - amount)
    return result


def panels():
    roof = _four_corner_soft_net_collision_blocks(
        corners(1), center_sag_m=SAG_M, thickness_m=.014)
    sides = [_box_triangles((.165, .004, .118), (.351, sign*.359, .619))
             for sign in (-1, 1)]
    curtain = _box_triangles((.004, .359, .114), (.514, 0., .624))
    return [*roof, *sides, curtain]


def deck():
    """Preserve downhill feed toward the first fixed wheel (203 mm crown)."""
    return dict(bridge=.193, bed_0=.193, bed_1=.191, bed_2=.189)


def _walls():
    # Thin backing sheets extend to the usable width, with the rear sheet
    # directly ahead of the kicker. Keep the feed slot open to z=.335.
    v = "/CADMechanisms/VerticalExtension/Colliders/"
    h = "/CADMechanisms/HorizontalExtension/Colliders/"
    b = "/chassis/CADMechanisms/HopperBase/Colliders/"
    yield b+"Wall_1", (.004, .356, .087), (-.178, 0., .422)
    yield v+"UpperRearSheet", (.004, .356, .102), (-.178, 0., .633)
    yield v+"UpperBoard", (.1846, .359, .004), (.0046, 0., .735)
    yield h+"FrontBoard", (.005, .36, .117), (.514, 0., .416)
    for i, sign in enumerate((-1., 1.)):
        yield b+f"Wall_{3-i}", (.051, .004, .1775), (-.129, sign*.359, .3225)
        yield v+f"UpperSideBoard_{i:02}", (.185, .004, .211), (.004, sign*.359, .527)
        yield h+f"FrontSidePost_{i:02}", (.010, .006, .153), (.502, sign*.356, .381)
        yield h+f"FrontSidePost_{i+2:02}", (.297, .004, .194), (.218, sign*.359, .339)


def author_hopper(stage, root):
    """Edit one USD reference before simulation, teammate copying and cloning."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    robot = root + "/Robot/CompetitionRobot"
    vertical = "/CADMechanisms/VerticalExtension/NetColliders"

    def replace(path, triangles):
        prim = stage.GetPrimAtPath(robot+path)
        if not prim or not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Missing hopper collider " + path)
        pts = np.ascontiguousarray(triangles.reshape(-1, 3), np.float32)
        if len(pts) != len(prim.GetAttribute("faceVertexIndices").Get()):
            raise ValueError("Unexpected hopper topology " + path)
        prim.GetAttribute("points").Set(Vt.Vec3fArray.FromNumpy(pts))
        prim.GetAttribute("extent").Set(Vt.Vec3fArray.FromNumpy(
            np.array([pts.min(0), pts.max(0)], np.float32)))

    for path, half, center in _walls():
        replace(path, _box_triangles(half, center))

    tiles = panels()
    for tile, triangles in enumerate(tiles[:-1]):
        panel = net_suspension.panel_for_tile(tile)
        parent = f"/NetSupports/{panel.name}" if panel else vertical
        replace(f"{parent}/C{tile:02}", triangles)

    # The new front section shares the roof's material and collision switch.
    # The lower intake board stays on its original horizontal slide.
    template = stage.GetPrimAtPath(robot + vertical + "/C00")
    path = vertical + "/FrontCurtain"
    mesh = UsdGeom.Mesh.Define(stage, robot + path)
    mesh.CreateFaceVertexCountsAttr([3]*12)
    mesh.CreateFaceVertexIndicesAttr(list(range(36)))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.024, .029, .032)])
    mesh.CreateDisplayOpacityAttr([.28])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("PhysxCollisionAPI")
    for field in ("physxCollision:contactOffset", "physxCollision:restOffset"):
        prim.CreateAttribute(field, Sdf.ValueTypeNames.Float, custom=False).Set(
            template.GetAttribute(field).Get())
    material, = template.GetRelationship("material:binding:physics").GetTargets()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        UsdShade.Material.Get(stage, material), materialPurpose="physics")
    replace(path, tiles[-1])

    # Move both the unloaded rigid body and the hinge on the pitching carrier.
    # Retain axle widths, radii, masses, velocity drives and torque limits.
    heights = deck()
    for roller in ROLLERS:
        if roller.name not in heights and roller.name != "transfer":
            continue
        body = stage.GetPrimAtPath(robot + "/" + roller.joint + "_body")
        joint = stage.GetPrimAtPath(robot + "/joints/" + roller.joint)
        if roller.name == "transfer":
            # The smaller top roller shortens the vertical lift while keeping
            # the pinch with the crest. Its carrier still folds as one unit.
            center = np.array([.472, roller.y, .322])
            pivot = CAD_INTAKE_PIVOT
            stage.GetPrimAtPath(str(body.GetPath())+"/rubber").GetAttribute(
                "radius").Set(UPPER_RADIUS_M)
        else:
            center = np.array([roller.x, roller.y, heights[roller.name]])
            pivot = BED_PIVOT
        if not np.allclose(body.GetAttribute("xformOp:translate").Get(),
                           [roller.x, roller.y, roller.z]):
            raise ValueError("Unexpected roller geometry " + roller.name)
        body.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*center.tolist()))
        joint.GetAttribute("physics:localPos0").Set(Gf.Vec3f(*(center - pivot).tolist()))
