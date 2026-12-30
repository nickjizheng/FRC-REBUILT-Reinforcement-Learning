"""Visual finishes for the split competition robot CAD, in robot-frame metres.

The STL export carries geometry but no material IDs. Identify connected parts
from their dimensions and use the measured sheet planes where the export
welded a panel to its frame. No collision shapes or physical materials here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from frc_rebuilt.rollers import ROLLERS, TILT_SHAFTS


@dataclass(frozen=True)
class Finish:
    name: str
    rgb: tuple[float, float, float]
    roughness: float
    metallic: float
    opacity: float = 1.0


# Linear RGB. Each thin plastic sheet has both an entry and an exit surface.
# A low per-face opacity keeps the bottom row visible through both faces.
BLACK, SILVER, RUBBER, SMOKE = range(4)
FINISHES = (
    Finish("AnodizedBlack", (0.032, 0.039, 0.048), 0.34, 0.62),
    Finish("SatinAluminum", (0.77, 0.81, 0.86), 0.27, 0.84),
    Finish("RollerRubber", (0.014, 0.016, 0.019), 0.72, 0.0),
    Finish("SmokedPolycarbonate", (0.035, 0.040, 0.046), 0.18, 0.0, 0.12),
)


def _parts(vertices: np.ndarray, faces: np.ndarray):
    """Component bounds and face membership, independent of CAD index order."""
    roots = np.arange(len(vertices), dtype=np.int32)
    pending = faces
    while len(pending):
        a, b, c = roots[pending].T
        pending = pending[(a != b) | (b != c)]
        if not len(pending):
            break
        labels = roots[pending]
        smallest = labels.min(axis=1)
        for column in labels.T:
            np.minimum.at(roots, column, smallest)
        # Each root only moves towards a lower index. Compress chains before
        # looking for the next links between distinct components.
        while True:
            shorter = roots[roots]
            if np.array_equal(roots, shorter):
                break
            roots = shorter
    ids, part = np.unique(roots, return_inverse=True)
    lo = np.full((len(ids), 3), np.inf, dtype=np.float32)
    hi = -lo
    np.minimum.at(lo, part, vertices)
    np.maximum.at(hi, part, vertices)
    return lo, hi, part[faces[:, 0]]


def face_finishes(group: str, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Assign one finish per triangle before any joint or pivot transforms."""
    lo, hi, part = _parts(vertices, faces)
    x, y, z = (hi - lo).T
    longest = np.maximum(np.maximum(x, y), z)
    kind = np.full(len(lo), BLACK, dtype=np.uint8)
    # Dark structural plates contrast with machined fittings, thin silver
    # spars, and full-width shafts. Keep screw heads and spacers bright.
    slender = (x + y + z - longest) < 0.085
    kind[(longest < 0.075) | slender] = SILVER
    if group == "hopper_horizontal":
        # The folded U-shaped sheet is one component. The two square front
        # posts, their corner hardware and the intake guides remain opaque.
        kind[(x > 0.55) & (y > 0.65) & (z > 0.32)] = SMOKE
    elif group == "hopper_vertical":
        # Perforated 3 mm rear screen between the two upper frame rails.
        kind[(x < 0.004) & (y > 0.60) & (z > 0.14)] = SMOKE
    elif group in ("intake", "shooter_retract", "static"):
        # Roller sleeves and flywheel, excluding the narrower aluminum shafts.
        kind[(y > 0.54) & (x > 0.036) & (x < 0.11) & (abs(x - z) < 0.002)] = RUBBER
        if group == "static":
            # Wheel tread reaches the floor. The surrounding chassis remains black.
            kind[(lo[:, 2] < 0.002) & (z > 0.08)] = RUBBER
    elif group == "hopper_base":
        # 2-inch compliant wheels fitted across the bed.
        kind[(abs(x - 0.0508) < 0.002) & (abs(z - 0.0508) < 0.002) & (y < 0.030)] = RUBBER

    result = kind[part]
    if group == "hopper_vertical":
        # The +Y panel shares vertices with the metal frame. Test all three
        # vertices against each sheet's slab to preserve the cutouts and rails.
        vx, vy, vz = vertices.T
        side = np.abs(vy - 0.0027344)
        on_sheet = (
            (side >= 0.33330)
            & (side <= 0.33665)
            & (vx >= -0.1094)
            & (vx <= 0.183)
            & (vz >= 0.3930)
            & (vz <= 0.7298)
        )
        result[on_sheet[faces].all(axis=1)] = SMOKE
    return result


def _material(sb, finish: Finish):
    """Stage-local UsdPreviewSurface, shared across all mechanism links."""
    path = f"/World/Looks/Robot/{finish.name}"
    material = sb.UsdShade.Material.Get(sb.stage, path)
    if material:
        return material
    material = sb.UsdShade.Material.Define(sb.stage, path)
    shader = sb.UsdShade.Shader.Define(sb.stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = sb.Sdf.ValueTypeNames
    shader.CreateInput("diffuseColor", types.Color3f).Set(sb.Gf.Vec3f(*finish.rgb))
    shader.CreateInput("roughness", types.Float).Set(finish.roughness)
    shader.CreateInput("metallic", types.Float).Set(finish.metallic)
    shader.CreateInput("opacity", types.Float).Set(finish.opacity)
    if finish.opacity < 1.0:
        shader.CreateInput("ior", types.Float).Set(1.58)
        shader.CreateInput("opacityThreshold", types.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def build_cad_visual(sb, path, group, vertices, faces, *, pivot=None):
    """Build indexed render meshes under the existing CAD link transform."""
    assignments = face_finishes(group, vertices, faces)
    local = vertices if pivot is None else vertices - pivot
    sb.UsdGeom.Xform.Define(sb.stage, path)
    for index, finish in enumerate(FINISHES):
        subset = faces[assignments == index]
        if not len(subset):
            continue
        # Separate meshes let RTX treat the smoke sheet alone as translucent.
        # Compact indexing preserves the STL's sharp corners and hole edges.
        ids, indices = np.unique(subset.reshape(-1), return_inverse=True)
        prim = sb._mesh(
            f"{path}/{finish.name}",
            local[ids],
            (*finish.rgb, finish.opacity),
            faces=indices.reshape(-1, 3),
        )
        sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(sb, finish))


def build_hopper_visual(sb, path, vertices, faces, moving_path, pivot):
    """Carry complete forward roller assemblies and their belts on the tilting link."""
    lo, hi, part = _parts(vertices, faces)
    centers = (lo[:, (0, 2)] + hi[:, (0, 2)]) / 2
    # The bridge is drawn by its roller body. These three tubes and their
    # fittings are present in the measured CAD, in order towards the hinge.
    tubes = [r for r in ROLLERS if r.name in TILT_SHAFTS and r.name != "bridge"]
    moving = np.zeros(len(lo), dtype=bool)
    neighbor = np.asarray(pivot)[[0, 2]]
    for tube in reversed(tubes):
        axis = np.array([tube.x, tube.z])
        moving |= np.linalg.norm(centers - axis, axis=1) < tube.radius
        # Each 9 mm drive belt spans two axles, including the last belt
        # around the hinge. Leave the long rear frame plates in place.
        between = np.linalg.norm(centers - (axis + neighbor) / 2, axis=1) < .002
        moving |= between & (np.abs(hi[:, 1] - lo[:, 1] - .009) < .0001)
        neighbor = axis
    mask = moving[part]
    build_cad_visual(sb, path, "hopper_base", vertices, faces[~mask])
    build_cad_visual(sb, moving_path, "hopper_base", vertices, faces[mask], pivot=pivot)


LENS = Finish("LensGlass", (0.005, 0.062, 0.083), 0.085, 0.12)
COATING = Finish("LensCoating", (0.035, 0.33, 0.60), 0.12, 0.22)


def _loft(rear, front):
    """Cap and stitch two counterclockwise convex sections."""
    n = len(rear)
    i = np.arange(n)
    j = (i + 1) % n
    k = i[1:-1]
    faces = np.concatenate(
        (
            np.stack((i, j, j + n), axis=1),
            np.stack((i, j + n, i + n), axis=1),
            np.stack((0 * k, k + 1, k), axis=1),
            np.stack((0 * k + n, k + n, k + n + 1), axis=1),
        )
    )
    return np.vstack((rear, front))[faces]


def camera_visual_parts(spec):
    """Yield (part, finish, triangles) in the unmodified camera parent frame.

    Work in millimetres, with local X facing out from the mount. The housing
    stays square to the bracket. The barrel follows the actual optical ray.
    """
    center = np.asarray(spec["housing_center"])
    origin = (np.asarray(spec["position"]) - center) * 1000.0
    outward = origin / np.linalg.norm(origin)
    vertical = np.array([0.0, 0.0, 1.0])
    basis = np.stack((outward, np.cross(vertical, outward), vertical))
    eye = basis @ origin
    axis = basis @ np.asarray(spec["direction"])
    axis /= np.linalg.norm(axis)
    right = np.cross(vertical, axis)
    right /= np.linalg.norm(right)
    up = np.cross(axis, right)
    black, silver, rubber, _ = FINISHES
    groups = {}

    def add(name, finish, triangles):
        groups.setdefault((name, finish), []).append(triangles)

    def panel(depth, w, h, chamfer=0.0, y=0.0, z=0.0):
        plane = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
        if chamfer:
            corners = np.repeat(plane, 2, axis=0)
            plane = corners - np.sign(corners) * np.tile(
                [[0, chamfer], [chamfer, 0], [chamfer, 0], [0, chamfer]], (2, 1)
            )
        return np.column_stack((np.full(len(plane), depth), plane + (y, z)))

    def circle(c, radius, a=right, b=up, count=40):
        t = np.arange(count)[:, None] * (2 * np.pi / count)
        return c + radius * (np.cos(t) * a + np.sin(t) * b)

    intake = outward[0] > 0.9
    rear = -2.67 if intake else -40.0  # front polycarbonate / side guard
    body = 1.0 if intake else -8.0
    add("Mount", black, _loft(panel(rear, 33, 24, 3), panel(rear + 3, 33, 24, 3)))
    if intake:
        add("Gasket", rubber, _loft(panel(0.33, 28, 19, 3), panel(body, 28, 19, 3)))
    else:
        for y in (-22.0, 22.0):
            # Twin triangular webs under the camera and a machined rail.
            add("Mount", black, _loft(panel(rear + 3, 2, 17, y=y), panel(body, 2, 5, y=y, z=-10)))
            add(
                "Rails",
                silver,
                _loft(panel(rear + 3, 4, 2, y=y, z=-19), panel(body, 4, 2, y=y, z=-19)),
            )
    if outward[0] < -0.9:
        # The inclined shooter plate ends 14.5 mm short of the lower
        # corner of the housing. Only this bracket crosses that gap.
        foot = panel(-40.0, 3.0, 2.0, y=19.4, z=-23.0)
        foot[:, 0] = -54.51 - 1.1732 * (foot[:, 2] + 25.0)
        add("ShooterFoot", black, _loft(foot, panel(-37.0, 3.0, 2.0, y=19.4, z=-23.0)))

    # Chamfered shell, a narrow machined seam and a rubber-sealed front.
    add("Shell", black, _loft(panel(body, 30, 22, 4), panel(12.0, 30, 22, 4)))
    add("Trim", silver, _loft(panel(12.0, 30, 22, 4), panel(13.0, 30, 22, 4)))
    add("Shell", black, _loft(panel(13.0, 30, 22, 4), panel(15.0, 28, 20, 3)))
    for y in (-23.0, 23.0):
        for z in (-15.0, 15.0):

            def screw(depth, radius, count, y=y, z=z):
                return circle((depth, y, z), radius, (0.0, 1.0, 0.0), vertical, count)

            add("Bolts", silver, _loft(screw(15.0, 2.4, 16), screw(16.0, 2.0, 16)))
            add("Sockets", rubber, _loft(screw(16.0, 1.0, 6), screw(16.1, 1.0, 6)))

    # Project the back of the angled lens socket onto the flat faceplate.
    shoulder = circle(eye - 23.0 * axis, 12.5)
    base = shoulder.copy()
    base[:, 0] = 15.0
    base[:, 2] *= 0.82  # sit entirely on the faceplate even with the intake tilt
    add("Socket", black, _loft(base, shoulder))
    for name, finish, start, end, radius in (
        ("Barrel", rubber, 23.0, 19.5, 12.5),
        ("FocusRing", silver, 19.5, 18.0, 12.8),
        ("Bezel", black, 18.0, 15.0, 11.6),
        ("Glass", LENS, 15.0, 14.6, 9.1),
    ):
        add(
            name,
            finish,
            _loft(circle(eye - start * axis, radius), circle(eye - end * axis, radius)),
        )
    glint = eye - 14.6 * axis - 4.4 * right + 4.2 * up
    add("Reflection", COATING, _loft(circle(glint, 1.65), circle(glint + 0.1 * axis, 1.65)))
    for (name, finish), pieces in groups.items():
        triangles = center + np.concatenate(pieces) @ basis * 0.001
        yield name, finish, triangles.astype(np.float32)


def build_camera_visual(sb, mount_path, spec):
    """Batch camera trim by material beneath the existing moving sensor mount."""
    path = f"{mount_path}/Enclosure"
    sb.UsdGeom.Xform.Define(sb.stage, path)
    batches = {}
    for _, finish, triangles in camera_visual_parts(spec):
        batches.setdefault(finish, []).append(triangles)
    for finish, pieces in batches.items():
        prim = sb._mesh(
            f"{path}/{finish.name}", np.concatenate(pieces), (*finish.rgb, finish.opacity)
        )
        sb.UsdGeom.Mesh(prim).CreateSubdivisionSchemeAttr("none")
        sb.UsdShade.MaterialBindingAPI.Apply(prim).Bind(_material(sb, finish))
