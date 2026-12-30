"""Build a local Isaac mesh cache directly from FIRST's official welded STEP.

Install cadquery-ocp-novtk==7.9.3.1.1 and opencv-python-headless==4.11.0.86
in a separate Python 3.11 environment. No CAD library is needed in Isaac.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import cv2
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.Quantity import Quantity_ColorRGBA
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen, XCAFDoc_ColorSurf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frc_rebuilt.official_field import CACHE, CACHE_VERSION, OfficialField, STEP_SHA256, STEP_URL


def transform(location):
    t = location.Transformation()
    return np.array([[t.Value(i, j) for j in range(1, 5)] for i in range(1, 4)])


def tessellate(shape):
    mesh = BRepMesh_IncrementalMesh(shape, 0.7, False, 0.65, False)
    if not mesh.IsDone():
        raise ValueError("Failed to tessellate CAD part")
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    blocks = []
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri and tri.NbTriangles():
            points = np.array([tri.Node(i).Coord() for i in range(1, tri.NbNodes() + 1)])
            mat = transform(loc)
            points = points @ mat[:, :3].T + mat[:, 3]
            faces = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
            if face.Orientation() == TopAbs_REVERSED:
                faces = faces[:, ::-1]
            blocks.append(points[faces])
        exp.Next()
    return np.concatenate(blocks)


def instances(path):
    doc = TDocStd_Document(TCollection_ExtendedString("field"))
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f"Cannot read STEP {path}")
    shapes = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    colors = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    roots = TDF_LabelSequence()
    shapes.GetFreeShapes(roots)
    cache = {}

    def color(label):
        rgba = Quantity_ColorRGBA()
        for mode in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
            if colors.GetColor_s(label, mode, rgba):
                rgb = rgba.GetRGB()
                return rgb.Red(), rgb.Green(), rgb.Blue(), rgba.Alpha()
        return None

    def walk(ref, parent_loc, parents):
        base = TDF_Label()
        loc = parent_loc.Multiplied(shapes.GetLocation_s(ref))
        if not shapes.GetReferredShape_s(ref, base):
            base = ref
        label = TDataStd_Name()
        name = label.Get().ToExtString() if base.FindAttribute(label.GetID_s(), label) else ""
        children = TDF_LabelSequence()
        if shapes.GetComponents_s(base, children):
            for child in children:
                yield from walk(child, loc, parents + [name])
        else:
            if base.Tag() not in cache:
                cache[base.Tag()] = tessellate(shapes.GetShape_s(base))
            yield parents[1:] + [name], transform(loc), color(ref) or color(base), cache[base.Tag()]

    for root in roots:
        yield from walk(root, TopLoc_Location(), [])


def staging(centers):
    # STEP has 360 neutral + 48 depot + 48 outpost. The remaining 48 are
    # robot preloads. Stage unused ones at the ends of the 6-inch neutral grid.
    centers = np.array(centers)
    neutral = centers[np.abs(centers[:, 1]) < 1]
    depots = centers[(np.abs(centers[:, 1]) > 7) & (centers[:, 2] < 0.1)]
    outposts = centers[centers[:, 2] > 0.7]
    if (len(neutral), len(depots), len(outposts)) != (360, 48, 48):
        raise ValueError("Unexpected FUEL distribution in STEP")
    ends = neutral[np.abs(neutral[:, 0]) > 87 * 0.0254]
    extra = []
    for offset in (6, 12):
        row = ends.copy()
        row[:, 0] += np.sign(row[:, 0]) * offset * 0.0254
        extra.append(row)
    balls = np.vstack([neutral, depots, *extra, outposts])
    d = np.linalg.norm(balls[:, None] - balls[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    if len(balls) != 504 or d.min() < 0.14999:
        raise ValueError("Missing or overlapping FUEL")
    return balls.astype(np.float32)


def tag_mesh(tag, bounds):
    # Sheet 11, front normals in simulator coordinates. The STEP has plain
    # vinyl on both faces, so choose the one pointing in the documented direction.
    if tag in (5, 8, 18, 27):
        normal = np.array([1, 0, 0])
    elif tag in (2, 11, 21, 24):
        normal = np.array([-1, 0, 0])
    elif tag in (7, 9, 10, 12, 17, 19, 20, 22, 29, 30, 31, 32):
        normal = np.array([0, 1, 0])
    else:
        normal = np.array([0, -1, 0])
    up = np.array([0, 0, 1])
    right = np.cross(up, normal)
    center = (bounds.min(0) + bounds.max(0)) * 0.5
    center += normal * ((bounds - center) @ normal).max()
    # Match upright printed tags in FIRST's 2026 AprilTag Images and User Guide.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, tag, 8)[::-1, ::-1]
    pitch = 6.5 * 0.0254 / 8
    # Offset ink by 0.15 mm from the white sheet to avoid z fighting.
    origin = center + normal * 0.00015
    cells = []
    for row, col in np.argwhere(marker == 0):
        a = origin + pitch * ((col - 4) * right + (3 - row) * up)
        b, c = a + pitch * right, a + pitch * up
        cells.extend([[a, b, c], [b, b + pitch * up, c]])
    return np.array(cells), np.r_[center, normal]


def build(parts, full_hardware):
    batches = defaultdict(list)
    obstacles, fuel, tags = [], [], defaultdict(list)
    for path, mat, color, local in parts:
        # STEP +X points to blue, +Y toward the scoring table, Z up.
        # Isaac uses +Y toward red and +X toward the scoring table.
        rot = mat[[1, 0, 2]] * np.array([[1], [-1], [1]]) * 0.001
        part = path[-1]
        if part.startswith("GE-26900:"):
            fuel.append(rot[:, 3])
            continue
        if not full_hardware:
            # Skip small fittings, buried BUMP ribs and large internal motors.
            if np.ptp(local.reshape(-1, 3), axis=0).max() < 75:
                continue
            if path[0].startswith("GE-26100") and not part.startswith("GE-26101"):
                continue
            if part.startswith(("REV-21-2246", "80t Aluminum Spur Gear")):
                continue
        triangles = local @ rot[:, :3].T + rot[:, 3]
        points = triangles.reshape(-1, 3)
        lo, hi = points.min(0), points.max(0)
        if "AprilTag Vinyl" in part:
            tag = int(re.search(r"ID(\d+)", part).group(1))
            tags[tag].extend((lo, hi))
            color = (0.98, 0.98, 0.98, 1.0)
        if part.startswith("GE-26318:"):
            color = (0.01, 0.01, 0.01, 0.32)  # STEP represents the net as solid fabric.
        label = ""
        if "Hub " in part and "Diffuser" in part:
            side = "red" if lo[1] > 0 else "blue"
            label = f"{side}_{sum(key[1].startswith(side) for key in batches)}"
        # Paint, tape and vinyl are visual layers. Include the actual panel underneath.
        solid = not any(token in part.lower() for token in ("tape", "vinyl"))
        visual_group = (not solid, label, color)
        # GE-26101 is the complete exposed ramp on each half of a BUMP.
        # Keep the ribs, rivets, bolts and supports in the rendering. Cooking
        # the overlapping internal faces as wheel contacts stalled PhysX
        # near the crest, even with swept CCD disabled.
        if path[0].startswith("GE-26100") and not part.startswith("GE-26101"):
            solid = False
        # Preserve the original CAD material batches independently of the
        # contact mask. Repacking them changed tag visibility in RTX.
        batches[visual_group].append((triangles, solid))
        if solid and hi[2] >= 0.12 and lo[2] < 0.55 and not path[0].startswith("GE-26100"):
            obstacles.append([lo[0], hi[0], lo[1], hi[1]])

    if set(tags) != set(range(1, 33)):
        raise ValueError("Missing AprilTags")
    poses = []
    for tag in sorted(tags):
        ink, pose = tag_mesh(tag, np.array(tags[tag]))
        batches[True, "ink", (0.005, 0.005, 0.005, 1.0)].append((ink, False))
        poses.append(pose)

    vertices, faces, groups, colors, names = [], [], [], [], []
    p0 = f0 = 0
    collision_masks = []
    for (_, label, color), blocks in sorted(batches.items()):
        triangles = np.concatenate([block for block, _ in blocks]).astype(np.float32)
        contact = np.concatenate([np.full(len(block), solid, dtype=bool) for block, solid in blocks])
        a, b, c = triangles.transpose(1, 0, 2)
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-11
        pts, idx = np.unique(triangles[valid].reshape(-1, 3), axis=0, return_inverse=True)
        idx = idx.reshape(-1, 3).astype(np.int32)
        vertices.append(pts)
        faces.append(idx + p0)
        groups.append((p0, p0 + len(pts), f0, f0 + len(idx)))
        colors.append(color)
        names.append(label or f"material_{len(names)}")
        p0, f0 = p0 + len(pts), f0 + len(idx)
        collision_masks.append(contact[valid])
    collision_mask = np.concatenate(collision_masks)
    if len([name for name in names if name.startswith(("red_", "blue_"))]) != 8:
        raise ValueError("Missing HUB light diffusers")
    return dict(
        step_sha256=STEP_SHA256, version=CACHE_VERSION, full_hardware=full_hardware,
        points=np.concatenate(vertices), faces=np.concatenate(faces), groups=np.array(groups),
        colors=np.array(colors), names=np.array(names), collision_mask=collision_mask,
        obstacles=np.array(obstacles), fuel=staging(fuel), tag_poses=np.array(poses),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--step", type=Path)
    source.add_argument("--download", action="store_true", help="Download from FIRST")
    parser.add_argument(
        "--full-hardware", action=argparse.BooleanOptionalAction, default=True,
        help="Keep internal parts and fasteners (default). Disable for a smaller mesh.",
    )
    args = parser.parse_args()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE.parent) as tmp:
        step = args.step
        if args.download:
            step = Path(tmp) / "field.step"
            urlretrieve(STEP_URL, step)
        if hashlib.sha256(step.read_bytes()).hexdigest() != STEP_SHA256:
            raise ValueError("Unrecognized STEP revision. Verify the source and dimensions before importing.")
        data = build(instances(step), args.full_hardware)
        out = Path(tmp) / "field.npz"
        np.savez_compressed(out, **data)
        field = OfficialField.load(out)
        out.replace(CACHE)
        print(f"{CACHE}  {len(field.faces):,} visual and {field.collision_faces:,} collision triangles")


if __name__ == "__main__":
    main()
