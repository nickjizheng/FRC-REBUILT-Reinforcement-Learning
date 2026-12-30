"""Offline cache of FIRST's official FE-2026 welded field. See docs/FIELD.md."""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from frc_rebuilt.rules import TRENCH_CLEAR_HEIGHT_M

STEP_URL = (
    "https://firstfrc.blob.core.windows.net/frc2026/FieldAssets/"
    "FE-2026-rev-rebuilt-playing-field.step"
)
STEP_SHA256 = "2ad90e42f2c2db0fab5b22bb65aa0851089e414d568d4ebd127624fa230c7671"
CACHE = Path(__file__).resolve().parents[2] / "assets/rl/first_2026_welded.npz"
CACHE_VERSION = 2
# FE-2026 rev B sheets 3–4. The CAD origin is the carpet center.
HUB_CENTER_Y_M = 143.50 * 0.0254
HUB_RIM_Z_M = 72.0 * 0.0254


def active_cache() -> Path | None:
    """Select one source for rendering, collisions, staging and the planner."""
    mode = os.environ.get("FRC_FIELD", "auto").strip().lower()
    if mode not in {"auto", "official", "legacy"}:
        raise ValueError("FRC_FIELD must be auto, official or legacy")
    if mode == "legacy":
        return None
    if CACHE.is_file():
        return CACHE
    msg = f"Missing FIRST field cache {CACHE}. Run python tools/import_first_field.py --download."
    if mode == "official":
        raise FileNotFoundError(msg)
    warnings.warn(msg + " Using the legacy field.", RuntimeWarning, stacklevel=2)
    return None


def _verify(data) -> None:
    if str(data["step_sha256"]) != STEP_SHA256 or int(data["version"]) != CACHE_VERSION:
        raise ValueError("Unexpected FIRST field cache. Rebuild with tools/import_first_field.py.")


def obstacle_rects(path: Path) -> list[tuple[float, float, float, float]]:
    with np.load(path, allow_pickle=False) as data:
        _verify(data)
        return [tuple(row) for row in data["obstacles"].tolist()]


@dataclass(frozen=True)
class OfficialField:
    points: np.ndarray
    faces: np.ndarray
    # Each row spans a contiguous material batch. Points and faces are globally indexed.
    groups: np.ndarray
    colors: np.ndarray
    names: np.ndarray
    collision_mask: np.ndarray
    fuel: np.ndarray
    tag_poses: np.ndarray

    @classmethod
    def load(cls, path: Path) -> OfficialField:
        with np.load(path, allow_pickle=False) as data:
            _verify(data)
            field = cls(
                data["points"], data["faces"], data["groups"], data["colors"],
                data["names"], data["collision_mask"], data["fuel"], data["tag_poses"],
            )
        if (field.tag_poses.shape != (32, 6) or not np.isfinite(field.tag_poses).all()
                or field.fuel.shape != (504, 3) or not np.isfinite(field.fuel).all()
                or field.faces.ndim != 2 or field.faces.shape[1] != 3
                or field.collision_mask.shape != (len(field.faces),)
                or field.collision_mask.dtype != np.bool_
                or not 0 < field.collision_faces <= len(field.faces)
                or field.faces.min() < 0 or field.faces.max() >= len(field.points)
                or not np.isfinite(field.points).all()):
            raise ValueError("Invalid FIRST field geometry or FUEL staging")
        return field

    def meshes(self):
        for name, color, (p0, p1, f0, f1) in zip(self.names, self.colors, self.groups, strict=True):
            yield str(name), tuple(map(float, color)), self.points[p0:p1], self.faces[f0:f1] - p0


    @property
    def collision_faces(self) -> int:
        return int(self.collision_mask.sum())

    def contact_mesh(self) -> np.ndarray:
        return self.faces[self.collision_mask]

    def split_trench_arms(self) -> tuple[np.ndarray, np.ndarray]:
        """Partition CAD contact faces for separate overhead contact margins.

        The four assemblies span the outer lanes at the HUB centerline.
        Select entire triangles in the 14 in deep overhead assembly, including
        the end fittings, without cutting triangles or moving their vertices.
        """
        faces = self.contact_mesh()
        x, y, z = self.points.T
        overhead = (
            (np.abs(np.abs(y) - HUB_CENTER_Y_M) <= .18)
            & (z >= TRENCH_CLEAR_HEIGHT_M - .0001)
            & (z <= .70)
        )
        arms = overhead[faces].all(axis=1) & (np.abs(x) >= 2.7189)[faces].any(axis=1)
        return faces[~arms], faces[arms]
