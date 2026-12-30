"""Optional chassis-relative RGB-D observations, independent of the RGB policy.

Unproject synchronized views with the camera-to-chassis transform at exposure.
Concatenate their XYZ and RGB arrays in matching order and call `birdseye`.
Only visible surfaces are represented. Unobserved cells may be occluded or out
of view. This module needs no robot world pose, object labels or scene access.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

MIN_DEPTH_M = 0.04
MAX_DEPTH_M = 12.0


def _positive_integer(n: int) -> bool:
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0


def unproject_rgbd(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    hfov_deg: float,
    chassis_from_camera: np.ndarray,
    *,
    stride: int = 1,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Return chassis XYZ in metres (float32) and corresponding RGB (uint8).

    Isaac's distance_to_image_plane is axial depth. Pixel centres on a
    rectilinear image with square pixels define rays along USD camera -Z,
    with +Y up. Pass a rigid 4x4 column-vector transform with translation in
    the last column. Transpose a USD Gf.Matrix4d before passing it here.
    Striding retains the original pixel locations and camera intrinsics.
    """
    image = np.asarray(rgb)
    depth = np.asarray(depth_m)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2 or not depth.size or depth.dtype.kind not in "fiu":
        raise ValueError("depth_m must be a numeric HxW or HxWx1 array")
    height, width = depth.shape
    if (
        image.ndim != 3
        or image.shape[:2] != depth.shape
        or image.shape[2] not in (3, 4)
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected registered uint8 RGB or RGBA with the same size as depth")
    if not _positive_integer(stride):
        raise ValueError("stride must be a positive integer")
    if not 0 < hfov_deg < 180:
        raise ValueError("hfov_deg must be between 0 and 180")
    if not (0 <= min_depth_m < max_depth_m and math.isfinite(max_depth_m)):
        raise ValueError("Expected finite depth bounds with 0 <= min < max")
    transform = np.asarray(chassis_from_camera, dtype=np.float32)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("chassis_from_camera must be a finite 4x4 matrix")
    rotation = transform[:3, :3]
    if (
        not np.allclose(transform[3], (0, 0, 0, 1), atol=1e-6)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or np.linalg.det(rotation) <= 0
    ):
        raise ValueError("Expected a rigid camera transform with translation in the last column")

    sampled = depth[::stride, ::stride]
    valid = (
        np.isfinite(sampled) & (sampled > 0) & (sampled >= min_depth_m) & (sampled <= max_depth_m)
    )
    v, u = np.nonzero(valid)
    d = sampled[v, u].astype(np.float32, copy=False)
    focal_px = width / (2 * math.tan(math.radians(hfov_deg) / 2))
    points = np.empty((len(d), 3), dtype=np.float32)
    points[:, 0] = (u * stride + 0.5 - width / 2) * d / focal_px
    points[:, 1] = (height / 2 - v * stride - 0.5) * d / focal_px
    points[:, 2] = -d
    xyz = points @ rotation.T
    xyz += transform[:3, 3]
    return xyz, image[v * stride, u * stride, :3]


@dataclass(frozen=True)
class BirdsEye:
    """Visible top surface per cell. A zero height is valid when observed."""

    rgb: np.ndarray
    height_m: np.ndarray
    observed: np.ndarray
    cell_m: float

    def features(self) -> np.ndarray:
        """Pack contiguous float32 (5,H,W) as RGB in [0,1], height in m, mask."""
        result = np.empty((5, *self.height_m.shape), dtype=np.float32)
        np.divide(self.rgb.transpose(2, 0, 1), np.float32(255), out=result[:3])
        result[3] = self.height_m
        result[4] = self.observed
        return result


def birdseye(
    xyz_m: np.ndarray,
    rgb: np.ndarray,
    *,
    size: int = 160,
    cell_m: float = 0.05,
) -> BirdsEye:
    """Rasterize a square centred on the robot, with +X up and +Y left.

    Both axes cover [-size*cell_m/2, size*cell_m/2). The highest observed
    point supplies both colour and height. Equal heights favour the nearest
    point to the chassis, then the first input sample. No holes are filled.
    """
    points = np.asarray(xyz_m, dtype=np.float32)
    colors = np.asarray(rgb)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected Nx3 chassis points")
    if colors.shape != points.shape or colors.dtype != np.uint8:
        raise ValueError("Expected one uint8 RGB triplet per point")
    if not _positive_integer(size) or not (math.isfinite(cell_m) and cell_m > 0):
        raise ValueError("size must be a positive integer and cell_m must be finite and positive")

    half = size * cell_m / 2
    x, y, z = points.T
    valid = np.isfinite(z) & (x >= -half) & (x < half) & (y >= -half) & (y < half)
    index = np.flatnonzero(valid)
    # Floor before flipping the axes. Clip only to absorb boundary roundoff.
    ij = np.floor(points[index, :2] / cell_m + size / 2).astype(np.intp)
    row, col = (size - 1 - np.clip(ij, 0, size - 1)).T
    cell = row * size + col
    height = np.full(size * size, -np.inf, dtype=np.float32)
    np.maximum.at(height, cell, z[index])
    top = z[index] == height[cell]
    cell, index = cell[top], index[top]
    # Resolve ties on flat surfaces without sorting the full camera cloud.
    distance_sq = x[index] ** 2 + y[index] ** 2
    nearest = np.full_like(height, np.inf)
    np.minimum.at(nearest, cell, distance_sq)
    keep = distance_sq == nearest[cell]
    cells, first = np.unique(cell[keep], return_index=True)
    image = np.zeros((size * size, 3), dtype=np.uint8)
    image[cells] = colors[index[keep][first]]
    observed = np.isfinite(height)
    height[~observed] = 0
    return BirdsEye(
        image.reshape(size, size, 3),
        height.reshape(size, size),
        observed.reshape(size, size),
        cell_m,
    )


def from_camera(name, slides):
    """Camera intrinsics and actual slide encoders only. Chassis frame in m."""
    from frc_rebuilt.competition_robot import CAMERA_RIG, camera_orientation_wxyz
    from frc_rebuilt.robot_model import quat_wxyz_to_matrix

    spec = CAMERA_RIG[name]
    mat = np.eye(4)
    mat[:3, :3] = quat_wxyz_to_matrix(np.asarray(camera_orientation_wxyz(spec["direction"])))
    mat[:3, 3] = spec["position"]
    if name == "intake":
        mat[0, 3] += slides["horizontal_retract"]
    if name == "shooter":
        mat[2, 3] += slides["shooter_lower"]
    return mat


def reconstruct(images, depths, slides, stride, *, require_depth_for_slot=None, sky_key=None):
    """Fuse a matched set of four views, in CAMERA_SURROUND_NAMES order."""
    from frc_rebuilt.competition_robot import CAMERA_RIG, CAMERA_SURROUND_NAMES

    if len(images) != len(depths) or len(images) != len(CAMERA_SURROUND_NAMES):
        raise ValueError("Expected four synchronized RGB-D pairs")
    points, colors, sources = [], [], []
    for i, name in enumerate(CAMERA_SURROUND_NAMES):
        xyz, rgb = unproject_rgbd(
            images[i],
            depths[i],
            CAMERA_RIG[name]["hfov_deg"],
            from_camera(name, slides),
            stride=stride,
        )
        # Reuse the actual fusion mask. Other cameras can produce a plausible
        # composite even when every sampled depth in one view is invalid.
        if (require_depth_for_slot is not None and not len(xyz) and
                not (sky_key == (require_depth_for_slot, name) and np.isposinf(depths[i]).all())):
            from frc_rebuilt.rl.camera import CameraFrameError, EmptyDepthFrameError
            depth = np.asarray(depths[i])
            finite = np.isfinite(depth)
            in_range = finite & (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M)
            message = (
                f"No usable depth for {require_depth_for_slot}:{name} at stride {stride}, "
                f"finite={finite.sum()}/{depth.size}, in_range={in_range.sum()}"
            )
            if not finite.any():
                raise EmptyDepthFrameError(message, (require_depth_for_slot, name))
            raise CameraFrameError(message)
        points.append(xyz)
        colors.append(rgb)
        sources.append(np.full(len(xyz), i, np.uint8))
    xyz, rgb, source = map(np.concatenate, (points, colors, sources))
    return xyz, rgb, source, birdseye(xyz, rgb)


def read_surround_batch(rgb, cameras, slots, *, sky_key=None, executor=None):
    """Append a metric observation without changing the legacy RGB contract."""
    from frc_rebuilt.competition_robot import CAMERA_SURROUND_NAMES
    from frc_rebuilt.rl.camera import CameraFrameError

    require_depth = os.environ.get("FRC_REQUIRE_VIEW_DEPTH") == "1"
    features = np.empty((len(slots), 5, 160, 160), np.float32)
    def read_inputs(slot):
        # Only the simulator thread may touch a sensor or articulation.
        i = slot.index
        c = slot.controller
        joints = c._np(c.articulation.get_joint_positions())
        slides = {k: joints[j] for k, j in c._mechanism_indices.items()}
        # RGB and depth come from the same render product. The caller
        # validates the frame clocks before accessing either buffer.
        depths = []
        for name in CAMERA_SURROUND_NAMES:
            sample = cameras[i, name].get_current_frame().get("distance_to_image_plane")
            if sample is None or np.shape(sample)[:2] != rgb.shape[2:4]:
                raise CameraFrameError(f"Missing synchronized depth in {i}:{name}")
            depths.append(sample)
        return i, depths, slides

    def fuse(i, depths, slides):
        features[i] = reconstruct(
            rgb[i], depths, slides, stride=4, require_depth_for_slot=i if require_depth else None,
            sky_key=sky_key
        )[-1].features()
        if not features[i, 4].any():
            counts = {name: int(np.isfinite(depth).sum())
                      for name, depth in zip(CAMERA_SURROUND_NAMES, depths)}
            raise CameraFrameError(f"empty fused map in field {i}, finite depth counts {counts}")

    if executor is None:
        for slot in slots:
            fuse(*read_inputs(slot))
    else:
        # Workers only use NumPy arrays from this one exposure. Join even
        # failed batches before Kit can recycle buffers during a render retry.
        from concurrent.futures import wait
        futures = []
        try:
            for slot in slots:
                futures.append(executor.submit(fuse, *read_inputs(slot)))
        finally:
            wait(futures)
        for future in futures:
            future.result()
    return features
