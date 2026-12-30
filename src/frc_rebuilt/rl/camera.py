"""Camera readback and policy preprocessing shared by training and playback."""
from __future__ import annotations

import math

import numpy as np


# Match the two synchronization settings in Isaac Sim 5.1's
# isaacsim.exp.base.zero_delay.kit. Kit consumes a list in extra_args.
CAMERA_KIT_ARGS = (
    "--/app/hydraEngine/waitIdle=true",
    "--/app/updateOrder/checkForHydraRenderComplete=1000",
)


class CameraFrameError(RuntimeError):
    """A policy observation could not be obtained for this physics state."""


class BlackRGBFrameError(CameraFrameError):
    """One or more registered RGB buffers are unusable."""

    def __init__(self, bad):
        super().__init__(f"Black RGB camera buffers: {bad}")
        self.keys = tuple(bad)


class EmptyDepthFrameError(CameraFrameError):
    """The full registered depth image contained no finite pixels."""

    def __init__(self, message, camera_key):
        super().__init__(message)
        self.camera_key = camera_key


def log_empty_depth(cameras, names, slot, rgb, key, attempt, *, template_digest=None):
    """Read-only diagnostics and confirmation of a physically empty view."""
    import json
    from frc_rebuilt.competition_robot import CAMERA_RIG
    from frc_rebuilt.robot_model import quat_wxyz_to_matrix
    from frc_rebuilt.rl.surround import from_camera

    index, name = key
    report = dict(slot=index, camera=name, attempt=attempt)
    clear = False
    direct = None
    try:
        sensor = cameras[key]
        frames = {k: cameras[index,k].get_current_frame() for k in names}
        frame = frames[name]
        stamp = frame.get("rendering_frame")
        depth = np.asarray(frame["distance_to_image_plane"])
        image = rgb[index, names.index(name)]
        report.update(
            time=float(frame["rendering_time"]),
            positive_inf=int(np.isposinf(depth).sum()), negative_inf=int(np.isneginf(depth).sum()),
            nan=int(np.isnan(depth).sum()), rgb_mean=round(float(image.mean()), 3),
            rgb_std=round(float(image.std()), 3), rgb_range=[int(image.min()), int(image.max())],
            finite_by_camera={k: int(np.isfinite(f["distance_to_image_plane"]).sum())
                              for k, f in frames.items()})
        if stamp is not None:
            report["frame"] = (int(stamp) if isinstance(stamp, (int, np.integer)) else
                               [int(stamp[k]) for k in ("referenceTimeNumerator", "referenceTimeDenominator")])

        c = slot.controller
        xyz, quat = c.chassis_pose()
        chassis = quat_wxyz_to_matrix(quat)
        report.update(chassis_xyz=np.asarray(xyz).tolist(), chassis_wxyz=np.asarray(quat).tolist(),
                      chassis_up_z=round(float(chassis[2,2]), 5))
        if hasattr(sensor, "get_world_pose"):
            origin, orientation = sensor.get_world_pose(camera_axes="usd")
            rotation = quat_wxyz_to_matrix(c._np(orientation))
            report.update(pose_source="sensor", lens_xyz=c._np(origin).tolist())
        else:
            joints = c._np(c.articulation.get_joint_positions())
            slides = {k: joints[j] for k,j in c._mechanism_indices.items()}
            rotation = chassis @ from_camera(name, slides)[:3,:3]
            report["pose_source"] = "mount"
        # The sign of the lowest unnormalised pixel ray distinguishes an
        # entirely upward-looking lens from one with a view below horizontal.
        h, w = image.shape[:2]
        focal = w / (2 * math.tan(math.radians(CAMERA_RIG[name]["hfov_deg"])/2))
        rx, ry, rz = rotation[2]
        lowest = -rz - (abs(rx)*(w-1) + abs(ry)*(h-1))/(2*focal)
        report["lowest_ray_z"] = round(float(lowest), 6)
        if hasattr(sensor, "get_depth"):
            direct = sensor.get_depth(device="cpu")
            if direct is not None:
                report["annotator_finite"] = int(np.isfinite(direct).sum())
        # Do not fill in depth, ignore missing data or replace the frame.
        # A valid empty view contributes zero points to the synchronized map.
        confirmed = (report["pose_source"] == "sensor" and report["chassis_up_z"] < .9
                     and report["positive_inf"] == depth.size and report.get("annotator_finite") == 0
                     and direct is not None and np.shape(direct) == depth.shape
                     and np.isposinf(direct).all() and report["rgb_std"] > 0
                     and all(count > 0 for k,count in report["finite_by_camera"].items() if k != name))
        clear = bool(confirmed and report["lowest_ray_z"] > .01)
        if confirmed and not clear and template_digest and attempt == 4 and name == "shooter":
            from .camera_clearance import outside_shooter_view
            local = np.asarray(report["lens_xyz"]) - np.asarray(slot.origin)
            report["outside_field"] = clear = outside_shooter_view(template_digest, local, rotation, image)
    except Exception as exc:
        # An unavailable physics handle must not hide the original sensor error.
        report["diagnostic_error"] = type(exc).__name__
    print("SURROUND_DEPTH_CONTEXT", json.dumps(report, default=str), flush=True)
    return clear


def validate_camera_prim(stage, path: str, name: str) -> None:
    """Check the authored sensor before Camera() can create or alter the prim."""
    from frc_rebuilt.competition_robot import (
        CAMERA_RIG, CAMERA_RESOLUTION, camera_orientation_wxyz,
    )

    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid() or prim.GetTypeName() != "Camera":
        raise CameraFrameError(f"Missing template camera prim: {path}")
    spec = CAMERA_RIG[name]
    xyz = prim.GetAttribute("xformOp:translate").Get()
    quat = prim.GetAttribute("xformOp:orient").Get()
    if xyz is None or quat is None or not np.allclose(xyz, spec["position"], atol=1e-5):
        raise CameraFrameError(f"Wrong camera mount: {path}")
    orientation = np.asarray([quat.GetReal(), *quat.GetImaginary()])
    expected = camera_orientation_wxyz(spec["direction"])
    # Both signs of the quaternion represent the same rotation.
    if not np.isclose(abs(orientation @ expected), 1.0, atol=1e-6):
        raise CameraFrameError(f"Wrong camera orientation: {path}")
    width, height = CAMERA_RESOLUTION
    horizontal = prim.GetAttribute("horizontalAperture").Get()
    vertical = prim.GetAttribute("verticalAperture").Get()
    focal = prim.GetAttribute("focalLength").Get()
    if (
        not all(value and value > 0 for value in (horizontal, vertical, focal))
        or not math.isclose(vertical / horizontal, height / width, rel_tol=1e-5)
        or not math.isclose(
            math.degrees(2 * math.atan(horizontal / (2 * focal))),
            spec["hfov_deg"], abs_tol=1e-3,
        )
    ):
        raise CameraFrameError(f"Wrong camera field of view or aspect ratio: {path}")


def to_policy_frames(rgb: np.ndarray) -> np.ndarray:
    """Preserve the checkpoint's stride-4 sampling grid and camera-major RGB."""
    if rgb.ndim != 5 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("policy cameras require (env, camera, height, width, 3) uint8")
    small = rgb[:, :, ::4, ::4, :]
    n, cams, h, w, c = small.shape
    return small.transpose(0, 1, 4, 2, 3).reshape(n, cams * c, h, w).copy()


def near_black_mask(rgb: np.ndarray) -> np.ndarray:
    """Per-view diagnostic. A single very dark view can be a covered lens."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 5 or rgb.shape[-1] < 3:
        raise ValueError("camera batch must have shape (env, camera, height, width, channels)")
    colors = rgb[..., :3]
    return (colors.mean(axis=(2, 3, 4)) <= 1.0) & (colors.max(axis=(2, 3, 4)) <= 2)


def _read_rgb(cameras, names, resolution, num_envs, *, samples=None):
    width, height = resolution
    frames = np.empty((num_envs, len(names), height, width, 3), np.uint8)
    for i in range(num_envs):
        for j, name in enumerate(names):
            key = (i, name)
            if key not in cameras:
                raise CameraFrameError(f"Missing camera {key}")
            # The sensor callback already copied RGB with the depth and clock.
            # Some camera adapters expose only the direct RGBA getter.
            image = samples[key].get("rgb") if samples is not None else None
            rgba = np.asarray(cameras[key].get_rgba() if image is None else image)
            if rgba.dtype != np.uint8 or rgba.shape not in (
                (height, width, 3), (height, width, 4)
            ):
                raise CameraFrameError(
                    f"Invalid camera {key}: got {rgba.shape} {rgba.dtype}, "
                    f"expected {height}x{width} uint8 RGB or RGBA"
                )
            # Copy before the next Kit update can recycle the annotator buffer.
            dst = frames[i, j]
            if rgba.strides[1:] == (4, 1):
                # Avoid a tiny strided three-byte copy per RGBA pixel.
                for k in range(3):
                    dst[:, :, k] = rgba[:, :, k]
            else:
                dst[:] = rgba[..., :3]
    peaks = frames.max(axis=(2, 3, 4))
    # A flat wall is valid. Reject an empty RGB buffer even if alpha is 255.
    invalid = peaks == 0
    if (peaks <= 2).all(axis=1).any():
        invalid |= near_black_mask(frames).all(axis=1, keepdims=True)
    if invalid.any():
        bad = [(int(i), names[j]) for i, j in np.argwhere(invalid)]
        raise BlackRGBFrameError(bad)
    return frames


def check_startup_frames(cameras, names, resolution, num_envs, target, dt):
    """Validate the callback the policy will use, not just the RGBA getter."""
    from frc_rebuilt.rl.surround import MIN_DEPTH_M, MAX_DEPTH_M

    samples = {k: c.get_current_frame() for k, c in cameras.items()}
    if len(samples) != num_envs * len(names):
        raise CameraFrameError("Incomplete startup rig")
    stamps = []
    for key, frame in samples.items():
        stamp = frame.get("rendering_time")
        if stamp is None or not target - dt + 1e-6 < float(stamp) <= target + 1e-6:
            raise CameraFrameError(f"Unsynchronized startup frame {key}")
        stamps.append(float(stamp))
        depth = np.asarray(frame.get("distance_to_image_plane"))
        if depth.shape[:2] != resolution[::-1] or depth.dtype.kind not in "fiu":
            raise CameraFrameError(f"Missing startup depth {key}")
        grid = depth[::4, ::4]
        if not ((grid >= MIN_DEPTH_M) & (grid <= MAX_DEPTH_M)).any():
            raise CameraFrameError(f"No startup depth on the fusion grid {key}")
    if max(stamps) - min(stamps) > 1e-6:
        raise CameraFrameError("Startup callback times disagree")
    _read_rgb(cameras, names, resolution, num_envs, samples=samples)


def read_camera_batch(cameras, names, resolution, num_envs, *, sim=None):
    """Read a complete batch or fail before any part reaches the actor/replay.

    Isaac 5.1 can return the previous render after a full Kit step, especially
    across resets. Compare the callback's simulation time, never pixel changes.
    Flush pending renders without adding physics steps or changing the clock.
    The warmup loop omits sim because it already advances Kit on every retry.
    """
    if not cameras or len(cameras) != num_envs * len(names):
        raise CameraFrameError(f"Incomplete rig: {len(cameras)} cameras for {num_envs} x {names}")
    if sim is None:
        return _read_rgb(cameras, names, resolution, num_envs)
    target = float(sim.current_time)
    # The clock is interpolated by Isaac. A valid stamp must be *newer*
    # than the start of this rendered tick, including on a one-tick reset.
    # The default renderer can queue three frames before publishing.
    earliest = target - float(sim.get_rendering_dt()) + 1e-6
    max_flushes = 5
    for attempt in range(max_flushes + 1):
        if attempt:
            sim.render()
            if float(sim.current_time) != target:
                raise CameraFrameError("Camera render unexpectedly advanced physics")
        samples = {key: camera.get_current_frame() for key, camera in cameras.items()}
        stamps = {}
        for key, sample in samples.items():
            stamp = sample.get("rendering_time")
            stamps[key] = float(stamp) if stamp is not None else math.nan
        if (
            not all(earliest < t <= target + 1e-6 for t in stamps.values())
            or max(stamps.values()) - min(stamps.values()) > 1e-6
        ):
            if attempt == max_flushes:
                raise CameraFrameError(f"Stale cameras at simulation time {target}: {stamps}")
            continue
        try:
            return _read_rgb(cameras, names, resolution, num_envs, samples=samples)
        except CameraFrameError:
            if attempt == max_flushes:
                raise


def read_gui_frames(cameras, names, resolution, *, ready, sim=None):
    """Allow asynchronous initialization only before the first policy action."""
    try:
        batch = read_camera_batch(
            {(0, name): camera for name, camera in cameras.items()},
            names, resolution, 1, sim=sim,
        )
    except CameraFrameError:
        if ready:
            raise
        return None, 0.0
    return batch, float(batch.std(axis=(2, 3, 4)).min()) if not ready else 0.0
