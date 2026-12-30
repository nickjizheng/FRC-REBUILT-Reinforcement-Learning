"""Independent, optional 10 Hz stall diagnostics and physical match recordings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np


def start_trace(out, env, seed, *, frame_count=1600):
    """Enable step_traces and/or full_physics inside the sibling audit directory."""
    audit = out.with_name(out.name + "-audit")
    ring = _start_ring(audit / "step_traces", env, seed)
    directory = audit / "full_physics"
    try:
        if directory.is_dir():
            return _Recording(ring, _start_physics(directory, ring, env, seed, frame_count=frame_count))
    except Exception as exc:
        # An optional archive must never disable the original watchdog.
        print("FULL_PHYSICS_UNAVAILABLE", repr(exc), flush=True)
    return ring


def _start_ring(directory, env, seed):
    if not directory.is_dir():
        return None
    dtype = np.dtype([
        ("tick", "<i4"), ("phase", "U12"), ("state", "<f4", (7,)),
        ("drive", "<f4", (3,)), ("load", "<i4"), ("shots", "<i4"),
        ("pending", "<i4"), ("released", "<i4"),
        ("height_m", "<f4"), ("chassis_wxyz", "<f4", (4,)), ("intake_rad", "<f4"),
        ("fuel", "<f4", (env.fuel_per_env, 3)),
    ])
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f"seed_{seed}_",
                                     suffix=".npy", delete=False) as f:
        path = f.name
    trace = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                      shape=(40, len(env.slots)))
    trace["tick"] = -1
    print("STEP_TRACE", path, flush=True)
    return trace


def record_step(trace, tick, slots, drivers, proprio, actions):
    """Capture the pre-step pose. A nonnegative tick marks a complete row."""
    if isinstance(trace, _Recording):
        if trace.ring is not None:
            _record_ring(trace.ring, tick, slots, drivers, proprio, actions)
        trace.capture(tick, slots, drivers, proprio, actions)
    elif trace is not None:
        _record_ring(trace, tick, slots, drivers, proprio, actions)


def _record_ring(trace, tick, slots, drivers, proprio, actions):
    row = trace[tick % len(trace)]
    row["tick"] = -1
    row["state"] = proprio[:, :7]
    row["drive"] = actions[:, :3]
    for key in ("height_m", "chassis_wxyz", "intake_rad"):
        row[key] = np.nan
    for entry, slot, driver in zip(row, slots, drivers, strict=True):
        router = slot.router
        entry["phase"] = driver.phase
        entry["load"] = driver.points.load
        entry["shots"] = driver.points.shots
        entry["pending"] = len(router.pending)
        entry["released"] = router.released
        # The planar observation and the commanded extension cannot tell us
        # whether the robot is high-centered or the intake is deflected.
        c = getattr(slot, "controller", None)
        if c is not None:
            try:
                pos, q = c.chassis_pose()
                entry["height_m"] = pos[2]
                entry["chassis_wxyz"] = q
                joint = c._mechanism_indices.get("intake_fold")
                if joint is not None:
                    entry["intake_rad"] = c._np(c.articulation.get_joint_positions())[joint]
            except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                # Missing diagnostic data must never end a physical rollout.
                pass
        # Last 30 Hz routing sample, before any subsequent chute release.
        points = router._previous_positions
        entry["fuel"] = np.nan if points is None else points
    row["tick"] = tick


def finish_trace(trace, tick, slots, drivers, proprio):
    """Capture the post-step terminal pose. No command is executed at that tick."""
    if isinstance(trace, _Recording):
        trace.capture(tick, slots, drivers, proprio, None)


def _start_physics(directory, ring, env, seed, *, frame_count=1600):
    # Active actions + any disabled physics + terminal state. Unwritten ticks stay -1.
    dtype = np.dtype([
        ("tick", "<i4"), ("phase", "U12"), ("state", "<f4", (7,)),
        ("action", "<f4", (7,)), ("load", "<i4"), ("shots", "<i4"), ("goals", "<i4"),
        ("chassis_xyz", "<f4", (3,)), ("chassis_wxyz", "<f4", (4,)),
        ("intake_rad", "<f4"), ("horizontal_retract", "<f4"), ("vertical_lower", "<f4"),
        ("shooter_lower", "<f4"), ("fuel", "<f4", (env.fuel_per_env, 3)),
    ])
    if ring is None:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=f"seed_{seed}_",
                                         suffix=".npy", delete=False) as f:
            path = Path(f.name)
    else:
        # Match the unique ring filename even across retries of the same seed.
        path = directory / Path(ring.filename).name
        path.touch(exist_ok=False)
    frames = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                       shape=(frame_count, len(env.slots)))
    frames["tick"] = -1
    print("FULL_PHYSICS", path, flush=True)
    return frames


@dataclass
class _Recording:
    ring: np.memmap | None
    frames: np.memmap | None

    def capture(self, tick, slots, drivers, proprio, actions):
        if self.frames is None:
            return
        try:
            row = self.frames[tick]
            row["tick"] = -1
            row["state"] = proprio[:, :7]
            row["action"] = np.nan if actions is None else actions
            last_fuel = None
            for entry, slot, driver in zip(row, slots, drivers, strict=True):
                # Local physical coordinates at the action boundary. The router
                # cache can predate a chute release and is empty at reset.
                if slot.fuel is not last_fuel or last_fuel is None:
                    positions, _ = slot.fuel.get_world_poses()
                    if positions.shape != entry["fuel"].shape or not np.isfinite(positions).all():
                        raise ValueError("Incomplete physical FUEL frame")
                    last_fuel = slot.fuel
                entry["fuel"] = positions
                c = slot.controller
                entry["chassis_xyz"], entry["chassis_wxyz"] = c.chassis_pose()
                joints = c._np(c.articulation.get_joint_positions())
                entry["intake_rad"] = joints[c._mechanism_indices["intake_fold"]]
                # Older CAD rigs may lack some of these retractors.
                for name in ("horizontal_retract", "vertical_lower", "shooter_lower"):
                    index = c._mechanism_indices.get(name)
                    entry[name] = np.nan if index is None else joints[index]
                entry["phase"] = driver.phase
                entry["load"] = driver.points.load
                entry["shots"] = driver.points.shots
                entry["goals"] = driver.points.goals
            # Publish only after every field has been copied successfully.
            row["tick"] = tick
            if actions is None:
                self.frames.flush()
        except Exception as exc:
            self.frames = None
            print("FULL_PHYSICS_DISABLED", tick, repr(exc), flush=True)
