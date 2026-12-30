"""Collect four-wide rows of FUEL, turn, then hold and release the blue HUB trigger.

Run from the repository root with Isaac Python. Mode 0 crosses the bump with
a full hopper. Modes 1 and 2 collect along opposite paths in the blue court.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig
else:
    from validate_robot_drive_intake import CONTROL_HZ, SUBSTEPS, ValidationRig

from frc_rebuilt.competition_robot import FRC_PRELOAD_COUNT, PHYSICS_CONTRACT
from frc_rebuilt.isaac_scene import HubRouter
from frc_rebuilt.rollers import MUZZLE
from frc_rebuilt.rules import FUEL_DIAMETER_M, FUEL_RADIUS_M

OFFSETS = (-0.255, -0.085, 0.085, 0.255)
ROWS = 12
BALLS = FRC_PRELOAD_COUNT + ROWS * len(OFFSETS)
RELEASE_S = 10


def layout(mode, count=BALLS):
    """The first eight floor positions are replaced by the normal match preload."""
    parking = [(-3.4 + j * 0.18, 0.3) for j in range(FRC_PRELOAD_COUNT)]
    if mode == 0:
        x, y, yaw = 1.69, 1.85, -math.pi / 2
        rows = [(x + dx, 0.9 - 0.19 * j) for j in range(ROWS) for dx in OFFSETS]
    else:
        x, y, yaw = (-1.13, -5.36, 0.0) if mode == 1 else (0.94, -6.18, math.pi)
        sign = 1 if mode == 1 else -1
        rows = [(x + sign * (0.95 + 0.19 * j), y + dy) for j in range(ROWS) for dy in OFFSETS]
    if count == 50:
        # Ten complete pickup rows, then the middle two lanes of row 11.
        rows = rows[:40] + rows[41:43]
    elif count != BALLS:
        raise ValueError("Use a 50- or 56-ball route")
    return x, y, yaw, parking + rows


def unload_metrics(start_ids, exits, feed_s):
    """Count the first exit of every original ball, including pickup transit."""
    remaining = set(start_ids)
    times = []
    for shot in exits:
        if shot["id"] in remaining:
            remaining.remove(shot["id"])
            times.append(shot["fired_s"])
    result = dict(missing_ids=sorted(remaining), feed_to_empty_s=None,
                  last_two_s=None, full_bps=None)
    if not remaining and times and feed_s is not None and times[0] > feed_s:
        duration = times[-1] - feed_s
        result.update(feed_to_empty_s=round(duration, 4),
                      full_bps=round(len(times) / duration, 3))
        if len(times) >= 3:
            result["last_two_s"] = round(times[-1] - times[-3], 4)
    return result


def xyz(point):
    return [round(float(v), 4) for v in point]


class LoadTrace:
    """Measure the largest ball-to-ball overlap in the magazine each control tick."""

    def __init__(self):
        self.peak = 0
        self.below_floor = {}
        self.previous_world = None
        self.overlaps = defaultdict(list)
        self.pairs = defaultdict(dict)

    def sample(self, rig, phase, tick, pending=()):
        c = rig.controller
        world = np.asarray(rig.fuel.get_world_poses()[0])
        if not np.isfinite(world).all():
            raise RuntimeError(f"Non-finite FUEL pose during {phase} at tick {tick}")
        for i in np.flatnonzero(world[:, 2] < 0):
            if i not in pending and i not in self.below_floor:
                self.below_floor[int(i)] = {
                    "phase": phase,
                    "tick": tick,
                    "world_m": xyz(world[i]),
                    "prev_m": xyz(self.previous_world[i])
                    if self.previous_world is not None
                    else None,
                }
        self.previous_world = world.copy()
        ids = sorted(c.captured_indices)
        self.peak = max(self.peak, len(ids))
        # Use the same local sample as the controller's occupancy test.
        overlaps = self.overlaps[phase]
        if len(ids) >= 2:
            local = c._previous_local[ids]
            distance = np.linalg.norm(local[:, None] - local[None, :], axis=2)
            np.fill_diagonal(distance, np.inf)
            i, j = np.unravel_index(distance.argmin(), distance.shape)
            mm = round(max(0.0, (FUEL_DIAMETER_M - float(distance[i, j])) * 1000), 3)
            overlaps.append(mm)
            pair = (ids[i], ids[j])
            worst = self.pairs[phase]
            if mm > worst.get(pair, {}).get("overlap_mm", 0.0):
                worst[pair] = {
                    "ids": pair,
                    "tick": tick,
                    "overlap_mm": mm,
                    "local_m": [xyz(local[i]), xyz(local[j])],
                }
        return world

    def report(self):
        result = {}
        for phase, values in self.overlaps.items():
            pairs = sorted(self.pairs[phase].values(), key=lambda p: -p["overlap_mm"])
            result[phase] = {
                "ticks_with_pairs": len(values),
                "p95_mm": round(float(np.percentile(values, 95)), 3) if values else None,
                "max_mm": round(max(values), 3) if values else None,
                "worst_pairs": pairs[:3],
            }
        return result


def load(rig, mode, trace):
    x, y, yaw, xy = layout(mode, rig.fuel.count)
    rig.reset(x, y, yaw, xy, preload=True)
    c = rig.controller
    c.intake_on = True
    sign = -1 if mode == 2 else 1
    for tick in range(260):
        pos, _ = rig.tick(strafe=-0.19) if mode == 0 else rig.tick(forward=0.20 * sign)
        trace.sample(rig, "load", tick)
        reached = pos[1] < -1.52 if mode == 0 else sign * (pos[0] - xy[-1][0]) >= -0.25
        if reached:
            break
    for tick in range(CONTROL_HZ):
        rig.tick()
        trace.sample(rig, "settle", tick)
    loaded = len(c.magazine)
    if mode == 0:
        for tick in range(5 * CONTROL_HZ):
            pos, _ = rig.tick(strafe=-0.65)
            trace.sample(rig, "cross", tick)
            if pos[1] < -5.11:
                break
    for tick in range(round(1.5 * CONTROL_HZ)):
        rig.tick()
        trace.sample(rig, "hold", tick)
    return loaded


def measure(rig, mode, release_after=None):
    trace = LoadTrace()
    loaded = load(rig, mode, trace)
    c = rig.controller
    trigger = sorted(c.magazine)
    transit = sorted(c.intake_transit)
    origin = xyz(c.chassis_pose()[0])
    router = HubRouter(rig.fuel, rig.fuel.count)
    router.sandbox = True
    exits, airborne, unattributed = [], {}, []
    first_feed = None
    peak_tilt = peak_gate = 0.
    pickup_clear_ticks = 0
    release_tick = RELEASE_S * CONTROL_HZ
    raw_after_release = []
    print(f"Mode {mode} at {origin}: {len(trigger)} stored, {len(transit)} in transit", flush=True)
    # Keep the intake running as on the collection drive. The trigger is the
    # only input that changes after the robot reaches the shooting position.
    for tick in range((RELEASE_S + 2) * CONTROL_HZ + 2):
        t = tick / CONTROL_HZ
        router.step(t)
        for team, index in router.score_events:
            shot = airborne.pop(index, None)
            if team == "blue" and shot is not None:
                shot.update(credited=True, score_s=round(t, 4))
            else:
                unattributed.append({"id": int(index), "team": team, "t": round(t, 4)})
        router.score_events.clear()
        previous = c._previous_local
        c.step_mechanisms(1 / CONTROL_HZ)
        c.step_intake(rig.fuel, set(router.pending))
        if tick > release_tick:
            # Observe the physical plane even after the controller disarms
            # the shot counter, including balls carried by residual inertia.
            plane = MUZZLE[2] + 0.055
            local = c._previous_local
            crossed = (previous[:, 2] <= plane) & (local[:, 2] > plane)
            for idx in np.flatnonzero(crossed):
                delta = local[idx] - previous[idx]
                hit = previous[idx] + delta * ((plane - previous[idx, 2]) / delta[2])
                if -0.445 <= hit[0] <= -0.17 and abs(hit[1]) <= 0.315:
                    raw_after_release.append(
                        {
                            "id": int(idx),
                            "elapsed_s": round((tick - release_tick) / CONTROL_HZ, 4),
                        }
                    )
        if tick < release_tick:
            c.state_machine.press_hold()
        else:
            c.state_machine.release_hold()
        status = c.update(rig.fuel, t, "blue", allow_drive=True)
        joints = rig.robot.get_joint_positions()
        peak_tilt = max(peak_tilt, -math.degrees(joints[c._motor_indices["bed_tilt"]]))
        peak_gate = max(peak_gate, float(joints[c._motor_indices["throat_gate"]]))
        pickup_clear_ticks += int(status["clearing_pickup"])
        if status["fired_indices"] and first_feed is None:
            raise RuntimeError("Muzzle crossing before the first feed command")
        if status["feeding"]:
            if not status["aim_locked"]:
                raise RuntimeError(f"Feeding without aim lock in mode {mode} at {t:.3f} s")
            if first_feed is None:
                first_feed = t
                if release_after is not None:
                    release_tick = tick + max(1, round(release_after * CONTROL_HZ))
            if tick >= release_tick:
                raise RuntimeError("Feeder still powered after release")
        phase = "release" if tick >= release_tick else "aim" if first_feed is None else "fire"
        world = trace.sample(rig, phase, tick, router.pending)
        for index in status["fired_indices"]:
            aim = status["solution"]
            shot = {
                "id": int(index),
                "fired_s": round(t, 4),
                "after_release_s": round((tick - release_tick) / CONTROL_HZ, 4)
                if tick > release_tick
                else None,
                "yaw_error_deg": round(float(aim["yaw_error_deg"]), 4),
                "distance_m": round(float(aim["distance_m"]), 4),
                "credited": False,
            }
            exits.append(shot)
            airborne[index] = shot
        # A later shot with a recycled ID cannot credit an earlier miss.
        for index in list(airborne):
            if (
                index in c.captured_indices
                or index in router.pending
                or world[index, 2] <= FUEL_RADIUS_M + 0.10
            ):
                del airborne[index]
        if tick >= release_tick + 2 * CONTROL_HZ:
            break
        if (
            tick >= release_tick + CONTROL_HZ
            and not c.magazine
            and not c.intake_transit
            and exits
            and t - exits[-1]["fired_s"] > 2
        ):
            break
        for _ in range(SUBSTEPS):
            rig.sim.step(render=False)

    remaining = sorted(set(c.magazine) | set(c.intake_transit))
    return {
        "mode": mode,
        "origin_m": origin,
        "loaded": loaded,
        "peak": trace.peak,
        "trigger": len(trigger),
        "trigger_transit": len(transit),
        "trigger_total": len(set(trigger) | set(transit)),
        "trigger_ids": trigger,
        "trigger_transit_ids": transit,
        "feed_s": first_feed,
        "unload": unload_metrics(set(trigger) | set(transit), exits, first_feed),
        "peak_bed_tilt_deg": round(peak_tilt, 3),
        "peak_gate_travel_m": round(peak_gate, 5),
        "pickup_clear_ticks": pickup_clear_ticks,
        "release_s": round(release_tick / CONTROL_HZ, 4),
        "observed_s": round(t, 4),
        "raw_after_release": raw_after_release,
        "points": sum(shot["credited"] for shot in exits),
        "exits": exits,
        "unattributed_scores": unattributed,
        "held": len(c.magazine),
        "transit": len(c.intake_transit),
        "remaining_local_m": [
            {"id": i, "xyz": xyz(c._previous_local[i]), "transit": i in c.intake_transit}
            for i in remaining
        ],
        "below_floor": sorted(trace.below_floor),
        "first_below": trace.below_floor,
        "overlap": trace.report(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/loaded_shooter.json"))
    parser.add_argument("--balls", type=int, choices=(50, BALLS), default=BALLS)
    parser.add_argument("--modes", type=int, choices=(0, 1, 2), nargs="+", default=(0, 1, 2))
    parser.add_argument(
        "--release-after", type=float, help="Seconds from first feed to trigger release."
    )
    args = parser.parse_args()
    if args.release_after is not None and not 0 < args.release_after <= 5:
        parser.error("--release-after must be in (0, 5] seconds")
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("FRC_FIELD", "official")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        rig = ValidationRig(args.balls)
        rows = []
        for mode in args.modes:
            row = measure(rig, mode, args.release_after)
            rows.append(row)
            print(
                f"Mode {mode}: {row['points']}/{len(row['exits'])} scored, "
                f"{row['held']} held, {row['transit']} in transit, {row['unload']}",
                flush=True,
            )
        summary = {
            "physics_contract": PHYSICS_CONTRACT,
            "physics_hz": CONTROL_HZ * SUBSTEPS,
            "control_hz": CONTROL_HZ,
            "official_field": bool(rig.stats["first_welded_field"]),
            "points": sum(r["points"] for r in rows),
            "trigger_total": sum(r["trigger_total"] for r in rows),
            "offered": args.balls * len(rows),
            "complete": sum(r["unload"]["full_bps"] is not None for r in rows),
            "exits": sum(len(r["exits"]) for r in rows),
            "raw_after_release": sum(len(r["raw_after_release"]) for r in rows),
            "after_release": sum(
                s["after_release_s"] is not None for r in rows for s in r["exits"]
            ),
            "below_floor": sum(len(r["below_floor"]) for r in rows),
            "unattributed_scores": sum(len(r["unattributed_scores"]) for r in rows),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "trials": rows}, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print("LOADED_SHOOTER", json.dumps(summary), flush=True)
        rig.sim.stop()
        if summary["below_floor"] or summary["unattributed_scores"]:
            raise RuntimeError(f"Invalid FUEL or HUB observation. See {args.out}")
    except Exception:
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
