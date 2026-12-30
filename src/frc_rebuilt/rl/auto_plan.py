"""Dry-run the AUTO controller with actuator lag before launching Isaac.

This only screens geometry and timing. No score or collection prediction.
The clock, representative unload times and speed reductions perturb traffic
in these previews only. The actual routine uses physical sensor feedback.
"""
import numpy as np
from frc_rebuilt.rl.auto_clearance import clearance
from frc_rebuilt.rl import alliance_opening
from frc_rebuilt.rules import FIELD_WIDTH_M, HUB_FOOTPRINT_M


def field_gap(poses):
    """Signed distance bound to the side walls, blue HUB and two trench posts."""
    x, y, yaw = np.moveaxis(poses, -1, 0)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    x, y = x+.005*c, y+.005*s
    rx, ry = .585*abs(c)+.43*abs(s), .43*abs(c)+.585*abs(s)
    gaps = {"wall": float(np.min(FIELD_WIDTH_M/2-abs(x)-rx))}
    half = HUB_FOOTPRINT_M/2
    for name, cx, w in (("hub", 0., half), ("right", 2.585, .134), ("left", -2.585, .134)):
        dx, dy = x-cx, y+3.6449
        g = np.maximum.reduce([abs(dx)-rx-w, abs(dy)-ry-half,
                               abs(dx*c+dy*s)-.585-w*abs(c)-half*abs(s),
                               abs(dx*s-dy*c)-.43-w*abs(s)-half*abs(c)])
        gaps[name] = float(g.min())
    return gaps


def preview(params=None, slow=None, delay=0, discharge=39, routine=alliance_opening):
    drivers = routine.build(params)
    pose = np.array([[3.3582, -3.885, 90.], [-3.3582, -3.885, 90.], [0., -5.70, 90.]])
    p = np.zeros((3, 22))
    p[:, 8] = 1.
    p[2, 10] = .99
    velocity = np.zeros((3, 3))
    unloading = np.zeros(3, int)
    preload_shooting = np.zeros(3, int)
    poses, phases = [], []
    for tick in range(201):
        poses.append(pose.copy())
        p[:, :2] = pose[:, :2]/8.
        p[:, 2] = np.sin(np.deg2rad(pose[:, 2]))
        p[:, 3] = np.cos(np.deg2rad(pose[:, 2]))
        p[:, 4:6] = velocity[:, :2]/4.
        p[:, 6] = np.deg2rad(velocity[:, 2])/6.
        actions = routine.commands(drivers, tick, p)
        phases.append([d.phase for d in drivers])
        for i, (a, driver) in enumerate(zip(actions, drivers)):
            x, y = pose[i, :2]
            if driver.phase == "shoot" and getattr(driver,"preloading",False):
                # A short first volley changes the center's starting pose.
                # This is a clearance preview only. No credit is awarded.
                preload_shooting[i] += 1
                if preload_shooting[i] >= round(discharge*.2):
                    p[i,8] = 0.
            elif driver.phase == "shoot":
                unloading[i] += 1
                if unloading[i] >= discharge:
                    p[i, 8], p[i, 13] = 0., 1.
            elif preload_shooting[i] and driver.phase=="collect" and not driver.again:
                p[i,8] = 1.
            p[i, 10] = np.clip(p[i, 10]+.115*a[4], .02, .99)
            speed = 3.213*(.70 if a[3]>0 or a[5]>0 else driver.gain)
            if -4.15 < y < -3.10 and abs(x) < 2.15:
                speed *= .59
            if -1.25 < y < .32 and a[3]>0:
                speed *= .84
            goal = np.array([speed*a[0], speed*a[1], 213*a[2]])
            if slow == i and 32 <= tick < 32+delay:
                goal[:] = 0.
            velocity[i] += np.clip(.48*(goal-velocity[i]), [-.44,-.44,-48], [.44,.44,48])
        pose += .1*velocity
    return dict(time=(np.arange(201)/10).tolist(), poses=np.array(poses).round(5).tolist(),
                phases=phases)


def inspect_plan(params=None, routine=alliance_opening):
    scenarios = {}
    for name, opts in (("nominal", {}), ("early_empty", dict(discharge=31)),
                       ("late_empty", dict(discharge=48)),
                       *((f"delay_{i}_{n}", dict(slow=i, delay=n))
                         for i in range(3) for n in (5, 10))):
        plan = preview(params, routine=routine, **opts)
        if name == "nominal":
            primary = plan
        poses = np.asarray(plan["poses"])
        report = clearance(poses)
        report["field_gap_m"] = field_gap(poses)
        # Conservative bumper rule, on flat ground at midfield.
        a = np.deg2rad(poses[..., 2])
        rear = poses[..., 1]-.142*np.sin(a)-.43*(abs(np.sin(a))+abs(np.cos(a)))
        report["centerline_margin_m"] = -float(rear.max())
        report["reached_bays"] = all(
            any(row[i]=="shoot" for row in plan["phases"][next(
                (k for k,r in enumerate(plan["phases"]) if r[i]=="return"), len(plan["phases"])):])
            for i in range(3))
        scenarios[name] = report
    practice = (params or {}).get("unopposed",False) is True
    # Crossing is a separate practice experiment, never an automatic fallback.
    passed = all(r["gap_m"] >= .08 and (practice or r["centerline_margin_m"] >= .05) and r["reached_bays"]
                 and min(r["field_gap_m"].values()) > 0.
                 for r in scenarios.values())
    return dict(passed=passed, unopposed=practice, scenarios=scenarios, **primary)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New route JSON to write")
    parser.add_argument("--params", type=Path, help="Optional overrides as a JSON object")
    args = parser.parse_args()
    overrides = json.loads(args.params.read_bytes()) if args.params else {}
    route = inspect_plan(overrides)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(dict(params=overrides, **route), file)
    for name, row in route["scenarios"].items():
        print(f"{name:15s} robots {row['gap_m']:+.3f} m   "
              f"field {min(row['field_gap_m'].values()):+.3f} m   "
              f"centerline {row['centerline_margin_m']:+.3f} m")
    if not route["passed"]:
        raise SystemExit("Plan rejected")
