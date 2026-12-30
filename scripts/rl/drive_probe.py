"""Isolated, non-scoring drive tests for the v6 two-field Isaac worker.

Invoke with overnight.simulate(args, run). No learned actions or PPO data.
Every case is a separate reset. Both fields use the official floor layout,
opposite X starts and reflected commands. Only these fixtures override starts.
The v6 pose, encoder, height and wheel samples are taken at policy rate.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from frc_rebuilt.rl.spec import decode_policy_actions
from frc_rebuilt.swerve import MODULE_ORDER, MODULE_POSITIONS, WHEEL_RADIUS_M

V6 = "b809a84976c8716920c062e0aa63379aaa47b04ab017186bdd5566c043ac0204"
V7 = "8b1385fd91b52a547b15ce32331569ca8aa82476f6e0fd9708996f44023b7269"
TIRE_HALF_WIDTH = .0225
SETTLE = 5


@dataclass(frozen=True)
class Case:
    name: str
    surface: str
    x: float
    y: float
    heading: int
    load: int
    drive: tuple[float, float, float]
    ticks: int

    def pose(self, index):
        yaw = math.radians(self.heading)
        return (-self.x, self.y, math.pi - yaw) if index else (self.x, self.y, yaw)


def fixtures() -> list[Case]:
    cases = []
    for heading in (90, 0):
        for axis, label in enumerate(("x","y","yaw")):
            for sign in (-1,1):
                drive = tuple(float(v)*sign*.30 for v in np.eye(3)[axis])
                name = f"free_{heading}_{label}_{'plus' if sign>0 else 'minus'}"
                cases.append(Case(name, "carpet", 1.52, -5.82, heading, 0, drive, 9))
    for load in (0, 8, 24):
        for direction, y, speed in (("out", -5.22, .70), ("in", -2.07, -.70)):
            cases.append(Case(f"bump_{load}_{direction}", "bump", 1.52, y,
                              90, load, (0.,speed,0.), 24))
            if load <= 8:
                cases.append(Case(f"trench_{load}_{direction}", "trench", 3.3582,
                                  y, 90, load, (0.,speed,0.), 24))
        if load:
            cases.append(Case(f"free_{load}_loaded", "carpet", 1.52, -5.82,
                              90, load, (0.,.3,0.),9))
    # Deliberately observe the difference between wall contact and free drive.
    cases.append(Case("rail_reverse", "wall", 3.18, -5.82, 90, 0, (.35,0.,0.), 26))
    cases.append(Case("free_90_y_plus_repeat", "carpet", 1.52, -5.82,
                      90, 0, (0.,.3,0.), 9))
    return cases


def actions(case, tick):
    # [field X, field Y, CCW yaw, intake, storage, shoot, ferry]
    request = np.zeros((2,7), dtype=np.float32)
    request[:,3:] = -1
    if case.surface != "trench":
        request[:,4] = 1
    if tick >= 0:
        sign = -1 if case.surface == "wall" and tick >= 12 else 1
        request[0,:3] = np.asarray(case.drive)*sign
        request[1,:3] = request[0,:3] * (-1,1,-1)
    return request


def wheel_bottom(height, rotation, steer, *, offset=0.):
    """Nominal v6 cylinder low points relative to z=0, not contact forces.

    The tire spins about local Y and steers about local Z. This is geometry
    from the rigid-body pose and measured steer, ignoring joint compliance.
    Do not compare to the carpet when near a raised surface.
    """
    rz = np.asarray(rotation)[2]
    xy = np.array([MODULE_POSITIONS[m] for m in MODULE_ORDER])
    xy[:,0] += offset
    center_z = height + xy @ rz[:2] + WHEEL_RADIUS_M*rz[2]
    axis_z = np.clip(np.cos(steer)*rz[1] - np.sin(steer)*rz[0], -1., 1.)
    return center_z - (WHEEL_RADIUS_M*np.sqrt(1-axis_z**2)
                       + TIRE_HALF_WIDTH*np.abs(axis_z))


def response(drive, poses):
    """Signed motion along the requested axis. Radians for turns, else metres."""
    axis = int(np.argmax(np.abs(drive)))
    trace = np.asarray(poses)[:,axis]
    if axis == 2:
        trace = np.unwrap(trace)
    return float(np.sign(drive[axis])*(trace[-1]-trace[0]))


def check_step(obs, rewards, done, info):
    if (info["unhealthy"] or np.any(done) or not np.isfinite(rewards).all()
            or not np.isfinite(obs["proprio"]).all()):
        raise RuntimeError(f"Invalid probe step, unhealthy={info['unhealthy']}, done={done}")


def check_stop(args):
    deadline = getattr(args,"end_epoch",0.)
    if (Path(args.out)/"STOP").exists() or (deadline and time.time() >= deadline):
        raise InterruptedError("Drive probe stopped or out of time")


def save(path, payload):
    data = json.dumps(payload, allow_nan=False, indent=1)
    with Path(path).open("x",encoding="utf8") as f:
        f.write(data)


def _stage(env, slot, case):
    """Complete the diagnostic staging before advancing the first physics frame."""
    from frc_rebuilt.competition_robot import quat_wxyz_to_matrix
    from frc_rebuilt.rl.cycle_v2 import CyclePhase
    from frc_rebuilt.rl.vec_env import _clear_spawn, _LIVE_EXTRA_LOCAL, _neutral_floor_ids

    # The same 504 bodies stay on the field. Reset the two fields to the same
    # template even though slot 1 normally randomizes the neutral zone.
    env._reset_slot(slot)
    x,y,yaw = case.pose(slot.index)
    position = np.array([x,y,.01], np.float32)
    q = np.array([math.cos(yaw*.5),0.,0.,math.sin(yaw*.5)], np.float32)
    slot.articulation.set_world_pose(position, q)
    slot.articulation.set_velocities_zero()
    positions = _clear_spawn(env._fuel_home.copy(),x,y,yaw)
    ids = np.arange(slot.fuel.count)
    slot.fuel.set_world_poses(positions=positions, indices=ids,
                              orientations=env._fuel_home_quat.copy())
    # _reset_slot zeroed all fuel and joint velocities. Reset the storage,
    # controller state, encoder pose, motor targets and preload accounting.
    c = slot.controller
    c.reset_match_state()
    c.snap_storage_state(case.surface != "trench")
    c.drive_swerve(0.,0.,0.)
    c.intake_on = False
    selected = list(range(408,408+min(case.load,8)))
    if selected:
        c.preload(slot.fuel, count=len(selected), indices=selected)
    if case.load > 8:
        # Existing LIVE skill slots only. No added mass or forced retention.
        n = case.load-8
        if n > len(_LIVE_EXTRA_LOCAL) or case.surface == "trench":
            raise ValueError("No approved placement for this probe")
        pool = _neutral_floor_ids(positions)
        extra = pool[(positions[pool,1] > 0.) & ~np.isin(pool,selected)][:n]
        if len(extra)!=n:
            raise ValueError("No staging bodies available")
        local = _LIVE_EXTRA_LOCAL[:n]
        slot.fuel.set_world_poses(
            positions=(position + local @ quat_wxyz_to_matrix(q).T).astype(np.float32),
            indices=extra,
        )
        selected.extend(extra.tolist())
    c.sync_magazine(slot.fuel)
    if set(c.magazine)!=set(selected):
        raise RuntimeError(f"Physical preload mismatch {case.name} {c.magazine} {selected}")
    c.balls_collected = 0
    slot.custody.reset(c.magazine)
    phase = CyclePhase.RETURN if case.surface in ("bump","trench") and case.drive[1]<0 else CyclePhase.LEAVE
    slot.cycle_v2.reset(c.magazine,position,phase=phase,qualified_ids=())
    slot.cycle_v2_progress_phase = phase
    return selected



def _sample(slot, initial_ids, *, offset=0.):
    from frc_rebuilt.competition_robot import quat_wxyz_to_matrix

    c = slot.controller
    p, q = c.chassis_pose()
    yaw = c.chassis_yaw()
    v, omega = c.chassis_velocity()
    angles = slot.articulation.get_joint_positions()
    speeds = slot.articulation.get_joint_velocities()
    steer = np.array([angles[c._steer_indices[m]] for m in MODULE_ORDER])
    drive = [c._drive_indices[m] for m in MODULE_ORDER]
    measured = speeds[drive]
    # The batched tensor API reports the last applied target in addition to
    # the measured joint rate. Missing readback is kept explicit.
    targets = None
    try:
        joint = slot.articulation._b.get_applied_actions().joint_velocities
        if joint is not None:
            readback = c._np(joint)[slot.index,drive]
            if np.isfinite(readback).all():
                targets = readback.tolist()
    except (AttributeError, IndexError, TypeError, RuntimeError):
        pass
    rot = quat_wxyz_to_matrix(q)
    bottom = wheel_bottom(float(p[2]),rot,steer,offset=offset)
    fuel,_ = slot.fuel.get_world_poses()
    if not np.isfinite(fuel).all() or c.shots_fired:
        raise RuntimeError("Probe contains nonfinite FUEL or an unexpected shot")
    nearby = np.linalg.norm(fuel[:,:2]-p[:2],axis=1)
    loose = (fuel[:,2]<.18) & (fuel[:,2]>=0.)
    loose[list(c.magazine)] = False
    return dict(
        pose=[float(p[0]),float(p[1]),yaw], z=float(p[2]), q=q.tolist(),
        twist=[float(v[0]),float(v[1]),float(omega)],
        field_target=[*map(float,c._driver_field_velocity),float(c._driver_omega)],
        steer_rad=steer.tolist(), wheel_rad_s=measured.tolist(), wheel_target_rad_s=targets,
        tilt_deg=math.degrees(math.acos(float(np.clip(rot[2,2],-1.,1.)))),
        wheel_bottom_z_m=bottom.tolist(), loose_within_90cm=int(np.sum(loose & (nearby<=.90))),
        extension=float(c.container_extension), intake_rad=float(angles[c._mechanism_indices["intake_fold"]]),
        load=len(c.magazine), retained=len(set(c.magazine).intersection(initial_ids)),
    )


def describe(case, index, samples):
    # Last settled sample is the true initial pose of the driven test.
    rest = samples[SETTLE-1]["after"]
    active = samples[SETTLE:]
    rows = [s["after"] for s in active]
    poses = [rest["pose"]] + [r["pose"] for r in rows]
    d = active[0]["decoded"]
    axis = int(np.argmax(np.abs(d)))
    span = 12 if case.surface=="wall" else len(rows)
    travel = response(d,poses[:span+1])
    tag = "yaw_rad" if axis==2 else "axis_m"
    errors = [np.abs(np.subtract(r["wheel_rad_s"],r["wheel_target_rad_s"])) for r in rows
              if r["wheel_target_rad_s"] is not None]
    actual = np.array([r["twist"][axis] for r in rows[:span]])
    target = np.array([r["field_target"][axis] for r in rows[:span]])
    peak_z = max(r["z"] for r in rows)
    report = dict(slot=index, start=poses[0], end=poses[-1], settled_load=rest["load"],
                  retained=rows[-1]["retained"], drive=d, signed_travel=travel, units=tag,
                  aligned_speed_median=float(np.median(actual)*np.sign(d[axis])),
                  aligned_target_median=float(np.median(target)*np.sign(d[axis])),
                  wheel_error_p90_rad_s=float(np.percentile(errors,90)) if errors else None,
                  peak_z_m=peak_z, peak_tilt_deg=max(r["tilt_deg"] for r in rows),
                  max_floor_fuel_nearby=max(r["loose_within_90cm"] for r in [rest]+rows),
                  max_all_wheels_bottom_m=max(min(r["wheel_bottom_z_m"]) for r in rows),
                  min_extension=min(r["extension"] for r in rows),
                  max_extension=max(r["extension"] for r in rows))
    if case.surface=="wall":
        report.update(reverse_travel_m=response(-np.array(d),poses[span:]))
    elif case.surface=="carpet":
        # Only clean, successfully staged probes contribute to sign conclusions.
        report.update(clear=report["max_floor_fuel_nearby"]==0 and rest["load"]==case.load,
                      direction="expected" if travel>.05 else "reversed" if travel<-.05 else "weak")
    else:
        passed = poses[-1][1]>=-2.45 if d[1]>0 else poses[-1][1]<=-4.84
        report.update(cleared=bool(passed))
    return report


def run(args, env, progress=None):
    """Execute a bounded diagnostic only. Writes one result per successful pair."""
    check_stop(args)
    dest = Path(getattr(args,"probe_out",None) or Path(args.out)/"probe")
    dest.mkdir(parents=True,exist_ok=True)
    template = hashlib.sha256(Path(env.cfg.template_usd).read_bytes()).hexdigest()
    variant=getattr(args,"probe_v7",False)
    if template!=(V7 if variant else V6) or len(env.slots)!=2 or env.fuel_per_env!=504 or len(env.cameras)!=8:
        raise ValueError("Unexpected geometry or rig for isolated physical tests")
    reports = []
    for case in fixtures():
        check_stop(args)
        print("PROBE_TICK",case.name,"reset",flush=True)
        initial = [_stage(env,s,case) for s in env.slots]
        trajectories = [[],[]]
        for tick in range(-SETTLE, case.ticks):
            check_stop(args)
            cmd = actions(case,tick)
            decoded = decode_policy_actions(cmd,env.spec)
            obs,reward,done,info = env.step(cmd)
            check_step(obs,reward,done,info)
            for i,s in enumerate(env.slots):
                snap = _sample(s,initial[i],offset=-.142 if variant else 0.)
                trajectories[i].append(dict(tick=tick,requested=cmd[i].tolist(),
                                             decoded=decoded.driver[i].tolist(),after=snap))
            if tick%10==0:
                print("PROBE_TICK",case.name,tick,flush=True)
                if progress is not None:
                    progress()
        fields = [describe(case,i,seq) for i,seq in enumerate(trajectories)]
        print("PROBE_CASE",case.name,[round(f["signed_travel"],3) for f in fields],flush=True)
        record = dict(case=asdict(case),fields=fields)
        save(dest/(case.name+".json"),dict(**record,initial_ids=initial,steps=trajectories))
        reports.append(record)
    signs = [f for row in reports if row["case"]["surface"]=="carpet"
             for f in row["fields"] if f["clear"]]
    summary = dict(version=1,template_sha256=template,modules=list(MODULE_ORDER),
                   layout="identical official template in both slots before staging",
                   use="isolated physical response only, excluded from scores, policy and PPO",
                   caveat="wheel bottom relative to z=0 from nominal geometry, no force measurement",
                   settle_ticks=SETTLE,cases=reports,valid_sign_probes=len(signs),
                   expected_sign=sum(f["direction"]=="expected" for f in signs))
    check_stop(args)
    save(dest/"summary.json",summary)
    return summary
