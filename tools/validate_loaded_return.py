"""Drive real pickups through the blue trench or over the bump in a camera-free rig."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tools.validate_robot_drive_intake import CONTROL_HZ, ValidationRig
from tools.validate_robot_trench_mode import compact_envelope_top
from frc_rebuilt.competition_robot import (
    BLUE_TRENCH_START_TRANSLATION, CAD_HORIZONTAL_RETRACT_M, CAD_SHOOTER_LOWER_M,
    CAD_VERTICAL_LOWER_M, INTAKE_STOW_ANGLE_DEG,
)
from frc_rebuilt.rules import FUEL_RADIUS_M, TRENCH_CLEAR_HEIGHT_M
from frc_rebuilt.rl.auxiliary_memory import check_commit

X = BLUE_TRENCH_START_TRANSLATION[0]
BUMP_X = 1.52
TARGETS = dict(intake_fold=math.radians(INTAKE_STOW_ANGLE_DEG),
               horizontal_retract=-CAD_HORIZONTAL_RETRACT_M,
               vertical_lower=-CAD_VERTICAL_LOWER_M,
               shooter_lower=-CAD_SHOOTER_LOWER_M)


def layout(n, repetition):
    if not 0 <= n <= 64:
        raise ValueError("Need 0 to 64 offered balls")
    parked = [(-3.55 + .19*(i % 6), -1.2 + .19*(i // 6)) for i in range(72)]
    offsets = np.array([-.09, .09, -.27, .27])
    if repetition % 2:
        offsets *= -1
    for i in range(n):
        parked[i+8] = (X + offsets[i % 4], -1.08 + .18*(i//4))
    return parked


def bump_layout(n, repetition):
    if not 0 <= n <= 88:
        raise ValueError("Need 0 to 88 offered balls")
    parked = [(-3.55 + .19*(i % 6), -1.2 + .19*(i // 6)) for i in range(96)]
    offsets = (-.09, .09, -.27, .27)
    for i in range(n):
        dx = offsets[i % 4] * (-1 if repetition % 2 else 1)
        parked[i+8] = (BUMP_X + dx, -1.08 + .18*(i//4))
    return parked


def bump_trial(rig, n, repetition, preloads):
    """Return with the hopper deployed. Track retention by physical ball ID."""
    c = rig.controller
    rig.reset(BUMP_X, -2.05, math.pi/2, bump_layout(n, repetition), preload=preloads)
    initial = len(c.magazine)
    if initial != (8 if preloads else 0):
        raise RuntimeError(f"Invalid initial load {initial}")
    peak = initial
    c.intake_on = True
    target = -1.08 + .18*((n-1)//4) - .24
    for _ in range(12*CONTROL_HZ):
        p, _ = rig.tick(strafe=.20)
        peak = max(peak, len(c.magazine))
        if p[1] >= target:
            break
    reached = bool(p[1] >= target)
    for _ in range(CONTROL_HZ):
        rig.tick()
        peak = max(peak, len(c.magazine))
    c.intake_on = False
    for _ in range(CONTROL_HZ):
        rig.tick()
    before = set(c.magazine)
    peak_z = 0.
    for k in range(10*CONTROL_HZ):
        p, _ = rig.tick(forward=float(np.clip((BUMP_X-p[0])*.8, -.12, .12)), strafe=-.52)
        peak_z = max(peak_z, float(p[2]))
        if p[1] <= -5.10:
            break
    for _ in range(CONTROL_HZ):
        p, _ = rig.tick()
    crossed = bool(p[1] <= -5 and abs(p[0]-BUMP_X) < .45 and .06 < peak_z < .65)
    retained = len(before.intersection(c.magazine))
    return dict(route="bump", initial=initial, offered=n, repetition=repetition,
                reached_last_row=reached, peak=max(peak,len(before)), loaded=len(before),
                retained=retained, final=len(c.magazine), peak_z_m=peak_z, crossed=crossed,
                end_y=float(p[1]), return_s=(k+1)/CONTROL_HZ,
                passed=bool(crossed and before and retained == len(before)))


def folding_ready(phase, joints):
    return (phase == "COMPACT"
            and all(abs(joints[k]-target) < .025 for k,target in TARGETS.items())
            and compact_envelope_top(joints) < TRENCH_CLEAR_HEIGHT_M)


def floor_commands(mps):
    from frc_rebuilt.rollers import ROLLERS
    if not 0 < mps <= 1.:
        raise ValueError("Use a low positive deck speed")
    return {r.joint: -mps / r.radius for r in ROLLERS if r.group == "bed"}


def trial(rig, n, repetition, preloads, floor_mps=0.):
    c = rig.controller
    rig.reset(X, -2.05, math.pi/2, layout(n, repetition), preload=preloads)
    p, q = c.chassis_pose()
    initial = len(c.magazine)
    if initial != (8 if preloads else 0):
        raise RuntimeError(f"Invalid initial load {initial}")
    if n:
        c.intake_on = True
        target = -1.08 + .18*((n-1)//4) - .24
        for _ in range(12*CONTROL_HZ):
            p, q = rig.tick(strafe=.20)
            if p[1] >= target:
                break
        for _ in range(CONTROL_HZ):
            rig.tick()
    c.intake_on = False
    for _ in range(CONTROL_HZ//2):
        p, q = rig.tick()
    before = set(c.magazine)
    local = rig.local_balls()
    blockers = [i for i in before if local[i,0] > .046 or
                local[i,2] > (.30 if local[i,0] < -.15 else .40)]
    info = dict(offered=n, repetition=repetition, initial=initial, loaded=len(before),
                blockers=len(blockers), transit=len(c.intake_transit),
                pre_fold_ball_xyz=local[sorted(before)].round(4).tolist())
    # Experimental staging on the fully open robot. Do not drive the guide,
    # feed gate or intake. The normal compact interlock remains in charge.
    staged = 0
    if floor_mps:
        from isaacsim.core.utils.types import ArticulationAction
        cmd = floor_commands(floor_mps)
        command = ArticulationAction(
            joint_indices=np.array([c._motor_indices[j] for j in cmd], np.int32),
            joint_velocities=np.array(list(cmd.values()), np.float32))
        def stage(rig):
            rig.robot.apply_action(command)
        for _ in range(CONTROL_HZ):
            if c.compact_feeder_ready or c.intake_transit:
                break
            rig.tick(before_physics=stage)
            staged += 1
        for _ in range(CONTROL_HZ//3):
            rig.tick()
    info.update(floor_mps=floor_mps, floor_s=staged/CONTROL_HZ,
                ready_after_staging=c.compact_feeder_ready)
    def measured():
        return dict(zip(rig.robot.dof_names, map(float, rig.robot.get_joint_positions())))
    def clearance(p,q):
        tilt = math.acos(np.clip(1 - 2*(q[1]**2+q[2]**2),-1.,1.))
        top = float(p[2]) + compact_envelope_top(measured()) + .70 * math.sin(tilt)
        world = np.asarray(rig.fuel.get_world_poses()[0])
        ball_top = max((float(world[i,2])+FUEL_RADIUS_M for i in c.magazine), default=0)
        return float(TRENCH_CLEAR_HEIGHT_M - max(top, ball_top))

    c.set_storage_extended(False)
    settled = 0
    for k in range(4*CONTROL_HZ):
        p,q = rig.tick()
        good = folding_ready(c.mechanism_phase, measured()) and clearance(p,q) > 0.
        settled = settled+1 if good else 0
        if settled >= CONTROL_HZ//3:
            break
    compact = settled >= CONTROL_HZ//3
    info.update(compact=compact, phase=c.mechanism_phase, fold_s=(k+1)/CONTROL_HZ,
                after_fold=len(before.intersection(c.magazine)), x_m=float(p[0]), y_m=float(p[1]))
    entered = crossed = False
    minimum = None
    if compact and before.issubset(c.magazine):
        for _ in range(CONTROL_HZ*10):
            p,q = rig.tick(forward=float(np.clip((X-p[0])*.8,-.12,.12)), strafe=-.52)
            if -4.84 <= p[1] <= -2.45:
                d = clearance(p,q)
                minimum = d if minimum is None else min(d, minimum)
                if -4.24 <= p[1] <= -3.05 and abs(p[0]-X)<.25:
                    entered = True
            if p[1] < -4.93:
                crossed = entered
                break
        if crossed:
            for _ in range(CONTROL_HZ):
                p,q = rig.tick()
            if p[1] < -4.84:
                c.set_storage_extended(True)
                c.intake_on = False
                for _ in range(2*CONTROL_HZ):
                    p,q = rig.tick()
    retained = len(before.intersection(c.magazine))
    passed = bool(compact and crossed and c.mechanism_phase=="DEPLOYED"
                  and retained==len(before) and minimum is not None and minimum>0.)
    info.update(crossed=crossed, retained=retained, end_y=float(p[1]),
                minimum_clearance_mm=None if minimum is None else round(minimum*1000,2),
                passed=passed)
    return info


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--counts",type=int,nargs="+",default=[0,1,4,8,16,32,60])
    parser.add_argument("--repetitions",type=int,default=1)
    parser.add_argument("--empty-start",action="store_true")
    parser.add_argument("--floor-mps",type=float,default=0.)
    parser.add_argument("--also-empty",action="store_true")
    parser.add_argument("--bump",action="store_true")
    args=parser.parse_args()
    if args.bump and args.floor_mps:
        parser.error("--floor-mps only applies when folding")
    check_commit(starting=True)
    os.environ["FRC_FIELD"]="official"
    sys.argv=sys.argv[:1]
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":True, "multi_gpu":False,"disable_viewport_updates":True,
                       "width":320,"height":180})
    try:
        rig=ValidationRig(96 if args.bump else 72)
        if not rig.stats["first_welded_field"]:
            raise RuntimeError("Expected official field")
        print("LOADED_RIG",rig.stats["physics_contract"],rig.sim.get_physics_dt(),flush=True)
        with args.out.open("x") as f:
            for loaded in ((True, False) if args.also_empty else (not args.empty_start,)):
                for r in range(args.repetitions):
                    for n in args.counts:
                        check_commit()
                        if args.bump:
                            record=bump_trial(rig,n,r,loaded)
                        else:
                            record=trial(rig,n,r,loaded,args.floor_mps)
                        print(json.dumps(record,allow_nan=False),file=f,flush=True)
                        print("BUMP_TRIAL" if args.bump else "FOLD_TRIAL",json.dumps({k:v for k,v in record.items()
                              if k!="pre_fold_ball_xyz"}),flush=True)
        rig.sim.stop()
        print("LOADED_SWEEP_COMPLETE",flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
