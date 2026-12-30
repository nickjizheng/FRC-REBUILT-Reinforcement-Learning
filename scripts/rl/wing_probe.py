"""Isolated near and long-range calibration. Standard LIVE reset, motor commands and HUB.

The bench starts in a scoring position with 1–32 already loaded. These
midmatch drills have no policy or match score. Confirm candidates separately
in compression_auto with real pickup, both wings, traffic and all 12 cameras.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.rl import hopper_probe as hp
from frc_rebuilt.compressed_shot import ShotProfile


def pose(distance, side=1):
    if not 2.15 <= distance <= 4.9 or side not in (-1,1):
        raise ValueError("Use a flat shooting bay between 2.15 and 4.9 metres")
    if distance < 3.4:
        # Keep the near fixture clear of the ramp as it moves towards the HUB.
        y = -1.98
        x = side * math.sqrt(distance**2-y**2)
    else:
        x = side * min(3.1, .81 * distance)
        y = -math.sqrt(distance**2-x**2)
    return x, y-3.6449, math.degrees(math.atan2(y,x))


def metrics(rows, count):
    shots, goals = rows[-1]["shots"], rows[-1]["hub"]
    exits = np.flatnonzero(np.diff([r['shots'] for r in rows])>0)+1
    if not 0 <= goals <= shots <= count or not len(exits):
        raise ValueError("Unexpected discharge counts")
    seconds = float(exits[-1]-exits[0]+1)/30
    return dict(shots=shots, goals=goals, accuracy=goals/shots,
                range_m=float(np.median([rows[i]["range_m"] for i in exits])),
                duration=seconds, rate=shots/seconds, scored_per_s=goals/seconds,
                first=rows[exits[0]]["time_s"], last=rows[exits[-1]]["time_s"])


def burst(args,env,index,case,profile,progress):
    from scripts.rl import drive_probe, overnight, route_phases
    from frc_rebuilt.rl.cycle_v2 import CyclePhase
    from frc_rebuilt.rl.auxiliary_memory import check_commit

    slot = env.slots[0]
    c = slot.controller
    env.replay_seed = 7511
    x,y,yaw = pose(case["distance"], case.get("side",1))
    count = case["load"]
    fixture = drive_probe.Case("wing", "carpet",x,y,yaw,count,(0.,0.,0.),0)
    ids = drive_probe._stage(env,slot,fixture)
    slot.router.strict_eligibility = True
    slot.router.rng.seed(int(slot.stage_d_episode_seed))
    if slot.router.sandbox or c.large_hopper or len(ids) != count or c.shots_fired:
        raise RuntimeError("Wrong reset conditions")
    # This is a loaded mid-match reset. Seed only the actual magazine IDs.
    slot.cycle_v2.reset(ids,c.chassis_pose()[0],phase=CyclePhase.SCORE,qualified_ids=ids)
    slot.cycle_v2_progress_phase = CyclePhase.SCORE
    c.compressed_shot = profile
    folder = args.out/f"trial{index:02}"
    folder.mkdir()
    rec = hp.Recorder(slot)
    finished = None
    try:
        for tick in range(110):
            if tick%10==0:
                check_commit()
                drive_probe.check_stop(args)
                progress()
            phase = "shoot" if tick >= 5 else "return"
            fire = phase=="shoot" and finished is None
            cmd = np.array([0.,0.,0.,-1.,1.,1. if fire else -1.,-1.],np.float32)
            route_phases.sync(slot,phase,None if not tick else rec.phase,cmd,tick)
            rec.phase,rec.cmd = phase,cmd.tolist()
            drive_probe.check_step(*env.step(cmd[None,:]))
            if len(rec.rows)!=(tick+1)*3 or (tick<5 and c.shots_fired):
                raise RuntimeError("Uncommanded release or missed controller tick")
            if finished is None and c.shots_fired==count:
                finished=tick
            if finished is not None and tick-finished>=20:
                break
        summary = metrics(rec.rows,count)
        summary.update(case=case,index=index,remaining=len(c.magazine),
                       throat=len(c.intake_transit),contract=args.contact_contract)
        overnight.write_json(folder/"result.json",summary)
        return summary
    finally:
        rec.close()
        (folder/"samples.json").write_text(json.dumps(rec.rows,allow_nan=False))
        np.save(folder/"local_fuel.npy",np.asarray(rec.local),allow_pickle=False)


def run(args,env,progress):
    from scripts.rl import overnight,shift_play
    if (env.cameras or len(env.slots)!=1 or args.contact_contract["template"]!=args.version
            or env.fuel_per_env!=504 or args.physx_dispatcher!=(args.out/"USE_PHYSX_DISPATCHER").is_file()):
        raise RuntimeError("Unexpected bench environment")
    shift_play.configure(env,True)
    results = []
    for i,case in enumerate(args.cases):
        profile = ShotProfile(**case["profile"]) if case.get("profile") is not None else None
        r = burst(args,env,i,case,profile,progress)
        results.append(r)
        overnight.write_json(args.out/"results.json",results)
        print("WING",i,case["name"],round(r["range_m"],2),r["goals"],"/",r["shots"],
              round(r["rate"],2),round(r["scored_per_s"],2),flush=True)
    print("WING_COMPLETE",len(results),flush=True)


def main():
    from scripts.rl import overnight
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src",type=Path,default=hp.REFERENCE)
    p.add_argument("--profiles",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--version",choices=["v10","v12","v13","v14","v15"],required=True)
    args=p.parse_args()
    args.cases=json.loads(args.profiles.read_text(encoding="utf-8-sig"))
    for c in args.cases:
        pose(c["distance"], c.get("side",1))
        if type(c["load"]) is not int or not 1 <= c["load"] <= 32 or not c["name"]:
            p.error("Each fixture needs a name and 1–32 FUEL")
        if c.get("profile") is not None:
            ShotProfile(**c["profile"])
    check_commit(starting=True,assessment_fields=1)
    hp.prepare(args)
    overnight.simulate(args,run,route_factory=hp.environment)


if __name__=="__main__":
    main()
