"""Re-drive one recorded solo route with live Isaac physics, FUEL and sensing.

Only the reference pose, original driver commands and the timing of phase
changes are inputs. Scores, shot counts and loads all come from the simulation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rl import overnight, physical_rerun
from frc_rebuilt.rl.auxiliary_memory import check_commit


def correction(pose, row, motion):
    """Field-frame, velocity-damped error at the same pre-action tick."""
    delta = np.asarray(row[2:4],float)-8*np.asarray(pose[:2])
    dv = np.asarray(motion[2:4])-pose[4:6]
    sine, cosine = motion[:2]
    angle = math.atan2(sine*pose[3]-cosine*pose[2],cosine*pose[3]+sine*pose[2])
    da = motion[4]-pose[6]
    return delta, angle, 1.12*delta+.58*dv, .96*angle+.60*da


def track(pose, row, motion, *, dumping, loaded):
    cmd = np.array(row[7:14],np.float32)
    delta, angle, dv, turn = correction(pose,row,motion)
    if dumping:
        cmd[:3] = 0.
    elif row[1] == "shoot":
        # During firing the physical aiming loop needs to turn the chassis.
        # Keep the park brake applied. Only correct a genuine failure to
        # reach the home side of the bump or an unsafe position near the hub.
        if loaded:
            cmd[:3] = 0.
            if pose[1]*8 > overnight.PARKING_Y:
                cmd[:2] = np.clip(dv,-.67,.67)
        elif abs(cmd[2]) > .025:
            cmd[2] += turn
    else:
        cmd[:2] += dv
        cmd[2] += turn
        # On the final reversal at the trench, clear the post before
        # adding the recorded sideways drive and yaw. Otherwise tiny
        # differences in the load can wedge the chassis against the post.
        x,y = pose[:2]*8
        if (row[1]=="return" and abs(x)>2.94 and -3.55<y<-2.80
                and row[3]>-3.5 and row[8]>0):
            w = np.clip((-2.80-y)/.23,0.,1.)
            clear = np.array([
                1.2*(math.copysign(3.35,x)-x)-.60*pose[4],
                np.clip(.40+1.25*delta[1]+.55*(motion[3]-pose[5]),.23,.87),
                -.94*math.atan2(pose[3],-pose[2])-.60*pose[6]])
            cmd[:3] = (1.-w)*cmd[:3]+w*clear
        # Let the base settle when a return reaches the recorded parking
        # area, even if a small displacement remains after physical contact.
        if (row[1]=="return" and pose[1]*8 <= overnight.PARKING_Y
                and np.linalg.norm(delta) < .23 and not any(row[7:10])):
            cmd[:3] = 0.
    if not np.isfinite(cmd).all():
        raise ValueError("Invalid reference or measured motion")
    return np.clip(cmd,-1,1), float(np.linalg.norm(delta)), math.degrees(angle)


def prepare(args):
    physical_rerun.prepare(args)
    args.num_envs=1
    data=json.loads(args.source.read_bytes())
    args.motion=data["motion"][0]
    rows=args.reference
    if len(rows)!=1600 or len(args.motion)!=1600 or any(
            r[0]!=t or len(r)!=14 or r[1] not in ("exit","collect","return","shoot")
            or r[13]>0 for t,r in enumerate(rows)):
        raise ValueError("Incomplete solo route or unsupported pass")
    if not np.isfinite(args.motion).all() or np.shape(args.motion)!=(1600,5):
        raise ValueError("Invalid motion archive")
    # This playback is a physical controller, not a sampled model rollout.
    overnight.write_json(args.out/"physical.json",dict(
        source=args.source.stem, source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        seed=args.rec["seed"], original_goals=data["episodes"][0]["verified"], ticks=1599,
        control="route", original_shots=data["episodes"][0]["shots"]))


def run(args,env,progress):
    from scripts.rl import shift_play, route_phases
    r=args.rec
    if (args.physics_threads!=r["physics_threads"] or
            args.physx_dispatcher!=r["physx_dispatcher"] or args.contact_contract!=r["contact_contract"]):
        raise ValueError("Physics scheduling or contacts differ from the source")
    env.rng=np.random.default_rng([r["seed"],2])
    shift_play.configure(env,False)
    viewer=physical_rerun.Capture(env,args.out,len(args.reference))
    obs=env.reset_slots([0])
    slot,=env.slots
    c=slot.controller
    if (slot.router.sandbox or slot.cycle_v2_stats["fuel_layout"]!="official"
            or len(c.magazine)!=8 or not env.cfg.catch_lobs):
        raise ValueError("Invalid physical staging")
    slot.router.strict_eligibility=True
    slot.router.rng.seed(int(slot.stage_d_episode_seed))
    log=[]
    prev=None
    for tick,(row,motion) in enumerate(zip(args.reference,args.motion,strict=True)):
        if tick%10==0:
            progress()
            check_commit()
            if (args.out/"STOP").exists():
                raise InterruptedError("Stop requested")
        p=obs["proprio"][0]
        phase=row[1]
        cmd,dist,yaw=track(p,row,motion,dumping=slot.dumping,loaded=bool(c.magazine))
        if tick<1599:
            route_phases.sync(slot,phase,prev,cmd,tick)
        shots=int(c.shots_fired)
        goals=int(slot.custody.fresh_score+slot.custody.recycled_score)
        sensor=int(slot.router.scored["blue"])
        onboard=len(c.magazine)
        if goals>min(shots,sensor) or cmd[6]>0 or (cmd[5]>0 and phase!="shoot"):
            raise ValueError("Invalid launch mode or credited score")
        actual=[tick,phase,float(p[0])*8,float(p[1])*8,onboard,shots,goals,*cmd.tolist()]
        viewer.save(tick,slot,actual)
        log.append([dist,yaw,slot.cycle_v2.phase.name,bool(slot.dumping),sensor,*p[2:7].tolist()])
        if tick%20==0 or phase!=prev or tick==1599 or cmd[5]>0:
            print("ROUTE",tick,phase,log[-1][2],"xy",np.round(actual[2:4],2).tolist(),
                  "err",round(dist,3),"yaw",round(yaw,1),"load",onboard,
                  "shots",shots,"goals",goals,"trigger",bool(cmd[5]>0),flush=True)
        if tick==1599:
            break
        prev=phase
        obs,legacy,done,info=env.step(cmd[None,:])
        if info["unhealthy"] or np.any(done) or not np.isfinite(legacy).all():
            raise RuntimeError(overnight.rejected_step(r["seed"],tick,legacy,done,info))
    viewer.fuel.flush()
    np.save(args.out/"chassis.npy",viewer.pose)
    overnight.write_json(args.out/"path.json",viewer.rows)
    overnight.write_json(args.out/"tracking.json",log)
    error=np.array([f[0] for f in log])
    result=dict(source=args.source.stem,layout="official",seed=r["seed"],
                shots=shots,verified=goals,hub_count=sensor,frames=len(viewer.rows),
                mean_m=float(error.mean()),median_m=float(np.median(error)),
                p95_m=float(np.percentile(error,95)),max_m=float(error.max()),
                within_25cm=float(np.mean(error<=.25)),triggers=[v[0] for v in viewer.rows if v[12]>0])
    overnight.write_json(args.out/"result.json",result)
    (args.out/"complete").write_text(str(len(viewer.rows)))
    print("ROUTE_COMPLETE",json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check_commit(starting=True,assessment_fields=1)
    prepare(args)
    overnight.simulate(args,run)
