"""Local, independent 20 s Isaac AUTO trial. No training weights are loaded or saved."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNNER_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rl import overnight, team_capture, shift_play, team_opening
from frc_rebuilt.rl import alliance_opening
from frc_rebuilt.rl.auto_plan import inspect_plan
from frc_rebuilt.rl.auxiliary_memory import check_commit


def measure(env):
    return team_opening.measure(env.slots)


def trial(args,env,index,job,progress,*,controller=alliance_opening):
    source=Path(controller.__file__)
    tag=f"{index:04}"
    version=source.read_bytes()
    # Keep each trial bound to the exact controller archived with its trace.
    spec=importlib.util.spec_from_file_location("trial_opening",source)
    routine=importlib.util.module_from_spec(spec)
    exec(compile(version,str(source),"exec"),routine.__dict__)
    (args.out/f"{tag}_controller.py").write_bytes(version)
    plan=inspect_plan(job.get("params"), routine=routine)
    digest=hashlib.sha256(version).hexdigest()
    overnight.write_json(args.out/f"{tag}_plan.json",dict(job=job,hash=digest,**plan))
    if not plan["passed"]:
        raise RuntimeError("Unsafe or incomplete planned AUTO. Inspect the route before driving.")
    print("PLAN_OK",index,min(r["gap_m"] for r in plan["scenarios"].values()),flush=True)
    seed=job["seed"]
    env.rng=np.random.default_rng([seed,2])
    env.team_varied=False
    shift_play.configure(env,True)
    obs=env.reset_slots(range(3))
    if len(env.cameras)!=12 or len(env.slots)!=3 or env.fuel_per_env!=504:
        raise RuntimeError("Expected three robots and the complete field")
    if any(s.cycle_v2_stats["fuel_layout"]!="official" for s in env.slots) or measure(env)["load"]!=[8,8,8]:
        raise RuntimeError("Bad AUTO reset")
    drivers=routine.build(job.get("params",{}))
    from frc_rebuilt.competition_robot import KEYBOARD_TRANSLATION_SCALE
    travel=float(drivers[0].gain)
    if not KEYBOARD_TRANSLATION_SCALE<=travel<=.90:
        raise ValueError("Travel scale outside the main training experiment")
    capture=team_capture.start(args.out,env,seed,index)
    start=time.monotonic()
    history=[]
    clear_ticks=[0,0,0]
    print("AUTO_START",index,job,flush=True)
    for tick in range(231):
        if tick%10==0:
            progress()
            check_commit()
            if (args.out/"STOP").exists():
                raise InterruptedError("Requested stop")
        if tick==200:
            cutoff=measure(env)
        state=obs["proprio"]
        cmd=team_opening.request(routine, drivers, env.slots, tick, state,
                                 clear_pickup=job.get("clear_pickup",True))
        if cmd.shape!=(3,7) or not np.isfinite(cmd).all() or np.abs(cmd).max()>1.00001:
            raise ValueError("Invalid request")
        row=dict(t=tick,pose=state[:,:7].round(5).tolist(),phase=[d.phase for d in drivers],
                 reverse_pickup=[bool(s.controller._clear_pickup) for s in env.slots],
                 fsm=[s.cycle_v2.phase.value for s in env.slots],cmd=cmd.round(4).tolist(),**measure(env))
        history.append(row)
        for i,active in enumerate(row["reverse_pickup"]):
            clear_ticks[i]+=int(active)
        if tick%10==0:
            print("A",index,tick,row["phase"],(state[:,:2]*8).round(2).tolist(),row["load"],row["shots"],row["goals"],flush=True)
        capture.save(tick,drivers,state,cmd if tick<230 else None)
        if tick==230:
            break
        obs,rewards,done,info=env.step(cmd)
        if info["unhealthy"] or done.any() or not np.isfinite(rewards).all():
            raise RuntimeError(overnight.rejected_step(seed,tick,rewards,done,info))
    final=measure(env)
    if cutoff["shots"]!=final["shots"] or any(sum(r["goals"])!=r["sensor"] for r in (cutoff,final)):
        raise RuntimeError("After-horn release or inconsistent score")
    result=dict(index=index,job=job,by20=cutoff,by23=final,wall=round(time.monotonic()-start,1),
                reverse_samples=clear_ticks,runner_hash=RUNNER_HASH,
                hash=digest)
    overnight.write_json(args.out/f"{tag}_trajectory.json",history)
    overnight.write_json(args.out/f"{tag}_auto.json",result)
    print("AUTO_RESULT",json.dumps(result),flush=True)


def run(args,env,progress):
    if args.seeds:
        for index,seed in enumerate(args.seeds,1):
            trial(args,env,index,dict(seed=seed,params=args.params),progress)
        return
    end=time.monotonic()+args.idle
    while time.monotonic()<end and not (args.out/"STOP").exists():
        progress()
        ready=sorted(f for f in args.out.glob("????_request.json")
                     if not f.with_name(f.name.replace("request","auto")).exists())
        if ready:
            path=ready[0]
            trial(args,env,int(path.name[:4]),json.loads(path.read_bytes()),progress)
            end=time.monotonic()+args.idle
        elif (args.out/"FINISH").exists():
            break
        else:
            time.sleep(.5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--idle",type=int,default=300)
    p.add_argument("--seeds",type=int,nargs="+",help="Run the default route once per seed in a new output directory")
    p.add_argument("--params",type=Path,help="Route options JSON for --seeds, also used by auto_plan")
    args=p.parse_args()
    if args.params and not args.seeds:
        p.error("--params requires --seeds")
    args.params=json.loads(args.params.read_bytes()) if args.params else {}
    if not isinstance(args.params,dict):
        p.error("--params must contain a JSON object")
    args.num_envs=3
    args.out=args.out.resolve()
    if args.out==args.reference.resolve() or (args.out/"team_config.json").exists():
        p.error("Keep AUTO separate from live training")
    if args.seeds and (args.out.exists() or args.out.with_name(args.out.name+"-audit").exists()):
        p.error("Use fresh output and audit directories for --seeds")
    args.out.mkdir(exist_ok=not args.seeds,parents=True)
    (args.out.with_name(args.out.name+"-audit")/"full_physics").mkdir(exist_ok=True,parents=True)
    for name in ("cycle_plan.json","match_repairs.json","USE_PHYSX_DISPATCHER"):
        if (args.reference/name).exists():
            shutil.copyfile(args.reference/name,args.out/name)
    check_commit(starting=True,assessment_fields=3)
    overnight.simulate(args,run,shared_field=True)


if __name__=="__main__":
    main()
