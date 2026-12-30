"""Run parallel physical re-drives. Persist every rigid body for later RTX views.

The recorded route determines the six trips. Small, smooth offsets explore
intake alignment. Only the final feeder can use manual button mode to aim
for a specific score. Hits always come from the stock custody ledger.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rl import drive_recorded_route as route, overnight, route_phases, shift_play, step_trace
from frc_rebuilt.rl.auxiliary_memory import check_commit


def environment(cfg):
    from frc_rebuilt.rl.vec_env import VecCompetitionEnv

    class OfficialReplays(VecCompetitionEnv):
        replay_seed = None

        def _varied_trench_layout(self, slot):
            return False

        def _reset_slot(self, slot):
            if self.replay_seed is not None:
                self.rng = np.random.default_rng([self.replay_seed,2])
            super()._reset_slot(slot)

    # This is a route follower. It consumes only proprioception, never pixels
    # or privileged FUEL positions. Render the five views from the body archive.
    cfg.cameras = cfg.surround_observation = cfg.spatial_only = False
    return OfficialReplays(cfg)


def ramp(t,a,b):
    f=max(0., min(1., (t-a)/6, (b-t)/6))
    return f*f*(3.-2.*f)


def waypoint(row, scale, sweep=None):
    """Offsets in field metres. The reference remains untouched."""
    t,phase,x,y = row[:4]
    if phase != "collect" or not scale:
        return row
    def blend(a,b):
        return ramp(t,a,b)
    dx = (-.20*blend(663,694) - .24*blend(876,921) + .21*blend(1138,1171))
    dy = (.10*blend(876,906) - .25*blend(955,987) - .17*blend(1138,1171)
          + .16*blend(1210,1243) - .24*blend(1241,1269))
    dx*=scale
    dy*=scale
    if sweep is not None:
        # The wall is often depleted on the fourth pass. Cross a little
        # higher, then leave space for the turn at the next ramp.
        if 950<=t<=987:
            dy=sweep*blend(950,982)
        if 1132<=t<=1171:
            dx=.22*blend(1136,1162)
            dy=-.34*blend(1136,1162)
    return [t,phase,x+dx,y+dy,*row[4:]]


def preaim(cmd, tick, pose, yaw, *, quick=False):
    """Begin the final turn as the rear wheels clear the last ramp."""
    if 1546 <= tick < 1560 and pose[1]*8 < -4.20:
        d = yaw - math.atan2(pose[2],pose[3])
        angle=math.atan2(math.sin(d),math.cos(d))
        turn=1.25*angle-.46*pose[6] if quick else .97*angle-.60*pose[6]
        cmd[2]=np.clip(turn,-1.,1.)
        if tick>=1555 and abs(angle)<.075:
            cmd[:3]=0.


class Volley:
    """A human-style press and release in the simulator's single-shot mode."""
    def __init__(self, target, coast=0):
        self.target = target
        self.first = None
        self.coast = coast
        self.pause = None

    def button(self, slot, cmd, goals, shots):
        if self.first is None:
            if cmd[5]<=0:
                return
            self.first = (goals, shots)
        # Budget using measured muzzle exits. This is only a prediction:
        # any missed launch must remain a miss on the physical scoreboard.
        needed = self.target-self.first[0]-(shots-self.first[1])
        if 0 < needed <= self.coast:
            # An already-fed ball can take 100 ms to cross the muzzle.
            # Release early, allow the queue to clear, then check the sensor.
            if self.pause is None:
                self.pause = slot.clock_s
            if slot.clock_s-self.pause < .19:
                cmd[5]=-1.
                return
        if needed > 0 and overnight.launch_allowed(slot):
            cmd[5]=1.
        else:
            cmd[5]=-1.


def trial(args,env,progress,directory,scales):
    n=len(scales)
    seed=args.rec["seed"]
    env.cfg.dump_on_press=True
    env.replay_seed=seed
    shift_play.configure(env,False)
    obs=env.reset_slots(range(n))
    for slot in env.slots:
        if (slot.router.sandbox or slot.cycle_v2_stats["fuel_layout"]!="official"
                or len(slot.controller.magazine)!=8 or not env.cfg.catch_lobs
                or slot.stage_d_episode_seed!=env.slots[0].stage_d_episode_seed):
            raise ValueError("Inconsistent physical staging")
        slot.router.strict_eligibility=True
        slot.router.rng.seed(int(slot.stage_d_episode_seed))
    directory.mkdir()
    full=directory.with_name(directory.name+"-audit")/"full_physics"
    full.mkdir(parents=True)
    trace=step_trace.start_trace(directory,env,seed)
    paths=[[] for _ in scales]
    motion=[[] for _ in scales]
    errors=[[] for _ in scales]
    sweeps=[(-.18,.0,.18,.25)[i%4] if args.wall else None for i in range(n)]
    triggers=[Volley(args.target, args.coast) for _ in scales]
    yaw=math.atan2(*args.motion[-1][:2])
    previous=None
    for tick,(row,measured) in enumerate(zip(args.reference,args.motion,strict=True)):
        if tick%10==0:
            progress()
            check_commit()
            if (args.out/"STOP").is_file():
                raise InterruptedError("Stop requested")
        phase=row[1]
        if tick==1560 and args.target is not None and not any(s.dumping for s in env.slots):
            env.cfg.dump_on_press=False
        cmds=[]
        drivers=[]
        for i,slot in enumerate(env.slots):
            c=slot.controller
            p=obs["proprio"][i]
            load=len(c.magazine)
            goals=int(slot.custody.fresh_score+slot.custody.recycled_score)
            shots=int(c.shots_fired)
            sensor=int(slot.router.scored["blue"])
            cmd,_,_=route.track(p,waypoint(row,scales[i],sweeps[i]),measured,
                                dumping=slot.dumping,loaded=bool(load))
            if args.target is not None and load and not slot.dumping:
                preaim(cmd,tick,p,yaw,quick=args.wall)
            if tick<1599:
                route_phases.sync(slot,phase,previous,cmd,tick)
                if not env.cfg.dump_on_press:
                    triggers[i].button(slot,cmd,goals,shots)
            if goals>min(sensor,shots) or cmd[6]>0 or (cmd[5]>0 and phase!="shoot"):
                raise ValueError("Invalid firing or score")
            x,y=p[:2].astype(float)*8
            errors[i].append(math.hypot(x-row[2],y-row[3]))
            paths[i].append([tick,phase,x,y,load,shots,goals,*cmd.tolist()])
            motion[i].append(p[2:7].tolist())
            drivers.append(SimpleNamespace(phase=phase,points=SimpleNamespace(
                load=load,shots=shots,goals=goals)))
            cmds.append(cmd)
        cmds=np.stack(cmds)
        if tick%50==0 or phase!=previous or tick>=1550 and tick%5==0 or tick==1599:
            print("TRIAL",directory.name,tick,phase,"load/shots/goals",
                  [p[-1][4:7] for p in paths],"err",[round(e[-1],2) for e in errors],flush=True)
        if tick==1599:
            step_trace.finish_trace(trace,tick,env.slots,drivers,obs["proprio"])
            break
        step_trace.record_step(trace,tick,env.slots,drivers,obs["proprio"],cmds)
        if trace is None or trace.frames is None:
            raise RuntimeError("Missing recording")
        previous=phase
        obs,legacy,done,info=env.step(cmds)
        if info["unhealthy"] or np.any(done) or not np.isfinite(legacy).all():
            raise RuntimeError(overnight.rejected_step(seed,tick,legacy,done,info))

    if trace.frames is None:
        raise RuntimeError("Incomplete body archive")
    episodes=[]
    for i,slot in enumerate(env.slots):
        err=np.array(errors[i])
        episodes.append(dict(slot=i,layout="official",scale=scales[i],sweep=sweeps[i],verified=paths[i][-1][6],
            shots=paths[i][-1][5],hub_count=int(slot.router.scored["blue"]),
            mean_m=float(err.mean()),p95_m=float(np.percentile(err,95)),
            within_25cm=float(np.mean(err<=.25)),max_m=float(err.max())))
    summary=dict(seed=seed,stage="match",ticks=1599,reference=args.source.stem,
                 original_goals=args.reference[-1][6],control="route",target=args.target,
                 final_mode="dump" if env.cfg.dump_on_press else "button",coast=args.coast,wall=args.wall,
                 archive=Path(trace.frames.filename).name)
    overnight.write_json(directory/"trace.json",dict(summary=summary,episodes=episodes,
                                                      paths=paths,motion=motion))
    overnight.write_json(directory/"result.json",dict(summary=summary,episodes=episodes))
    print("TRIAL_COMPLETE",directory.name,json.dumps(episodes),flush=True)
    return any(e["verified"]==e["hub_count"]==args.target for e in episodes)


def run(args,env,progress):
    r=args.rec
    if (args.physics_threads!=r["physics_threads"] or
            args.physx_dispatcher!=r["physx_dispatcher"] or args.contact_contract!=r["contact_contract"]):
        raise ValueError("Physics settings differ from source")
    for batch in range(args.batches):
        scales=[float(s) for s in np.roll(args.scales,batch)]
        if trial(args,env,progress,args.out/f"batch{batch:02d}",scales):
            break


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--scales",nargs="+",type=float,default=[0.,.55,1.,1.35])
    parser.add_argument("--batches",type=int,default=1)
    parser.add_argument("--wall",action="store_true",help="Try alternate wall approaches and a faster final turn")
    parser.add_argument("--coast",type=int,default=0,choices=(0,1,2),help="Allow for balls already in the throat")
    parser.add_argument("--target",type=int,help="Request button control for the final volley")
    args=parser.parse_args()
    check_commit(starting=True,assessment_fields=len(args.scales))
    route.prepare(args)
    if args.target is not None and args.target!=args.reference[-1][6]:
        raise ValueError("Target must be the recorded count")
    if args.source.stem!="0131_train" or args.reference[1560][1]!="shoot":
        raise ValueError("Steering offsets require the batch 131 route")
    args.num_envs=len(args.scales)
    overnight.simulate(args,run,route_factory=environment)
