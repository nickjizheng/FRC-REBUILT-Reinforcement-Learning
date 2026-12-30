"""Record a frozen, two-field diagnostic match without creating a learner or optimizer."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))
from scripts.rl import match_manifest as manifest


def compare_return(model,actor,slot,sample,field):
    """Same instant, same sensor inputs, no sampling. Also isolate the head change."""
    import torch
    from frc_rebuilt.rl.unified_ppo import _precision
    with torch.no_grad():
        x=torch.stack([sample.state,sample.state])
        x[0,0]=float(field.trip is not None)
        x[0,9:12]=0.
        x[0,15]=field.last_retry/4.
        if getattr(actor,"unified",False):
            with _precision(actor.device):
                _,v=model.distribution(x.to(actor.device),"return",
                    actor.shared[slot:slot+1].expand(2,-1),actor.drive[slot:slot+1].expand(2,-1))
        else:
            _,v=model.distribution(x,"return")
        a,b=v.detach().cpu().tolist()
    return dict(other_value=a, other_value_same_vector=b)


class ObservationTape:
    def __init__(self,model,actor,slots=2,motion=None,end_epoch=float('inf')):
        self.model=model
        self.actor=actor
        self.history=[[] for _ in range(slots)]
        self.motion=motion
        self.end_epoch=end_epoch

    def record(self,tick,fields,proprio):
        for i,field in enumerate(fields):
            tape=field.tape
            public=proprio[i].copy()
            public[27:29]=0
            # Multiple actions can share a tick. Closed rows retain the same
            # Sample objects as the final trajectory. No reward is assigned here.
            hist=self.history[i]
            for index in range(len(hist),len(tape.rows)+int(tape.last is not None)):
                sample=tape.rows[index][0] if index<len(tape.rows) else tape.last
                if getattr(sample,"tick",tick)!=tick or getattr(sample,"slot",i)!=i:
                    raise ValueError("Delayed or misrouted sample")
                rec=dict(tick=tick,phase=field.phase,kind=sample.kind,value=sample.value.item(),
                         logp=sample.logp.item(),action=sample.raw.tolist(),
                         state=sample.state[:32].tolist(),public=public.tolist())
                if len(sample.state)>32:
                    rec['extra_state']=sample.state[32:].tolist()
                if sample.kind=="escape":
                    rec.update(compare_return(self.model,self.actor,i,sample,field))
                hist.append((sample,rec))

    def before(self,tick,slots,fields,proprio,commands):
        if time.time()>=self.end_epoch:
            raise TimeoutError("Diagnostic time budget ended")
        self.record(tick,fields,proprio)
        self.motion.before(tick,slots,fields,proprio,commands)

    def after(self,tick,slots,proprio):
        self.motion.after(tick,slots,proprio)
        if getattr(self,"debug_dir",None) is not None and tick in (49,399,799,1199):
            # Fault diagnosis only. Never feed a partial episode to the critic.
            summary=self.motion.save(self.debug_dir/f"partial_{tick+1}.npz")
            manifest.write_json(self.debug_dir/f"partial_{tick+1}.json",
                                dict(complete=False,diagnostic_only=True,motion_summary=summary))
            print("TRIP_TICK PHYSICAL_READBACK",tick+1,[(f["wheel_ticks"],f["target_ticks"],
                f["wheel_pose_ticks"],f["fuel_ticks"]) for f in summary["fields"]],flush=True)

    def finish(self,slot,field):
        result=[]
        for (original,rec),(sample,reward,dt) in zip(self.history[slot],field.rows,strict=True):
            if sample is not original:
                raise ValueError("Mismatched reward trace")
            result.append(dict(**rec,reward=float(reward),dt=int(dt)))
        return result


def actor_for(model,explore,turn_recovery=False):
    from frc_rebuilt.rl import unified_ppo, score_ppo
    from frc_rebuilt.rl.cycle_pace import COLLECTION
    if hasattr(model,'legacy'):
        class FrozenActor(unified_ppo.MatchActor):
            # No gradient replay is needed for these observations. Sample the
            # same actions as the live actor while retaining only one memory.
            def observe(self,frames,pose,tick):
                sample=self.explore
                self.explore=False
                try:
                    return super().observe(frames,pose,tick)
                finally:
                    self.explore=sample
        actor=FrozenActor(model,explore)
    else:
        model.learned_return=True
        model.use_pickup_value=True
        model.use_collection=True
        def actor(x,k,*,surround=None):
            return score_ppo.decide(model,x,k,explore=explore,surround=surround)
    actor.pace=COLLECTION
    actor.strategy=getattr(model, "strategy", None) is not None
    actor.anticipate=bool(getattr(getattr(model, "strategy", None), "anticipate", False))
    actor.piles=getattr(model,"pile",None) is not None
    actor.navigation=getattr(model,"navigation",None) is not None
    actor.reward_capacity=None   # baseline scoring for diagnostic comparisons
    actor.turn_recovery=turn_recovery
    actor.log_piles=False
    return actor


def run(args,env,progress):
    import torch
    from scripts.rl import overnight,unified_trial,train_recovery
    from scripts.rl.match_motion_audit import MatchMotionAudit
    from frc_rebuilt.rl.score_ppo import _collection_targets,_motion_credit
    if not args.physx_dispatcher or args.physics_threads!=4:
        raise ValueError("Unexpected physics scheduling")
    job=args.task
    src=Path(args.config['source_run'])/(job["source"]+'.pt')
    manifest.check_digest(src,job['sha256'])
    for name,path in args.config["dependencies"].items():
        manifest.check_digest(Path(path),manifest.DEPENDENCIES[name])
        setattr(args,name,Path(path))
    torch.set_num_threads(3)
    ck=torch.load(src,map_location='cpu',weights_only=True)
    collector,navigator,origin=train_recovery.load_drivers(args)
    if any(ck['origin'][k]!=origin[k] for k in ('contract','steps','return_update')):
        raise ValueError("Incompatible sensors, robot, template or controller")
    if (ck["history"][-1]["label"]!=job['source']
            or ck["origin"]["contract"]["template"]!=args.config["template"]):
        raise ValueError("Unverified policy source")
    collector.to('cuda')
    model=unified_trial.inference(ck["policy"],device="cuda")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Non-frozen diagnostic model")
    actor=actor_for(model,job['action_mode']=='sample',bool(ck['history'][-1].get('turn_recovery')))
    actor.sweep_exit=bool(ck['history'][-1].get('sweep_exit'))
    observer=ObservationTape(model,actor,motion=MatchMotionAudit(),end_epoch=args.end_epoch)
    observer.debug_dir=args.attempt_out
    torch.manual_seed(job['action_seed'])
    print('DIAGNOSTIC_START',json.dumps(job),flush=True)
    try:
        with torch.no_grad():
            fields,stats=overnight.batch(env,collector,navigator,actor,job["seed"],False,3,
                                         args.out,progress=progress,observer=observer)
    except Exception:
        # Only on a failed batch. No Kit calls and no publication to results.
        # Preserve the original fault even if the diagnostic disk write fails.
        try:
            count=observer.motion.save_fault_tail(args.attempt_out/'fault_tail.npz')
            print("FAULT_TAIL_COMPLETED_TICKS",count,flush=True)
        except Exception as save_error:
            print("FAULT_TAIL_UNAVAILABLE",repr(save_error),flush=True)
        raise
    episodes=[]
    for slot,f in enumerate(fields):
        episodes.append(dict(**f.result,path=f.path,motion=f.motion,decisions=observer.finish(slot,f)))
    # Reproduce exactly the baseline GAE input and advantage normalization,
    # without stepping Adam or updating any trainable parameters.
    pooled=[(s,r,t,i==len(f.rows)-1) for f in fields for i,(s,r,t) in enumerate(f.rows)]
    samples,rewards,ticks,term=zip(*pooled)
    raw,_=_collection_targets(torch.tensor(rewards,dtype=torch.float32)/100.,
                              torch.stack([s.value for s in samples]),ticks,term,
                              [s.kind for s in samples])
    std=raw.std(unbiased=False)
    adv=(raw-raw.mean())/std if std>1.e-6 else raw/raw.abs().mean().clamp_min(1.)
    diagnostic=_motion_credit([f.rows for f in fields],raw,adv)
    history=dict(**job,episodes=episodes,stats=stats,motion_credit=diagnostic,training=False,
                 version=1,attempt=args.attempt,contract=origin["contract"])
    manifest.verify_result(history,job)
    if any(not torch.equal(p.detach().cpu(),ck['policy'][k]) for k,p in model.state_dict().items()):
        raise RuntimeError("Diagnostic policy changed")
    history["motion_summary"]=observer.motion.save(args.attempt_out/'motion.npz')
    manifest.write_json(args.attempt_out/'pair.json',history)
    print("DIAGNOSTIC_SAVED",job["label"],stats['verified'],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--attempt',required=True,type=int)
    p.add_argument('--task',required=True)
    args=p.parse_args()
    args.out=args.out.resolve()
    args.config=json.loads((args.out/'manifest.json').read_text())
    args.end_epoch=args.config['end_epoch']
    args.num_envs=2
    args.attempt_out=args.out/'attempts'/f"{args.attempt:03d}"
    if args.attempt_out.exists():
        raise FileExistsError(args.attempt_out)
    if time.time()>=args.end_epoch or (args.out/'STOP').exists():
        raise InterruptedError("Stop requested")
    args.attempt_out.mkdir(parents=True)
    from scripts.rl import overnight
    if args.task in ('probe','probe_v7'):
        from scripts.rl.drive_probe import run as probe_run
        args.probe_out=args.attempt_out
        args.probe_v7=args.task=='probe_v7'
        if args.probe_v7:
            # This process terminates after this single isolated fixture set.
            # Neither the environment factory nor the policy manifests change on disk.
            from scripts.rl import train_spatial
            from scripts.rl.drive_probe import V7
            alternate=ROOT/'assets/rl/env_template_contact_v7.usd'
            manifest.check_digest(alternate,V7)
            train_spatial.TEMPLATE=alternate
        return overnight.simulate(args,probe_run)
    args.task=next(t for t in args.config['tasks'] if t['label']==args.task)
    overnight.simulate(args,run)


if __name__=='__main__':
    main()
