"""Block-latched experiments and recovery from verified, independent PPO evaluations."""
from __future__ import annotations

import hashlib
import json
import math
from statistics import mean, median

from .team_push import _stats, _write_json


def read(path):
    return json.loads(path.read_bytes())


def summary(out, first):
    info = _stats(out, first)
    rows = [read(out / f"{i:04}_result.json") for i in range(first, first+8)]
    flags = rows[0].get("night_trial")
    for row in rows:
        if (row.get("night_trial") != flags or row["index"] < first
                or row["contact_contract"]["template"] != "v15"
                or row["teleop_ticks"] != 1399):
            raise ValueError("Mixed or incomplete trial")
    end = first+7
    if not (out / f"{end:04}_team.pt").exists():
        raise ValueError("Missing evaluation checkpoint")
    info.update(variant=(flags or {}).get('variant','baseline'), end=end,
                low=min(r['teleop_score'] for r in rows),
                eval_total=mean(r['team_score'] for r in rows[-2:]),
                eval_floor=min(r['teleop_score'] for r in rows[-2:]),
                eval_traffic=max(r['tempo_metrics']['close_slow_robot_s'] for r in rows[-2:]),
                eval_recovery=max(sum(r['recovery_ticks'])/10 for r in rows[-2:]),
                tail=mean(r['tempo_metrics']['last_30'] for r in rows),
                weakest=median(min(r['verified']) for r in rows),
                speed=(flags or {}).get('speed',0), circle=(flags or {}).get('circle',0),
                home=(flags or {}).get('home',False))
    # Score both average and typical play. Two greedy evaluations do not dominate.
    info['rank']=round(.40*info['train']+.25*info['evaluation']+.20*info['typical']
                       +.15*(info['score']-180)-.20*info['recovery']-.30*info['blocked'],2)
    return info


def compare(row, ref):
    gain=row['train']-ref['train']
    valid=row['evaluation']-ref['evaluation']
    total=row['score']-ref['score']
    busy=row['recovery']-ref['recovery']
    close=row['blocked']-ref['blocked']
    if (gain < -20 or valid < -35 or total < -20 or busy > 10 or close > 5
            or row['loaded'] > 15 or row['low'] < 200):
        return "regression"
    if (gain>=8 and valid>=0 and total>=0 and row['typical']>=ref['typical']-5
            and busy<=4 and close<=2):
        return "improved"
    return "flat"


def decide(history, lane):
    first=history[0]
    champion=first
    winners=[]
    for row in history[1:]:
        outcome=compare(row,champion)
        if outcome=="improved":
            winners.append(row)
            champion=row
    last=history[-1]
    result=compare(last,first) if len(history)==1 else compare(last, max(
        (r for r in [first]+winners if r['first']<last['first']),key=lambda r:r['first']))
    # Stage 2 is the tested 3.21 m/s peak. Speed increments and curve guidance
    # are tested separately before allowing combinations with promoted changes.
    recipes={
        "speed1":(2,1,0,False), "speed2":(2,2,0,False),
        "arc1":(2,0,1,False), "arc2":(2,0,2,False),
        "home":(2,0,0,True), "base":(2,0,0,False),
        "arc_original":(0,0,1,False), "home_original":(0,0,0,True),
        "original":(0,0,0,False)}
    orders={
        "sprint": ["speed1","arc1","home","original"],
        "local159":["arc_original","base","home_original","speed1","arc1"],
        "extra":["arc1","speed1","home","original"],
        "plus":["home_original","base","arc_original","speed1","arc1"]}
    queue=orders[lane]
    seen={r['variant'] for r in history}
    if last["variant"]=="speed1" and result=="improved":
        name="speed2"
    elif last["variant"] in ("arc1","arc_original") and result=="improved" and last['stage']==2:
        name="arc2"
    elif result=="regression" and last["variant"]!="recover":
        name="recover"
    else:
        name=next((n for n in queue if n not in seen), "consolidate")
    reset=result=="regression" or (len(history)>2 and result=="flat"
                and last['rank'] < champion['rank']-7)
    # Repeated failed blocks can keep restarting Adam from the same moments
    # at the same step size. Try one smaller step size with that exact parent
    # and its drive settings before spending another block on steering changes.
    since_best = [r for r in history if r["first"] > champion["first"]]
    if (len(since_best) >= 3 and reset
            and not any(r["variant"] in ("refine","refine_hold") for r in since_best)
            and champion["variant"] not in ("refine","refine_hold")
            and sum(compare(r,champion) == "regression" for r in since_best) >= 2):
        name = "refine"
    elif result == "improved" and last["variant"] == "refine":
        # Validate a gain for a second block before trying another variant.
        name = "refine_hold"
    if name in recipes:
        stage,speed,circle,home=recipes[name]
    else:
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    # Only mix demonstrated gains. If all variants plateau, alternate the
    # best settings with a lower-learning-rate restart from the best weights.
    if name=="consolidate":
        if len(history)%2==0 and len(winners)>=2:
            best_speed=max((w['speed'] for w in winners),default=0)
            best_arc=max((w['circle'] for w in winners),default=0)
            if best_speed and best_arc:
                stage,speed,circle=2,best_speed,best_arc
                name="combined"
        elif len(history)%2==0:
            name="refine"
            reset=True
    # In one lane, use a scheduled rollback to test an exceptional pair of
    # frozen evaluations from the previous block. Never promote on eval alone.
    parent=champion
    if (lane=="local159" and last["end"]>=234 and reset and result!="improved"
            and "return_reset" not in seen and not any(champion[k] for k in ("speed","circle","home"))):
        # Use a single scheduled rollback for the isolated loaded BUMP trial.
        name="return_reset"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="local159" and last["variant"]=="return_reset" and result!="improved"
          and "wall_sweep" not in seen and not any(champion[k] for k in ("speed","circle","home"))):
        name="wall_sweep"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="plus" and last["variant"]=="recover" and result=="regression"
            and "hub_edge" not in seen and not any(champion[k] for k in ("speed","circle","home"))):
        # Test the far HUB escape with the usual recovery parent. Retain the
        # queued steering trial for a separate block.
        name="hub_edge"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="plus" and last["variant"]=="hub_edge" and result!="improved"
            and "oncoming" not in seen and not any(champion[k] for k in ("speed","circle","home"))):
        # Isolate the effect of an occupied return lane on the learned exit option.
        name="oncoming"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="plus" and last["end"]>=226 and last["variant"]=="oncoming"
          and result!="improved" and "leave_probe" not in seen
          and not any(champion[k] for k in ("speed","circle","home"))):
        # With a leave offer every 0.5 s, even small departure probabilities
        # compound over a collection. Test the sampling change in isolation.
        name="leave_probe"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="sprint" and last["end"]>=226 and result!="improved"
          and last["variant"]=="recover" and "lip16" not in seen
          and not any(champion[k] for k in ("speed","circle","home"))):
        # Several collectors wedged at the opposite trench with 21-24 aboard.
        # Lower the brake threshold for one block on the reference drive settings.
        name="lip16"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif lane=="extra" and last["variant"]=="eval_probe":
        reset=result!="improved"
        name="recover" if reset else "refine_hold"
        stage,speed,circle,home=(champion[k] for k in ('stage','speed','circle','home'))
    elif (lane=="extra" and reset and result!="improved" and "eval_probe" not in seen
          and len(since_best)>=2):
        candidate=history[-2]
        if (compare(candidate,champion)=="flat"
                and candidate["evaluation"]>=max(480,champion["evaluation"]+30)
                and candidate.get("eval_floor",0)>=450
                and candidate.get("eval_traffic",math.inf)<=4
                and candidate.get("eval_recovery",math.inf)<=35):
            parent=candidate
            name="eval_probe"
            stage,speed,circle,home=(parent[k] for k in ('stage','speed','circle','home'))
    # A lower-rate restart can lose progress even when the immediately
    # preceding policy stopped just short of promotion. Require evidence
    # from both training and evaluation before trying that policy again.
    if (lane=="extra" and reset and last["variant"]=="refine"
            and result=="regression" and len(history)>1):
        prior=history[-2]
        if (prior["end"]!=champion["end"] and prior["stage"]==2
                and not any(prior[k] for k in ("speed","circle","home"))
                and prior["train"]>=max(420,last["train"]+25)
                and prior.get("eval_total",0)>=625 and prior.get("eval_floor",0)>=380
                and prior["low"]>=320 and prior["loaded"]<=12 and prior["blocked"]<=10):
            name="refine_prior"
            parent=prior
            stage,speed,circle,home=2,0,0,False
    return dict(stage=stage,speed=speed,circle=circle,home=home,variant=name,
                restore=parent['end'] if reset and parent['end']!=last['end'] else None,
                lr=.00015 if name in ('refine','refine_hold','eval_probe','refine_prior') else .0003,
                verdict=result,reference=champion["end"])


def keep_sprint(row):
    """Retain a competing family only with productive PPO and reliable evaluations."""
    return (row["train"]>=410 and row["eval_total"]>=630 and row["eval_floor"]>=390
            and row["loaded"]<=15 and row["low"]>=200)


def fork_plan(seed, history):
    # Only the seed and completed blocks of this lineage may be selected.
    # A record pair (727/666) is too small to impose as a permanent floor.
    champion=dict(seed, evaluation=min(seed["evaluation"],450.))
    result="new_seed"
    for row in history:
        result=compare(row,champion)
        if result=="improved":
            champion=row
    reset=not history or result=="regression"
    plan=dict(variant="credit"+str(seed["end"]),credit_parent=seed["end"],
              stage=seed["stage"],speed=0,circle=0,home=False,lr=.00015,
              verdict=result,reference=champion["end"],
              restore=champion["end"] if reset else None)
    if reset and champion["end"]==seed["end"]:
        plan["restore_lane"]="extra"
    return plan


def _fork(out,first):
    marker=out/"credit_fork.json"
    # Do not change the running block's provenance when scheduling a new seed.
    if out.name=="plus":
        scheduled=out/("credit_fork_0251.json" if first>=251 else "credit_fork_0235.json")
        if scheduled.is_file():
            marker=scheduled
    if not marker.is_file():
        return None
    info=read(marker)
    allowed = {("plus",235,202), ("sprint",235,218), ("local159",251,234), ("plus",251,242)}
    if (info.get("version")!=1
            or (out.name,info.get("first"),info.get("checkpoint")) not in allowed
            or (marker.name!="credit_fork.json" and marker.name!=f"credit_fork_{info['first']:04}.json")
            or len(info.get("sha256",""))!=64):
        raise ValueError("Invalid Credit continuation")
    return info if first>=info["first"] else None


def _choose(out,first,hist,fork):
    if not fork:
        return decide(hist,out.name)
    start=fork["first"]
    if out.name in ("sprint","local159"):
        # Latch this decision even if a subsequent group performs differently.
        stay=(keep_sprint(hist[-1]) if first==start
              else not read(out/f"night_trial_{start:04}.json").get("credit_parent"))
        if stay:
            return decide(hist,out.name)
    seed=summary(out.parent/"extra",fork["checkpoint"]-7)
    return fork_plan(seed,[r for r in hist if r["first"]>=start])


def config_for(out,index):
    first=index-(index-3)%8
    cfg=out/'night_plan.json'
    if not cfg.is_file():
        return None
    c=read(cfg)
    if c['version']!=1 or c['lane']!=out.name or (c['first']-3)%8:
        raise ValueError("Incompatible study")
    if first<c['first']:
        return None
    fork=_fork(out,first)
    marker=out/f'night_trial_{first:04}.json'
    if not marker.exists():
        if index!=first:
            raise ValueError('No trial recorded for this restart')
        hist=[summary(out,i) for i in range(c['first']-8,first,8)]
        plan=_choose(out,first,hist,fork)
        if c.get('earlier') and first==c['first']:
            # Honor the pre-existing Sprint rollback rules on the first switch.
            prev=_stats(out,first-16)
            verdict=compare(hist[0],prev)
            if verdict=='regression':
                plan.update(variant='original',stage=0,speed=0,circle=0,home=False,verdict=verdict,restore=first-9)
        plan.update(first=first,lip=True,version=1)
        _write_json(out/f'night_review_{first:04}.json',dict(plan=plan,history=hist))
        _write_json(marker,plan)
    plan=read(marker)
    if plan.get("credit_parent") is not None:
        if not fork or plan["credit_parent"]!=fork["checkpoint"]:
            raise ValueError("Invalid Credit parent")
        external=plan.get("restore_lane")
        if ((external is not None and (external!="extra" or plan["restore"]!=fork["checkpoint"]))
                or (external is None and plan["restore"] is not None and plan["restore"]<fork["first"])
                or (first==fork["first"] and external!="extra")):
            raise ValueError("Invalid Credit restore")
    elif plan.get("restore_lane") is not None or (fork and out.name=="plus"):
        raise ValueError("Unexpected policy lineage")
    if (plan['first']!=first or plan['version']!=1 or plan['stage'] not in (0,1,2)
            or plan['speed'] not in (0,1,2) or plan['circle'] not in (0,1,2)
            or (plan['speed'] and plan['stage']!=2)
            or plan['lr'] not in (.00015,.0003)
            or (plan['restore'] is not None and not 0 < plan['restore'] < first)):
        raise ValueError('Invalid driving experiment')
    push=out/f'team_push_{first:04}.json'
    mode=dict(version=1,first_index=first,stage=plan['stage'])
    if not push.exists() and index==first:
        _write_json(out/f'motion_decision_{first:04}.json',dict(**mode,reason=plan["variant"]))
        _write_json(push, mode)
    if read(push)!=mode:
        raise ValueError('Experiment conflicts with a latched stage')
    if index!=first and read(out/f"{index-1:04}_result.json").get('night_trial')!=plan:
        raise ValueError('Trial changed between games')
    return plan


def begin(args,index,team,opt):
    """Restore all Adam moments with the policy. Keep the new episode number and seed."""
    cfg=config_for(args.out,index)
    if cfg is None or index!=cfg['first']:
        return cfg
    if cfg['restore'] is not None:
        import torch
        i=cfg['restore']
        source=args.out
        external=cfg.get("restore_lane")=="extra"
        if external:
            source=args.out.parent/"extra"
        path=source/f'{i:04}_team.pt'
        if external and hashlib.sha256(path.read_bytes()).hexdigest()!=_fork(args.out,index)["sha256"]:
            raise ValueError("Unexpected Credit checkpoint hash")
        ck=torch.load(path,map_location='cpu',weights_only=True)
        contract=dict(ck['contract'])
        if external:
            # Each worker keeps its own random stream. All other contract
            # properties and the source checkpoint contents must agree.
            if "seed" not in contract or "seed" not in args.contract:
                raise ValueError("Missing continuation seed")
            contract["seed"]=args.contract["seed"]
        if (contract!=args.contract or ck['next']!=i+1 or ck['result']['explore']
                or json.loads(json.dumps(ck['result']))!=read(source/f'{i:04}_result.json')):
            raise ValueError('Cannot restore an unverified policy')
        team.load_state_dict(ck['policy'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        if external and args.out.name=="plus" and index==251 and i==242:
            # The archive writer follows the current pointer. Publish it only
            # after validating both the parent and the optimizer state.
            current=args.out/"credit_fork.json"
            old=args.out/"credit_fork_0235.json"
            if not old.exists():
                _write_json(old,read(current))
            _write_json(current,_fork(args.out,index))
    for group in opt.param_groups:
        group['lr']=cfg['lr']
    print("NIGHT_TRIAL",json.dumps(cfg),flush=True)
    return cfg
