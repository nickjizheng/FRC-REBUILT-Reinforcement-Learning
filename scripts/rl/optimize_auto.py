"""Unopposed three-robot AUTO search with held-out, sensor-verified promotion."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from statistics import mean, pstdev
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rl import compression_auto as experiment, team_night as night, team_opening
from frc_rebuilt.rl import alliance_opening_203 as auto, preload_opening, volley_release
from frc_rebuilt.rl.auto_plan import inspect_plan
from frc_rebuilt.compressed_shot import ShotProfile


def qualifies(rows):
    """One complete, fresh ten-seed confirmation. Never pool different routes."""
    return (len(rows)==10 and len({r["seed"] for r in rows})==10
            and all(r["verified"] and r["stage"]=="validation" and r["group"]==rows[0]["group"]
                    and r["params"]==rows[0]["params"] and min(r["gap"],r["field"])>=0.
                    for r in rows)
            and all(not r["params"].get("center_preload") or r.get("preload_shots",0)>0 for r in rows)
            and sum(r["score20"]>=200 for r in rows)>=8
            and sum(r["score20"] for r in rows)>=2000)


def baseline():
    return night.load(ROOT/"scripts/rl/routes/auto203.json")


CENTER = ("stage","line_yaw","line_start","line_end","sweep_speed","center_y",
          "center_limit","middle_unwind","middle_scoop","center_end","center_split")


def ranking(rows, which="all"):
    groups=defaultdict(list)
    for r in rows:
        if r["stage"]=="search":
            groups[r["group"]].append(r)
    def value(r):
        goals=r["robot"]
        score={"all":sum(goals),"wings":sum(goals[:2]),"center":goals[2]}[which]
        penalty=12 if min(r["gap"],r["field"])<0 else 0
        return score-penalty+(.15*sum(r["load"][:2]) if which!="center" else 0.)
    def merit(group):
        scores=[value(r) for r in group]
        return mean(scores)-.40*pstdev(scores)
    return sorted((g for g in groups.values() if len(g)>=2),key=merit,reverse=True)


def proposals(rows, generation):
    """Recombine the most reliable wing and center paths, then perturb bounded controls."""
    base=dict(baseline(),center_preload=True)
    slow=dict(base,inward_speed=1.12,stage=-1.65,sweep_speed=1.42,
              line_yaw=94,center_y=1.45,center_limit=1.68)
    packed=dict(slow,early_entry=True,scoop_speed=1.22,prespin=True,tilt_speed=.65)
    if not generation:
        deeper=dict(packed,center_y=1.65,center_limit=1.87,center_end=105,line_end=-.18,
                    middle_unwind=.62)
        return [packed,deeper,dict(packed,wing_unwind=-.30,scoop_speed=1.1),
                dict(deeper,wing_unwind=-.12,inward_speed=1.04,sweep_speed=1.59),
                dict(base,prespin=True,early_entry=True,stage=-1.65,center_end=103),
                dict(packed,outer=2.55,reach=.72,limit=.84,arc_speed=1.72,middle_unwind=.56),
                dict(deeper,bay_x=2.89,bay_depth=5.54),
                dict(packed,arc_speed=1.56,wing_scoop=245,wing_unwind=-.08)]
    rng=random.Random(810110+generation)
    wings=[g[0]["params"] for g in ranking(rows,"wings")[:4]] or [packed]
    centers=[g[0]["params"] for g in ranking(rows,"center")[:4]] or [slow]
    ranked=[g[0]["params"] for g in ranking(rows)[:4]] or [packed]
    choices=[dict(wings[0],**{k:centers[0][k] for k in CENTER})]
    limits={
        "inward_speed":(.90,1.55,1.4), "arc_speed":(1.18,2.13,2.),"scoop_speed":(.82,2.25,2.25),
        "guard":(1.08,1.31,1.2),"reach":(.52,1.02,.67),"inner":(1.62,1.96,1.78),
        "outer":(2.32,2.66,2.47),"end_angle":(137,177,152),"wing_scoop":(225,286,258),
        "wing_unwind":(-.42,.34,.16),"line_start":(-.18,.22,.10),"line_end":(-.4,.27,.01),
        "sweep_speed":(1.05,1.89,1.78),"stage":(-2.15,-1.48,-2.11),
        "center_y":(1.17,1.92,1.31),"line_yaw":(84,102,90),"middle_unwind":(.16,.77,.32),
        "bay_x":(2.58,2.91,2.77),"bay_depth":(5.23,5.65,5.52),"center_end":(96,108,100)}
    for i in range(14):
        q=dict(rng.choice(ranked if i%2 else wings))
        if not i%2:
            partner=rng.choice(centers)
            q.update({k:partner[k] for k in CENTER})
        for k in rng.sample(list(limits),rng.randint(3,7)):
            low,high,default=limits[k]
            v=rng.gauss(q.get(k,default), (high-low)*(.22 if i%3 else .40))
            q[k]=round(min(high,max(low,v)),3)
        if i%3==0:
            q.update(prespin=bool(rng.randrange(2)),tilt_speed=rng.choice([0,.41,.71,1.02]),
                     early_entry=True)
        q.update(center_limit=round(q["center_y"]+.21,3),limit=round(q["reach"]+.11,3))
        choices.append(q)
    return choices


def signatures():
    sources=[Path(auto.__file__), Path(volley_release.__file__),Path(team_opening.__file__),
             ROOT/"src/frc_rebuilt/competition_robot.py",ROOT/"src/frc_rebuilt/rollers.py",
             Path(auto.legacy.__file__),Path(preload_opening.__file__),Path(__file__)]
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in sources}


def promote(lab, rows, signature):
    if not qualifies(rows) or signature!=signatures():
        raise ValueError("Unqualified result or controller changed")
    params=rows[0]["params"]
    tickets={}
    for name in ("main","credit"):
        run=lab.parent/name
        index=night.checkpoint(run)
        if name!=night.load(lab.parent/"auto_slot.json")["branch"] or (index-3)%8:
            index=night.boundary(index)
        original=team_opening.profile_for(run,index-1)
        if (run/"team_opening_203.json").exists() or (run/"STOP").exists():
            raise ValueError("Training settings changed during study")
        path=run/"validated_auto.json"
        night.publish(path,params)
        ticket=team_opening.upgrade_profile(original,index,tuned=path)
        if ticket["controller_sha256"]!=signature[Path(auto.__file__).name]:
            raise ValueError("Opening changed")
        if params.get("center_preload") and ticket.get("preload_sha256")!=signature[Path(preload_opening.__file__).name]:
            raise ValueError("Preload routine changed")
        team_opening.preflight(dict(ticket,params=params))
        tickets[name]=ticket
    night.publish(lab/"qualified.json",dict(rows=rows,tickets=tickets,source=signature))
    for name,ticket in tickets.items():
        run=lab.parent/name
        night.publish(run/"team_opening_203.json",ticket)
        if team_opening.profile_for(run,ticket["first_index"])["params"]!=params:
            raise RuntimeError("Deployment verification failed")
    return tickets

def report(lab, folder, rows):
    night.publish(folder/"results.json",rows)
    ranked=ranking(rows)
    text=["# Live AUTO search","",
          "Three robots on the unopposed official FUEL layout. Only sensor goals by 20 seconds count. "
          "A route needs eight scores of at least 200 in ten new trials, an average of 200 or more "
          "and nonnegative clearance estimates throughout validation.","",
          f"Current batch folder is {folder.name}. Completed {len(rows)} full trials.",""]
    if rows:
        top=max(rows,key=lambda r:r["score20"])
        text.append(f"Highest individual score is {top['score20']} in trial {top['index']}.")
    if ranked:
        leader=ranked[0]
        text.append(f"Leading search group is {leader[0]['group']} with scores "
                    +", ".join(str(r["score20"]) for r in leader)+".")
    text.extend(["","| Trial | Stage | Group | Seed | Goals | Shots | Right / left / center | Wing load at horn |",
                 "|---:|---|---:|---:|---:|---:|---|---|"])
    for r in reversed(rows):
        text.append(f"| {r['index']} | {r['stage']} | {r['group']} | {r['seed']} | {r['score20']} | "
                    f"{r['shots']} | {' / '.join(map(str,r['robot']))} | {r['load'][:2]} |")
    night.write_text(lab/"results.md","\n".join(text)+"\n")


def study(args,env,progress):
    lab=args.out.parent
    ref=night.load(lab.parent/"main/0107_result.json")
    motor=ref["sender"]["profile"]
    signature=signatures()
    if (args.contact_contract!=ref["contact_contract"] or not env.shared_field
            or len(env.cameras)!=12 or env.fuel_per_env!=504 or not env.cfg.press_foam
            or env.cfg.large_hopper or args.physx_dispatcher!=(args.out/"USE_PHYSX_DISPATCHER").is_file()):
        raise ValueError("Wrong settings for AUTO verification")
    foam=env.stage.GetPrimAtPath("/World/envs/env_0/PhysicsMaterials/FuelFoam")
    for field,key in [("Stiffness","foam_n_per_m"),("Damping","foam_damping")]:
        if (key in args.contact_contract and
                foam.GetAttribute("physxMaterial:compliantContact"+field).Get()!=args.contact_contract[key]):
            raise ValueError("Incorrect contact settings")
    night.publish(args.out/"sources.json",signature)
    rows=[]
    report(lab,args.out,rows)

    def stop():
        return (time.time()>=args.until or shutil.disk_usage(lab).free<14*1024**3
                or any((d/"STOP").exists() for d in (lab,lab.parent,args.out,lab.parent/"main")))

    def run(params,group,stage,seed):
        index=len(rows)+1
        if signature!=signatures():
            raise RuntimeError("Code changed during AUTO search")
        for slot in env.slots:
            c=slot.controller
            if c.large_hopper or c.score_roller_scale!=1.:
                raise ValueError("Unexpected robot configuration")
            c.compressed_shot=ShotProfile(**motor)

        def check():
            progress()
            if any(asdict(s.controller.compressed_shot)!=motor for s in env.slots):
                raise ValueError("Shooter changed within trial")

        job=dict(seed=seed,params=params,profile=motor,route=f"group_{group}",
                 contact_contract=args.contact_contract)
        routine=preload_opening if params.get("center_preload") else auto
        experiment.test_alliance_opening.trial(args,env,index,job,check,controller=routine)
        proof=experiment.verify_alliance_opening.verify(args.out,index)
        if (not proof["planned"] or proof["controller"]!=signature[Path(routine.__file__).name]
                or proof["params"]!=params or proof["seed"]!=seed):
            raise ValueError("Wrong source or parameters")
        night.publish(args.out/f"{index:04}_proof.json",proof)
        row=dict(index=index,seed=seed,group=group,stage=stage,verified=True,params=params,
                 robot=proof["robot"],score20=proof["score20"],score23=proof["score23"],
                 shots=proof["sent"],load=[r["at20"] for r in proof["route"]],
                 gap=proof["clearance"]["gap_m"],field=min(proof["field_gap_m"].values()))
        if params.get("center_preload"):
            trace=night.load(args.out/f"{index:04}_trajectory.json")
            row["preload_shots"]=trace[30]["shots"][2]
            row["preload_goals"]=trace[60]["goals"][2]
        rows.append(row)
        print("VERIFIED",index,stage,group,row["score20"],row["robot"],row["shots"],flush=True)
        report(lab,args.out,rows)
        return row

    group=0
    tested=set()
    offset=args.attempt*100000
    for generation in range(40):
        count=0
        for params in proposals(rows,generation):
            if stop():
                return
            progress()
            routine=preload_opening if params.get("center_preload") else auto
            if not inspect_plan(params,routine=routine)["passed"]:
                print("REJECTED PATH",params,flush=True)
                continue
            group+=1
            for k in range(2):
                if stop():
                    return
                run(params,group,"search",offset+21000+generation*2+k)
            count+=1
            leaders=[g for g in ranking(rows)
                     if json.dumps(g[0]["params"],sort_keys=True) not in tested
                     and min(min(r["field"],r["gap"]) for r in g)>=0]
            if not leaders:
                if count>=8:
                    break
                continue
            leader=leaders[0]
            identity=json.dumps(leader[0]["params"],sort_keys=True)
            # A promising pair earns fresh validation, never credit toward the ten.
            if mean(r["score20"] for r in leader)>=197:
                tested.add(identity)
                validation=[]
                print("CONFIRM",leader[0]["group"],flush=True)
                for j in range(10):
                    if stop():
                        return
                    validation.append(run(leader[0]["params"],leader[0]["group"],
                                          "validation",offset+41000+group*10+j))
                if qualifies(validation) and not stop():
                    tickets=promote(lab,validation,signature)
                    print("PROMOTED",tickets,flush=True)
                    night.publish(lab/"complete.json",dict(status="qualified",tickets=tickets))
                    return
            if count>=8:
                break
    night.publish(lab/"complete.json",dict(status="no qualification",trials=len(rows)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--until",type=float,required=True)
    opt=p.parse_args()
    lab=opt.out.resolve()
    if (lab.name!="auto_consistency" or (lab/"complete.json").exists()
            or (lab/"qualified.json").exists() or time.time()>=opt.until):
        raise RuntimeError("Expected a reserved search slot")
    ref=night.load(lab.parent/"main/0107_result.json")
    attempt=1+len(list(lab.glob("batch_??")))
    args=SimpleNamespace(out=lab/f"batch_{attempt:02}",reference=experiment.REFERENCE,
                         version="v15",profiles=[ref["sender"]["profile"]],seeds=[],
                         attempt=attempt,until=opt.until)
    experiment.check_commit(starting=True,assessment_fields=3)
    experiment.prepare(args)
    experiment.overnight.simulate(args,study,shared_field=True)
    if not (lab/"complete.json").exists() and time.time()>=opt.until:
        night.publish(lab/"complete.json",dict(status="deadline",folder=str(args.out)))


if __name__=="__main__":
    main()
