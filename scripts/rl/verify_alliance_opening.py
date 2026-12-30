"""Check the 20-second AUTO attributions against independent recorded HUB triggers."""
from pathlib import Path
import argparse
from collections import Counter
import hashlib
import json
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
from frc_rebuilt.rl.auto_clearance import clearance
from frc_rebuilt.rl.auto_plan import field_gap


def bumper_min_y(xyz,wxyz):
    """Minimum field Y of the outer bumper box, including pitch and roll."""
    w,x,y,z=np.moveaxis(wxyz,-1,0)
    a,b,c=2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)
    # Local bumper x = -0.142 +/- 0.430, y = +/- 0.430.
    return (xyz[...,1]-.142*a-.43*(abs(a)+abs(b))
            +np.minimum(.065*c,(5.75*.0254)*c))


def milestones(data):
    a=data[:201]
    x,y=np.moveaxis(a['chassis_xyz'][:,:,:2],-1,0)
    low=bumper_min_y(a['chassis_xyz'],a['chassis_wxyz'])
    report=[]
    for j in range(3):
        def first(condition):
            hit=np.flatnonzero(condition)
            return int(hit[0])/10 if len(hit) else None
        fired=a['shots'][:,j]>0
        line=(abs(x[:,j])<2.38) if j==2 else (abs(x[:,j])>2.45)
        exit_time=first(fired & line & (y[:,j]>-2.5))
        report.append(dict(max_bumper_min_y=round(float(low[:,j].max()),3),
                    first_shot=first(fired),empty=first(fired & (a['load'][:,j]==0)),
                    cleared=exit_time,at20=int(a['load'][-1,j])))
    return report


def return_loads(data):
    """Net storage change from the turn to the homeward BUMP approach.

    For wings use the closest approach to the field's long axis. For the
    middle robot use peak downfield reach. A ball settling into storage
    counts here, so these numbers measure load, not new ball identities.
    """
    a=data[:201]
    report=[]
    for j in range(3):
        x,y=a["chassis_xyz"][:,j,:2].T
        crossing=np.flatnonzero((a["phase"][:,j]=="return") & (y< -2.5))
        if not len(crossing) or not crossing[0]:
            report.append(None)
            continue
        end=int(crossing[0])
        start=int(np.argmin(abs(x[:end])) if j<2 else np.argmax(y[:end]))
        report.append(dict(turn_tick=start,approach_tick=end,
                           turn_load=int(a["load"][start,j]),approach_load=int(a["load"][end,j])))
    return report


def verify(folder,i):
    key=f"{i:04}"
    read=lambda suffix:json.loads((folder/f"{key}_{suffix}.json").read_bytes())
    report,cap=read("auto"),read("capture")
    if (report['index']!=i or cap['frames']!=231 or
            hashlib.sha256((folder/f'{key}_controller.py').read_bytes()).hexdigest()!=report['hash']):
        raise ValueError("Wrong index, duration or controller hash")
    data=np.load(cap["archive"],mmap_mode="r",allow_pickle=False)[:231]
    if (data.shape!=(231,3) or not np.all(data["tick"]==np.arange(231)[:,None])
            or not np.all(data["load"][0]==8) or np.any(data["shots"][0]!=0)
            or not np.all(np.isfinite(data["chassis_xyz"]))
            or not np.allclose(np.linalg.norm(data["chassis_wxyz"],axis=2),1,atol=.0001)
            or not np.allclose(data["chassis_xyz"][0,:,:2],[[3.3582,-3.885],[-3.3582,-3.885],[0,-5.70]],atol=.08)):
        raise ValueError("Invalid opening, pose or time series")
    fuel=data["fuel"]
    if (fuel.shape!=(231,3,504,3) or not np.isfinite(fuel).all() or
            any(not np.array_equal(fuel[:,0],fuel[:,k]) for k in (1,2))):
        raise ValueError("Inconsistent shared field")
    if np.any(np.diff(data['shots'],axis=0)<0) or (np.diff(data['shots'][200:],axis=0)!=0).any():
        raise ValueError("Invalid counter or launch during disabled time")
    goals=Counter()
    ledger=np.zeros((231,3),int)
    for ev in cap["events"]:
        if ev["launch"] or ev["home"]:
            raise ValueError("AUTO does not use ferry passes")
        if not (0<ev['tick']<=230 and 0<=ev['robot']<=2):
            raise ValueError("Invalid event coordinates")
        for ball in ev["goal"]:
            if not 0<=ball<504:
                raise ValueError("Invalid FUEL ID")
            goals[ev["tick"],ball]+=1
            ledger[ev["tick"],ev["robot"]]+=1
    if (any(v!=1 for v in goals.values()) or goals!=Counter(map(tuple,cap["sensor_events"])) or
            cap["sensor"]!=len(goals) or not np.array_equal(ledger.cumsum(0),data['goals'])
            or (data['goals']>data['shots']).any()):
        raise ValueError("Disagreement between shot counts, credited events and raw HUB triggers")
    for t in (200,230):
        logged=report[f'by{t//10}']
        if any(logged[k]!=data[k][t].tolist() for k in ('load','goals','shots')) or logged['sensor']!=data['goals'][t].sum():
            raise ValueError("Inconsistent result")
    opening=data["goals"][:201].sum(1)
    stats=milestones(data)
    w,x,y,z=np.moveaxis(data["chassis_wxyz"][:201],-1,0)
    yaw=np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    poses=np.dstack([data["chassis_xyz"][:201,:,:2],yaw])
    planned=(folder/f"{key}_plan.json").exists()
    if planned:
        plan=read("plan")
        if not plan["passed"] or plan["hash"]!=report["hash"] or plan["job"]!=report["job"]:
            raise ValueError("Unverified preflight")
    return dict(trial=i,seed=report['job']['seed'],params=report['job'].get('params',{}),
                planned=planned,unopposed=bool(report["job"].get("params",{}).get("unopposed",False)),
                clearance=clearance(poses),field_gap_m=field_gap(poses),
                route=stats,return_loads=return_loads(data),
                centerline_ok=all(r['max_bumper_min_y']<=0 for r in stats),
                robot=data['goals'][200].tolist(),sent=int(data['shots'][200].sum()),
                score20=int(opening[-1]),score23=len(goals),
                reaches150_s=int(np.argmax(opening>=150))/10 if opening[-1]>=150 else None,
                last_goal_s=max((k[0] for k in goals),default=0)/10,controller=report['hash'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder
    for file in sorted(folder.glob("????_auto.json")):
        print(json.dumps(verify(folder,int(file.name[:4]))))
