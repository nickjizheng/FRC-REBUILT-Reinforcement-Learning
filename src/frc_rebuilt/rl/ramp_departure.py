"""Block-specific diagnostics and a masked drive retry for a pinned BUMP exit."""
from dataclasses import dataclass
import json
import math

import numpy as np

from .cycle_v2 import CyclePhase
from .team_recovery import LANE
from .team_trench import _isolated


def intervention_plan(out,index):
    first=index-(index-3)%8
    marker=out/f"team_intervention_{first:04}.json"
    if not marker.is_file():
        return None
    plan=json.loads(marker.read_bytes())
    keys=("exit","returns","late")
    if isinstance(plan,dict) and plan.get("version")==2:
        keys+=("reservation","timing")
    if (not isinstance(plan,dict) or set(plan)!={"version","first",*keys}
            or type(plan["version"]) is not int or plan["version"] not in (1,2)
            or type(plan["first"]) is not int or plan["first"]!=first
            or any(type(plan[key]) is not bool for key in keys)
            or (plan.get("reservation") and not plan["returns"])):
        raise ValueError("Invalid drive intervention schedule")
    return plan


@dataclass
class _Retry:
    started: int
    last: int
    x: float
    target: float
    push: bool=False


class RampDeparture:
    """Re-stage in the same lane only after sustained forward demand without motion."""
    def __init__(self,n):
        self.active=[None]*n
        self.used=[None]*n
        self.starts=self.ticks=self.cleared=self.aborts=self.timeouts=0

    def report(self):
        return dict(starts=self.starts,robot_s=self.ticks/10,cleared=self.cleared,
                    aborts=self.aborts,timeouts=self.timeouts)

    @staticmethod
    def _pinned(d,p,x,y,tick):
        # Near base or crest. Leave working turns, transits and yields alone.
        if (not -4.76<y<-3.28 or abs(abs(x)-LANE)>.17 or abs(p[3])>.16 or p[2]<.98
                or 4*math.hypot(*p[4:6])>.12 or abs(p[6])*6>.22 or tick-d.starts<16):
            return False
        hist=d.path[-16:]
        return (len(hist)==16 and sum(r[8]>.38 for r in hist)>=13
                and all(r[0]==tick-16+k and r[1]=="exit"
                        and math.hypot(x-r[2],y-r[3])<.16 for k,r in enumerate(hist)))

    def apply(self,slots,drivers,pose,cmd,tick,blocked):
        mask=np.zeros(len(drivers),bool)
        for i,(slot,d,p) in enumerate(zip(slots,drivers,pose,strict=True)):
            retry=self.active[i]
            if (blocked[i] or d.phase!="exit" or not d.handoffs or slot.dumping
                    or slot.controller._feed or slot.cycle_v2.phase is not CyclePhase.LEAVE
                    or max(cmd[i,5:])>.25):
                if retry:
                    self.aborts+=1
                    self.active[i]=None
                continue
            x,y=map(float,p[:2]*8.)
            if retry is None:
                if self.used[i]==d.starts or not self._pinned(d,p,x,y,tick):
                    continue
                if not all(_isolated(pose,i,x,y,v) for v in (-1,1)):
                    continue
                # Use a slightly different wheel line inside the same ramp.
                lane=math.copysign(LANE,x)
                target=lane+(.09 if x<=lane else -.09)
                retry=self.active[i]=_Retry(tick,tick-1,x,target)
                self.used[i]=d.starts
                self.starts+=1
                d.events.append(dict(kind="ramp_restage",t=tick,xy=(x,y),
                                     load=len(slot.controller.magazine),target=target))
            if (retry.last!=tick-1 or d.starts!=self.used[i] or abs(x-retry.x)>.42
                    or abs(abs(x)-LANE)>.29 or y<-6.22 or p[2]<.95):
                self.aborts+=1
                self.active[i]=None
                continue
            if retry.push and y>=-3.17:
                self.cleared+=1
                self.active[i]=None
                d.events.append(dict(kind="ramp_restage_clear",t=tick))
                continue
            if tick-retry.started >= (40 if retry.push else 24):
                self.timeouts+=1
                self.active[i]=None
                continue
            retry.last=tick
            mask[i]=True
            self.ticks+=1
            cmd[i,:3]=0.
            if not all(_isolated(pose,i,x,y,v) for v in (-1,1)):
                self.aborts+=1
                self.active[i]=None
                continue
            # Back straight off the slope without yawing into a support.
            if not retry.push and y> -5.45:
                cmd[i,1]=np.clip(1.35*(-5.69-y)-.58*p[5],-.56,.15)
                continue
            yaw=math.atan2(p[3],p[2])
            cmd[i,0]=np.clip(1.4*(retry.target-x)-.60*p[4],-.25,.25)
            cmd[i,2]=np.clip(yaw-.72*p[6],-.22,.22)
            if (not retry.push and abs(p[5])<.11 and abs(yaw)<.13
                    and abs(x-retry.target)<.155 and abs(p[4])<.1):
                retry.push=True
            cmd[i,1]=.82 if retry.push else np.clip((-5.65-y)-.65*p[5],-.22,.28)
        return mask
