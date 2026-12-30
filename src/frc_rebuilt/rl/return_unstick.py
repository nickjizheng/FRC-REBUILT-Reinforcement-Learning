"""Short, drive-only recovery of isolated loaded returns at the two field ends."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .team_recovery import LANE, _tilt_deg
from .team_spacing import _closest
from .team_trench import CENTER


def _pinned(d, tick, x, y, load, far):
    # At the far roof high lateral effort can pin a board in under a second.
    # On the home approach let the existing learned escape and queue try first.
    n = 7 if far else 22
    if tick-d.starts < n or len(d.path) < n:
        return False
    rows = d.path[-n:]
    if any(r[0] != tick-n+k or r[1] != "return" or r[4] != load
           for k,r in enumerate(rows)):
        return False
    if far:
        return (all(abs(y-r[3]) < .065 and abs(x-r[2]) < .12 for r in rows)
                and sum(abs(r[7]) for r in rows) > .35*n
                and sum(r[8] for r in rows) < -.25*n)
    if any(abs(r[2]-x)>.45 or abs(r[3]-y)>.30 for r in rows):
        return False
    if sum(math.hypot(r[7],r[8]) for r in rows) <= n*.25:
        return False
    # Never displace a queue pulse that is already in progress.
    for e in reversed(d.events):
        if e["t"] < tick-36:
            break
        if e.get("kind","").startswith("ramp_"):
            return e["kind"].endswith("_end")
    return True


def _free(i, pose, vx, vy):
    # Test current separation, the peer's projected approach to a still
    # chassis, and relative motion under the proposed command.
    p=pose[i]
    for j,q in enumerate(pose):
        if i==j:
            continue
        delta=(q[:2]-p[:2])*8.
        peer=q[4:6]*4.
        if (math.hypot(*delta)<1.75 or _closest(delta,peer,.65)<1.45
                or _closest(delta,peer-p[4:6]*4.,.4)<1.45
                or _closest(delta,peer-np.array((vx,vy)),1.)<1.45):
            return False
    return True


@dataclass
class _Attempt:
    trip: int
    start: int
    load: int
    lane: float
    facing: int
    stage: str
    since: int


def _motion(a, p, tilt, tick):
    x,y=p[:2]*8.
    dx=a.lane-x
    if a.stage=="trench":
        if abs(dx)>.22 or y>3.43 or tilt>6.:
            return None,"safety"
        if y<=2.50:
            return None,"clear"
        if tick-a.start>=11:
            return None,"timeout"
        # Suppress the diagonal pull and rotation that increased pitch
        # against the far roof. Storage and feeder interlocks stay in charge.
        return (0.,-.58,0.),None

    if abs(dx)>.46 or y>-.95 or tilt>16.:
        return None,"safety"
    if a.stage=="cross" and y<=-3.65:
        return None,"clear"
    if tick-a.start>=36:
        return None,"timeout"
    # Heading in proprio is sin(yaw), cos(yaw). Always square the nearer
    # end of the robot. Do not reverse the turn at the +/-90 degree boundary.
    error=math.atan2(a.facing*p[3],a.facing*p[2])
    trim=float(np.clip(1.15*dx-.65*p[4],-.28,.28))
    if a.stage=="retreat":
        if y < -3.36:
            return None,"safety"
        if y < -2.12:
            if tick-a.since>=15:
                return None,"timeout"
            return (0.,.41,0.),None
        a.stage,a.since="align",tick
    if a.stage=="align":
        if y < -2.30 or tilt>6.:
            return None,"safety"
        if tick-a.since>=13:
            return None,"timeout"
        if abs(error)>.22 or abs(dx)>.14 or abs(p[4])>.10 or abs(p[5])>.10 or abs(p[6])>.10:
            turn=float(np.clip(error-.82*p[6],-.46,.46))
            return (trim,float(np.clip(-.9*(y+1.94)-.72*p[5],-.22,.22)),turn),None
        a.stage,a.since="cross",tick
    if abs(dx)>.25 or abs(error)>.43:
        return None,"safety"
    if tick-a.since>=15:
        return None,"timeout"
    # No turn on the incline. Hand the same lane back to PPO at the crest.
    return (trim,-.68,0.),None


class ReturnUnstick:
    """Call before RampQueue. The returned mask must be included in PPO overrides."""

    def __init__(self,n):
        self.active=[None]*n
        self.used=set()
        self.last=None
        self.counts=dict(bump=0,trench=0,cleared=0,timeouts=0,aborted=0)
        self.ticks=0

    def report(self):
        return dict(self.counts,robot_s=self.ticks/10)

    def apply(self,slots,drivers,pose,cmd,tick,blocked):
        mask=np.zeros(len(drivers),bool)
        consecutive=self.last==tick-1
        self.last=tick
        for i,(d,s,p,c) in enumerate(zip(drivers,slots,pose,cmd,strict=True)):
            a=self.active[i]
            x,y=map(float,p[:2]*8.)
            load=int(round(float(p[8])*8))
            enabled=(not blocked[i] and d.phase=="return" and load>2
                     and not s.dumping and not s.controller._feed and max(c[5:])<=.25)
            if a is None:
                if not enabled:
                    continue
                far=y>0
                lane=math.copysign(CENTER if far else LANE,x)
                key=i,d.starts,far
                if key in self.used:
                    continue
                if far:
                    if not (2.92<y<3.40 and abs(x-lane)<.19 and p[2]>.77
                            and math.hypot(*p[4:6])*4<.13 and abs(p[6])*6<.28):
                        continue
                elif not (-3.17<y<-2.30 and abs(x-lane)<.38 and abs(p[3])>.32
                          and math.hypot(*p[4:6])*4<.32 and abs(p[6])*6<.90):
                    continue
                if not _pinned(d,tick,x,y,load,far):
                    continue
                a=_Attempt(d.starts,tick,load,lane,1 if p[2]>=0 else -1,
                           "trench" if far else "retreat",tick)
            motion,reason=None,"safety"
            if enabled and (a.start==tick or consecutive) and a.trip==d.starts and a.load==load:
                motion,reason=_motion(a,p,_tilt_deg(s.controller),tick)
                if motion is not None and not _free(i,pose,motion[0]*2.5,motion[1]*2.5):
                    motion,reason=None,"peer"
            if motion is None:
                if self.active[i] is not None:
                    self.counts[{"clear":"cleared","timeout":"timeouts"}.get(reason,"aborted")]+=1
                    d.events.append(dict(t=tick,kind="return_unstick_end",reason=reason,
                                         ticks=tick-a.start,stage=a.stage,xy=(x,y)))
                    self.active[i]=None
                continue
            if self.active[i] is None:
                self.active[i]=a
                self.used.add(key)
                self.counts["trench" if far else "bump"]+=1
                d.events.append(dict(t=tick,kind="return_unstick",stage=a.stage,xy=(x,y),load=load))
            c[:3]=motion
            mask[i]=True
            self.ticks+=1
        return mask
