"""Opt-in steering prior for late neutral collection, before team PPO samples."""
from __future__ import annotations

import math
import numpy as np

from .home_fuel import visible_targets
from .team_pickup import PICKUP_INPUTS, _discount, _unclaimed, recent_pickup
from .team_recovery import _tilt_deg
from .team_trench import NEUTRAL


def _patch(p, image, d, tick, peers, hub, previous):
    """Reacquire from the live fused view. Never steer to a stale location."""
    x,y = map(float,p[:2]*8)
    _,history = recent_pickup(d,p,tick)
    best = None
    alternative = 0.
    for target,value in visible_targets(p,image,neutral=True,wall_reach=True):
        if (target.mass<2.5 or not .57<target.distance<3.2
                or not _unclaimed(x,y,target,peers)):
            continue
        swept = _discount(target,history)
        if swept>=.39:
            continue
        value *= 1.-swept
        if hub:
            # The home HUB often spills a compact patch into neutral. Give
            # it a modest preference only if it competes on mass per second.
            if not (abs(target.x)<1.15 and -2.24<target.y<-1.25
                    and target.mass>=4. and target.distance<2.35
                    and abs(target.turn)<1.70):
                alternative=max(alternative,value)
                continue
        elif target.y>y-.28 or target.y>1.95 or abs(target.x)>3.25:
            continue
        if previous and math.hypot(previous.x-target.x,previous.y-target.y)<.54:
            value *= 1.18
        if best is None or value>best[0]:
            best = (value,target,swept)
    if not best or best[0]*1.22<alternative:
        return None
    return best[1:]


def _pursuit(p, target, hub):
    """Rotate while translating. Reserve room to brake before the home BUMP."""
    x,y = map(float,p[:2]*8)
    vx,vy = map(float,p[4:6]*4)
    err = target.turn
    limit = min(.72,.63*math.sqrt(abs(err)))
    yaw = np.clip(err-.25*p[6],-limit,limit)
    speed = min(.65,max(.12,target.distance-.38)) * (.45+.55*max(0.,math.cos(err)))
    ax = speed*(target.x-x)/target.distance
    ay = speed*(target.y-y)/target.distance
    if hub:
        # Come off a BUMP before chasing a patch along its front.
        ay=max(ay,min(.38,(-2.05-y)-.25*min(vy,0.)))
    else:
        ay=min(ay,-min(.4,max(0.,y-1.95)+.28*max(0.,vy)))
    return np.array([ax-.08*vx,ay,yaw])


def _clear(i,traffic,prior,hub):
    x,y = traffic.xy[i]
    vx,vy = traffic.velocity[i]
    for dt in (.30,.65):
        px=x+.12*vx+2.25*prior[0]*(dt-.12)
        py=y+.12*vy+2.25*prior[1]*(dt-.12)
        if abs(px)>max(3.27,abs(x)+.01):
            return False
        if (hub and py<min(-2.18,y)) or (not hub and py>max(2.35,y+.10)):
            return False
        if any(math.dist((px,py),xy+dt*traffic.velocity[j])<1.63
               for j,xy in enumerate(traffic.xy) if j!=i):
            return False
    return True


class LatePickup:
    """A short dry spell may justify a new heading, never a phase transition."""

    def __init__(self,n):
        self.last=[None]*n
        self.cooldown=[0]*n
        self.starts=self.backoff=self.patches=self.hub=self.gain=self.timeouts=0

    def report(self):
        return dict(starts=self.starts,backoff_robot_s=self.backoff/10,
                    patch_robot_s=self.patches/10,hub_robot_s=self.hub/10,
                    next_tick_gain=self.gain,timeouts=self.timeouts)

    def apply(self,slots,drivers,obs,cmd,tick,traffic,blocked,before,state):
        for i,(slot,d,p,a) in enumerate(zip(slots,drivers,obs['proprio'],cmd,strict=True)):
            prev=self.last[i]
            self.last[i]=None
            if prev and (prev[0]!=tick-1 or d.phase!='collect' or d.starts!=prev[1]):
                prev=None
            if prev and d.loads:
                self.gain+=max(0,int(d.loads[-1])-prev[2])
            if (not 800<=tick<1460 or blocked[i] or tick<self.cooldown[i]
                    or d.phase!='collect' or d.retry or d.clearance_start is not None
                    or d.escape_until>tick or d.shift.blocked or d.shift.target
                    or slot.dumping or slot.controller._feed or min(a[3:5])<=.25
                    or max(a[5:])>.25 or traffic.nearest[i]<1.9 or traffic.closest[i]<1.65):
                continue
            x,y=map(float,traffic.xy[i])
            vx,vy=map(float,traffic.velocity[i])
            hub=tick>=1100 and -2.25<=y<-.25 and abs(x)<2.55
            far=(1.46 if prev else 1.88)<=y<-NEUTRAL-.08 and abs(x)<3.43
            if not (far or hub) or _tilt_deg(slot.controller)>5.:
                continue
            lookback=5 if hub else 7
            if len(d.loads)<lookback or len(set(d.loads[-lookback:]))!=1:
                continue
            if prev and tick-prev[3]>=18:
                self.timeouts+=1
                self.cooldown[i]=tick+15
                continue
            patch=None
            if far and (y>2.30 or abs(x)>3.26):
                # Keep the rear swing away from uprights. Give the policy a
                # little room to back straight out before starting a turn.
                if (p[2]<.55 or vy<-.67 or abs(vx)>.70 or abs(p[6])>.25
                        or a[1]<-.22 or y<2.18):
                    continue
                desired=np.array([0.,-.47,0.])
            else:
                peers=[(*xy,*traffic.velocity[j]) for j,xy in enumerate(traffic.xy) if j!=i]
                picked=_patch(p,obs['surround'][i],d,tick,peers,hub,prev[4] if prev else None)
                if picked is None:
                    continue
                patch,swept=picked
                if abs(a[2])>.4 and a[2]*patch.turn<0:
                    continue
                desired=_pursuit(p,patch,hub)
            # Cap both the incremental correction and all combined pickup
            # priors inside the actor's +/-0.45 residual authority.
            prior=a[:3]+np.clip(desired-a[:3],-.42,.42)
            prior=np.clip(before[i,:3]+np.clip(prior-before[i,:3],-.42,.42),-1.,1.)
            if (np.max(np.abs(prior-a[:3]))>.43 or np.max(np.abs(prior-a[:3]))<.02
                    or (far and prior[1]>=0.)
                    or (patch is None and (abs(prior[0])>.05 or abs(prior[2])>.05))
                    or not _clear(i,traffic,prior,hub)):
                continue
            a[:3]=prior
            if patch:
                state[i,PICKUP_INPUTS.start+4:PICKUP_INPUTS.stop]=(
                    (patch.x-x)/4.,(patch.y-y)/4.,min(patch.mass/12.,1.),swept)
                self.patches+=1
                self.hub+=int(hub)
            else:
                self.backoff+=1
            if not prev:
                self.starts+=1
                d.events.append(dict(t=tick,kind='late_pickup',hub=bool(hub),
                                     backoff=patch is None,load=int(d.loads[-1])))
            self.last[i]=(tick,d.starts,int(d.loads[-1]),prev[3] if prev else tick,patch)
