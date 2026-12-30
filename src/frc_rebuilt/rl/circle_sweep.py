"""Rank rolling intake arcs using only the fused camera map and broadcast odometry."""
from __future__ import annotations

import math
import numpy as np

from .home_fuel import visible_targets
from .team_pickup import recent_pickup, _discount
from .team_recovery import _tilt_deg


def choose_arc(p, targets, peers, last=0., level=1):
    """Compare visible FUEL along a one-second intake path with a straight pass."""
    x, y = float(p[0])*8, float(p[1])*8
    h = math.atan2(float(p[2]), float(p[3]))
    best = straight = 0.
    answer = None
    if not targets:
        return None
    for k in (0., .46, -.46, .82, -.82, 1.20, -1.20, 1.54, -1.54):
        if last*k < 0:
            continue
        speed = min(2.04, math.sqrt(2.44 / max(abs(k), .1)))
        omega = speed*k
        samples = []
        for dt in (.15, .32, .5, .7, .9, 1.1):
            theta = h + omega*dt
            u = x + ((math.sin(theta)-math.sin(h))/k if k else math.cos(h)*speed*dt)
            v = y + ((math.cos(h)-math.cos(theta))/k if k else math.sin(h)*speed*dt)
            # Include the swept intake in the edge check. Leave turns at the
            # trench mouth or in traffic to the regular clearance controller.
            a, b = u + .53*math.cos(theta), v + .53*math.sin(theta)
            if (abs(u)>3.29 or abs(v)>2.33 or abs(a)>3.75 or abs(b)>2.68
                    or any(math.hypot(u-tx-vx*dt,v-ty-vy*dt)<1.67
                           for tx,ty,vx,vy in peers)):
                break
            samples.append((a,b,dt))
        if len(samples)<5:
            continue
        score=0.
        for tx,ty,m in targets:
            # Count each observed patch once regardless of how long the arc
            # remains on top of it. Prefer near-term encounters.
            reach = max((1.-((a-tx)**2+(b-ty)**2)/.51)*(1.-.29*t)
                        for a,b,t in samples)
            score += m*max(0.,reach)
        if not k:
            straight=score
            continue
        score *= (1.18 if last*k>0 else 1.) / (1.+.09*abs(k))
        if score>best:
            best=score
            answer=k,speed,omega,h
    if best < (1.7 if level == 1 else 1.3) or best <= straight*1.05:
        return None
    return answer


class CircleSweep:
    def __init__(self,n,level):
        self.level=level
        self.last=[None]*n
        self.active=self.gain=self.turns=self.curved=self.streak=0
        self.angle=0.

    def apply(self,slots,drivers,obs,cmd,tick,traffic,blocked,base):
        for i,(slot,d) in enumerate(zip(slots,drivers,strict=True)):
            c=slot.controller
            a=cmd[i]
            p=obs['proprio'][i]
            h=math.atan2(float(p[2]),float(p[3]))
            prev=self.last[i]
            load=len(c.magazine)
            if prev and tick==prev[0]+1:
                self.gain += max(0,load-prev[2])
                angle=math.remainder(h-prev[3],2*math.pi)
                self.angle+=abs(angle)
                self.curved+=int(abs(angle)>.045 and math.hypot(*traffic.velocity[i])>.45)
            if (tick<208 or blocked[i] or d.phase!='collect' or d.retry or d.shift.blocked
                    or d.shift.target or d.clearance_start is not None or d.escape_until>tick
                    or slot.dumping or c._feed or _tilt_deg(c)>6. or a[3]<=.25 or a[4]<=.25
                    or max(a[5:])>.25 or traffic.closest[i]<1.70 or traffic.nearest[i]<2.05
                    or abs(traffic.xy[i,0])>3.25 or abs(traffic.xy[i,1])>2.24
                    or not d.loads or math.hypot(*a[:2])<.12):
                self.last[i]=None
                continue
            vx,vy=traffic.velocity[i]
            if vx*p[3]+vy*p[2]<-.06 or abs(vx*p[2]-vy*p[3])>1.10:
                continue
            peers=[(*xy,*traffic.velocity[j]) for j,xy in enumerate(traffic.xy) if j!=i]
            _,hist=recent_pickup(d,p,tick)
            seen=[(t.x,t.y,min(t.mass,14.)*(1.-_discount(t,hist)))
                  for t,_ in visible_targets(p,obs['surround'][i],neutral=True,wall_reach=True)
                  if .6<t.distance<3.0 and t.mass>=2. and abs(t.turn)<1.53]
            fresh=prev and tick-prev[0]<=3
            if fresh and tick-prev[4]>=20 and load<=prev[5]:
                # Do not follow an unproductive arc indefinitely.
                self.last[i]=None
                continue
            decision=choose_arc(p,seen,peers,prev[1] if fresh else 0.,self.level)
            if decision is None:
                continue
            k,speed,omega,heading=decision
            if abs(a[2])>.53 and a[2]*k<0:
                continue
            theta=heading+.24*omega
            target=np.array([math.cos(theta)*speed/2.25, math.sin(theta)*speed/2.25,
                             np.clip(omega/2.91-.12*(6*p[6]-omega),-.8,.8)])
            proposed=a[:3]+np.clip((.66 if self.level==1 else .81)*(target-a[:3]),-.42,.42)
            proposed=base[i]+np.clip(proposed-base[i],-.44,.44)
            if (proposed[2]*k<=0 or proposed[0]*p[3]+proposed[1]*p[2]<.18
                    or np.max(np.abs(proposed-a[:3]))>.45):
                continue
            a[:3]=np.clip(proposed,-1.,1.)
            self.turns+=int(not fresh)
            self.active+=1
            start,initial=prev[4:6] if fresh else (tick,load)
            self.streak=max(self.streak,tick-start+1)
            self.last[i]=(tick,k,load,h,start,initial)

    def report(self):
        return dict(level=self.level,active_s=self.active/10,curved_s=self.curved/10,
                    pickup=self.gain,starts=self.turns,turn_rad=round(self.angle,2),
                    longest_s=self.streak/10)
