"""Optional swerve priors for a rolling pickup and a partial turn into the bay.

All observations precede the team drive sample. No field object positions,
phase writes, actuator overrides or artificial score events.
"""
from __future__ import annotations

import math
import numpy as np

from frc_rebuilt.official_field import HUB_CENTER_Y_M
from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG
from .cycle_v2 import CyclePhase
from .home_fuel import visible_targets
from .team_recovery import _tilt_deg


def _arc(p,image,traffic,i,previous):
    """Pure pursuit through a visible patch. Refit the circle every 100 ms."""
    x,y=traffic.xy[i]
    vx,vy=traffic.velocity[i]
    sine,cosine=map(float,p[2:4])
    if (abs(x)>3.15 or abs(y)>2.05 or vx*cosine+vy*sine<.18
            or abs(vy*cosine-vx*sine)>1.0):
        return None
    options=[]
    for t,value in visible_targets(p,image,neutral=True,wall_reach=True):
        if not (.72<t.distance<2.35 and t.mass>=4. and abs(t.turn)<1.28):
            continue
        if previous*t.turn>0:
            value*=1.28
        options.append((value,t))
    if not options:
        return None
    target=max(options,key=lambda r:r[0])[1]
    # Don't steer away from a pile already straight ahead.
    if abs(target.turn)<.26 or (previous and previous*target.turn<0):
        return None
    k=2.*math.sin(target.turn)/target.distance
    if abs(k)>1.65:
        return None
    speed=min(1.9,math.sqrt(2.2/abs(k)))
    omega=speed*k
    heading=math.atan2(sine,cosine)
    for delay in (.25,.5,.8):
        a=heading+omega*delay
        u=x+(math.sin(a)-sine)/k
        v=y+(cosine-math.cos(a))/k
        if abs(u)>3.23 or abs(v)>2.05:
            return None
        for j,xy in enumerate(traffic.xy):
            if j!=i and math.dist((u,v),xy+traffic.velocity[j]*delay)<1.55:
                return None
    # Steer the wheels toward the next tangent, allowing for wheel slew.
    a=heading+.24*omega
    return np.array([speed*math.cos(a)/2.25,speed*math.sin(a)/2.25,
                     np.clip(omega/2.91-.12*(p[6]*6-omega),-.78,.78)])


class Motion:
    def __init__(self,n,*,turn_brake=False):
        self.turn_brake=turn_brake
        self.braking=0
        self.arc=[(0.,-100)]*n
        self.started=[None]*n
        self.turns=self.rolling=self.arcs=self.intake=self.aim=0

    def apply(self,slots,drivers,obs,cmd,tick,traffic,override):
        for i,(d,slot) in enumerate(zip(drivers,slots,strict=True)):
            a,p=cmd[i],obs["proprio"][i]
            if d.phase!="return":
                self.started[i]=None
            if (override[i] or d.retry or d.escape_until>tick or d.clearance_start is not None
                    or slot.dumping or slot.controller._feed or max(a[5:])>.25
                    or a[4]<.25 or traffic.closest[i]<1.65 or traffic.nearest[i]<2.22):
                # Never resume a partially executed turn after a clearance move.
                if self.started[i] is not None:
                    self.started[i]=-100
                continue
            x,y=traffic.xy[i]
            vx,vy=traffic.velocity[i]
            if d.phase=="collect" and a[3]>.25 and not (d.shift.blocked or d.shift.target):
                sign,last=self.arc[i]
                motion=_arc(p,obs["surround"][i],traffic,i,sign if tick-last<=4 else 0.)
                if motion is not None:
                    # Pre-sampling bias below the +/-0.45 team residual.
                    a[:3]+=np.clip(.55*(motion-a[:3]),-.38,.38)
                    self.arc[i]=(math.copysign(1.,motion[2]),tick)
                    self.arcs+=1
                continue
            if d.phase!="return":
                continue
            if (-1.35<y<2.3 and abs(x)<3.27 and not d.shift.blocked
                    and tick-d.starts<23):
                # Keep rolling until the approach to the crossing. Use the
                # first fraction of a second to finish a visible intake pass
                # while the field-relative return command is already active.
                a[3]=1.
                self.intake+=1
                if (tick-d.starts<5 and y>-.55 and vx*p[3]+vy*p[2]>.42
                        and any(t.mass>=2 and t.distance<1.5 and abs(t.turn)<.65
                                for t,_ in visible_targets(p,obs["surround"][i],neutral=True))):
                    a[2]*=.42
                    self.rolling+=1
                continue
            if not 1.26<abs(x)<1.88 or not -5.80<y<-4.22 or abs(vx)>.55:
                if self.started[i] is not None:
                    self.started[i]=-100
                continue
            tilt=_tilt_deg(slot.controller)
            if tilt>8.:
                if self.started[i] is not None:
                    self.started[i]=-100
                continue
            if self.started[i] is None:
                if (y< -4.72 or vy>-.65 or a[1]>-.25 or abs(a[2])>.28
                        or abs(p[6])*6>.75 or p[2]<.87):
                    continue
                self.started[i]=tick
                self.turns+=1
                d.events.append(dict(t=tick,kind="turn_in",y=round(float(y),3)))
            age=tick-self.started[i]
            if 0<=age<18:
                # The fixed launcher faces opposite the intake. Start a short
                # turn on the downslope, then brake angular motion early.
                # Leave the settle timer and fire gate to the driver.
                error=math.atan2(min(-5.18,y+.22*vy)+HUB_CENTER_Y_M,x+.22*vx)-math.atan2(p[2],p[3])
                error=math.atan2(math.sin(error),math.cos(error))
                if age<4 and vy<-.42 and y> -4.96 and abs(error)>.55:
                    a[2]=math.copysign(.75,error)
                    self.aim+=1
                else:
                    a[2]=0.
                    # A small lingering reverse command after rotating can
                    # prevent all five settled ticks. Release the joystick
                    # only after clearing the ramp and qualifying at home.
                    if (self.turn_brake and y<=-5.10 and tilt<=FIRE_MAX_TILT_DEG
                            and a[1]<=.05 and math.hypot(*a[:2])<.30
                            and slot.cycle_v2.phase is CyclePhase.SCORE):
                        a[:2]=0.
                        self.braking+=1

    def report(self):
        stats=dict(arc_s=self.arcs/10,return_intake_s=self.intake/10,
                   rolling_pickup_s=self.rolling/10,turn_ins=self.turns,turn_in_s=self.aim/10)
        if self.turn_brake:
            stats["turn_brake_s"]=self.braking/10
        return stats
