"""Brief side-step by an idle shooter when a teammate needs the BUMP exit."""
from __future__ import annotations

import math
import numpy as np
from .cycle_v2 import CyclePhase
from .shift_timing import window
from .stage_d import blue_hub_eligible
from .team_recovery import _tilt_deg
from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG


def _free(i,j,xy,vel,goal):
    # Bound the entire horizontal slide and one second of third-party travel.
    # Add 10 cm for braking after a change of mind.
    x,y = xy[i]
    low,high = sorted((x,goal+math.copysign(.10,goal)))
    for k,(px,py) in enumerate(xy):
        if k in (i,j):
            continue
        dx,dy=vel[k]
        gap_x=max(0.,low-max(px,px+dx),min(px,px+dx)-high)
        gap_y=max(0.,y-max(py,py+dy),min(py,py+dy)-y)
        if math.hypot(gap_x,gap_y)<1.35:
            return False
    return True


class HomeClearance:
    """One short translation per parked robot per closed HUB interval."""
    def __init__(self,n,*,exit_only=False):
        self.exit_only=exit_only
        self.event="exit_clear" if exit_only else "home_clear"
        self.still=[0]*n
        self.active=[None]*n
        self.last_window=[None]*n
        self.starts=self.ticks=self.timeouts=0

    def report(self):
        return dict(home_clear_starts=self.starts,home_clear_robot_s=self.ticks/10,
                    home_clear_timeouts=self.timeouts)

    def apply(self,slots,drivers,traffic,cmd,tick,prior):
        return self._step(slots,drivers,traffic.xy,traffic.velocity,cmd,tick,prior)

    def apply_pose(self,slots,drivers,pose,cmd,tick,prior):
        return self._step(slots,drivers,pose[:,:2]*8.,pose[:,4:6]*4.,cmd,tick,prior)

    def _exit_peer(self,i,j,slots,drivers,xy,vel,tick,opened):
        # Ferry 80. Both ramps are blocked and an empty teammate is
        # switching sides repeatedly. Only yield on the newly selected side.
        if len(drivers)!=3 or opened in self.last_window:
            return False
        k=3-i-j
        peer=drivers[j]
        side=math.copysign(1.,xy[i,0])
        if (peer.phase!="exit" or len(slots[j].controller.magazine)
                or not 1.27<side*peer.exit_lane<1.80
                or not (-6.28<xy[j,1]<-5.0 and abs(xy[j,0])<1.12)
                or math.hypot(*vel[j])>.32 or self.still[k]<5
                or not 1.05<-side*xy[k,0]<2.25):
            return False
        retries=[e for e in peer.events[-12:] if e.get("reason")=="exit_retry"
                 and 0<=tick-e["t"]<=50]
        return (len(retries)>=2 and retries[-1]["t"]==tick
                and side*retries[-1]["lane"]>0 and side*retries[-2]["lane"]<0)

    def _step(self,slots,drivers,xy,vel,cmd,tick,prior):
        changed=np.zeros(len(slots),bool)
        conditions=[]
        for i,(s,d) in enumerate(zip(slots,drivers,strict=True)):
            c=s.controller
            x,y=xy[i]
            parity=s.stage_d_first_inactive
            wait=window(tick,parity,after_pause=True)[0] if parity else 0.
            opened=tick+round(10*wait)
            safe=(d.phase=="shoot" and not prior[i] and wait>3.
                  and s.cycle_v2.phase is CyclePhase.SCORE
                  and not blue_hub_eligible(s.clock_s,parity)
                  and d.shift is not None
                  and not (c._feed or s.dumping or d.reparking or d.shift.topup_target is not None
                           or (s.custody.launches.airborne
                               and getattr(d,"flight_clear_tick",None)!=tick))
                  and len(c.magazine)>0 and np.max(np.abs(cmd[i,:3]))<.01
                  and cmd[i,3]<0 and max(cmd[i,5:])<0
                  and -6.24<y<-5.28 and 1.05<abs(x)<3.15
                  and _tilt_deg(c)<=FIRE_MAX_TILT_DEG)
            self.still[i]=self.still[i]+1 if safe and math.hypot(*vel[i])<.25 else 0
            conditions.append((safe,wait,opened))
        for i,(safe,wait,opened) in enumerate(conditions):
            d=drivers[i]
            x,y=xy[i]
            side=math.copysign(1.,x)
            if self.active[i] is None:
                if (self.still[i]<5 or wait<5. or self.last_window[i]==opened
                        or abs(x)>2.25):
                    continue
                for j,peer in enumerate(drivers):
                    if i==j:
                        continue
                    px,py=xy[j]
                    if self.exit_only:
                        needed=self._exit_peer(i,j,slots,drivers,xy,vel,tick,opened)
                    else:
                        needed=(peer.phase=="return" and len(slots[j].controller.magazine)>0
                            and 1.05<side*px<1.98 and -4.97<py<-2.40 and py-y>.95
                            and side*(px-x)<.18 and vel[j,1]<.15)
                    if needed:
                        # Don't slide toward another lane or into a wall.
                        goal=side*max(3.02,abs(px)+1.3)
                        if abs(goal)>3.08 or not _free(i,j,xy,vel,goal):
                            continue
                        self.active[i]=(tick,j,goal)
                        self.last_window[i]=opened
                        self.starts+=1
                        d.events.append(dict(t=tick,kind=self.event,peer=j,goal=float(goal)))
                        break
            if self.active[i] is None:
                continue
            start,j,goal=self.active[i]
            px,py=xy[j]
            timeout=tick-start>=20
            if self.exit_only:
                released=(drivers[j].phase!="exit" or len(slots[j].controller.magazine)>0
                          or not 1.27<side*drivers[j].exit_lane<1.80
                          or side*(px-x)>-.45 or py>-4.70)
            else:
                released=(drivers[j].phase!="return" or side*(px-x)>.20 or side*px<.95
                          or py> -2.25 or vel[j,1]>.30)
            if (not safe or timeout or self.last_window[i]!=opened or side*(goal-x)<.10
                    or released or not _free(i,j,xy,vel,goal)):
                self.timeouts+=int(timeout)
                d.events.append(dict(t=tick,kind=self.event+"_end",ticks=tick-start,
                                     peer=j,timeout=timeout,x=float(x)))
                self.active[i]=None
                continue
            # Keep the joystick's other channels intact. The hold command
            # brakes normally when this correction ends.
            cmd[i,0]=side*np.clip(.95*abs(goal-x)-.22*side*vel[i,0],0.,.50)
            changed[i]=True
            self.ticks+=1
        return changed
