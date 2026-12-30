"""Give a loaded teammate the BUMP mouth before starting the next cycle."""
import math

import numpy as np

from .team_recovery import _tilt_deg
from .team_trench import CENTER
from .shift_timing import window


def _clear(i,j,x,y,goal,pose):
    # Check the swept path, including braking and a full second of peer motion.
    lo,hi=sorted((x,goal+math.copysign(.1,goal-x)))
    for k,p in enumerate(pose):
        if k==i or k==j:
            continue
        px,py=p[:2]*8.
        tx,ty=p[4:6]*4.+(px,py)
        dx=max(0.,lo-max(px,tx),min(px,tx)-hi)
        dy=max(0.,y-max(py,ty),min(py,ty)-y)
        if math.hypot(dx,dy)<1.32:
            return False
    return True


def _demand(i,j,side,pose,drivers,slots,tick):
    p=pose[j]
    x,y=p[:2]*8.
    if not .86<side*x<2.23:
        return False
    phase=drivers[j].phase
    if phase=="return":
        return (-5.75<y<-1.70 and p[5]<.055 and y>pose[i,1]*8.-.20)
    if phase in ("shoot","home"):
        # Sprint 244 spent a whole closed SHIFT repeatedly yielding to
        # a parked robot. Keep spacing, but give the exit controller back
        # its choice of route until that teammate can actually shoot.
        parity=getattr(slots[j],"stage_d_first_inactive",None)
        if (phase=="shoot" and parity and not slots[j].dumping
                and not slots[j].controller._feed and window(tick,parity,after_pause=True)[0]>3.):
            return False
        return (-6.42<y<-4.90 and y>pose[i,1]*8.-.20
                and bool(slots[j].controller.magazine))
    return False


class ExitPriority:
    """Yield early on home carpet. Do not order an on-ramp sidestep."""
    def __init__(self,n):
        self.active=[None]*n
        self.retry=[0]*n
        self.defer=np.zeros(n,bool)
        self.starts=self.ticks=self.blocked=self.timeouts=0

    def report(self):
        return dict(starts=self.starts,robot_s=self.ticks/10,
                    blocked_robot_s=self.blocked/10,timeouts=self.timeouts)

    def apply(self,slots,drivers,pose,cmd,tick,prior):
        mask=np.zeros(len(slots),bool)
        self.defer.fill(False)
        for i,(s,d,p) in enumerate(zip(slots,drivers,pose,strict=True)):
            x,y=p[:2]*8.
            active=self.active[i]
            if (prior[i] or d.phase!="exit" or not d.handoffs or s.dumping
                    or s.controller._feed or max(cmd[i,5:])>.25 or tick<self.retry[i]
                    or not -6.33<y<-5.16 or abs(x)>3.21):
                self.active[i]=None
                continue
            if active is None:
                if not .69<abs(x)<2.57:
                    continue
                side=math.copysign(1.,x)
                peers=[j for j in range(len(slots)) if i!=j and _demand(i,j,side,pose,drivers,slots,tick)]
                if not peers:
                    continue
                j=min(peers,key=lambda j:abs(y-pose[j,1]*8))
                px,py=pose[j,:2]*8.
                # Never pass through the returner's path. Prefer the outside
                # where a free trench may be available immediately afterward.
                outward=side*(x-px)>=-.18 or py-y>1.6
                direction=side if outward else -side
                goal=side*min(3.04,max(2.93,side*px+1.36)) if outward else side*.06
                if _tilt_deg(s.controller)>4. or direction*(goal-x)<.15:
                    continue
                if (outward and not _clear(i,j,x,y,goal,pose)
                        and (py-y>1.50 or side*(x-px)<.14)
                        and _clear(i,j,x,y,side*.06,pose)):
                    direction,goal=-side,side*.06
                self.active[i]=(tick,j,side,goal,direction)
                self.starts+=1
                d.events.append(dict(t=tick,kind="exit_priority",peer=j,goal=float(goal)))
            start,j,side,goal,direction=self.active[i]
            px,py=pose[j,:2]*8.
            outside=direction==side and 2.71<side*x<=3.21 and side*(x-px)>1.29
            # Sprint 243: the timed release repeatedly cut back into a
            # working shooter. Keep a safe shoulder while the lane is busy.
            protected=(outside and drivers[j].phase in ("shoot","return")
                       and py-y<1.45 and direction*cmd[i,0]<0.)
            limit=55 if protected else 24
            if (tick-start>=limit or not _demand(i,j,side,pose,drivers,slots,tick)
                    or _tilt_deg(s.controller)>4.):
                if tick-start>=limit:
                    self.timeouts+=1
                    self.retry[i]=tick+12
                self.active[i]=None
                continue
            # As soon as there is a full corridor let the policy continue
            # away from it. Never send the robot straight back into its peer.
            if direction*(x-px)>1.29 and direction*cmd[i,0]>=0. and abs(x)>2.74:
                self.active[i]=None
                continue
            mask[i]=True
            # A clear outside route can start folding and aligning while
            # the teammate is still returning. A declined or unavailable
            # trench leaves the protected lateral command intact.
            self.defer[i]=not (outside and _clear(i,j,x,y,side*CENTER,pose))
            self.ticks+=1
            cmd[i,:3]=0.
            if not self.defer[i] and abs(x)<3.08 and -6.15<y<-5.30:
                yaw=math.atan2(p[3],p[2])
                cmd[i,2]=np.clip(yaw-.72*p[6],-.45,.45)
            if protected and direction*(goal-x)<.06:
                continue
            if (direction*(goal-x)<.06 or not _clear(i,j,x,y,goal,pose)
                    or (direction*(x-px)<-.20 and py-y<1.50)):
                self.blocked+=1
                continue
            cmd[i,0]=direction*np.clip(1.14*direction*(goal-x)-.65*direction*p[4],0.,.63)
        return mask
