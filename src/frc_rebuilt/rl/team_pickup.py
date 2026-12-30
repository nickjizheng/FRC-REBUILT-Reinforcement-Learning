"""Optional weak camera steering prior during unproductive neutral collection."""
from __future__ import annotations

import math
import numpy as np

from .home_fuel import HomeTarget, visible_targets, home_drive
from .team_play import PASS_FIELDS
from .team_tempo import DRIVE_INPUTS

# Drive only. Option calls have already used their own timing features.
PICKUP_INPUTS = slice(DRIVE_INPUTS.stop, min(PASS_FIELDS))
assert PICKUP_INPUTS.stop - PICKUP_INPUTS.start == 8


def recent_pickup(d, pose, tick):
    """Progress and recently unproductive intake positions in field metres."""
    dry = 0
    for current, previous in zip(reversed(d.loads[-30:]), reversed(d.loads[-31:-1])):
        if current > previous:
            break
        dry += 1
    history = []
    dx = dy = 0.
    # Loads are reset on phase entry. Pose history excludes the current tick.
    for j in range(1, min(len(d.loads)-1, len(d.path), len(d.motion), 30)+1):
        row = d.path[-j]
        if row[0] != tick-j or row[1] != "collect":
            break
        if j <= 10:
            dx, dy = float(pose[0])*8-row[2], float(pose[1])*8-row[3]
        if j <= dry and row[10] > .25:
            sine, cosine = d.motion[-j][:2]
            history.append((row[2]+.53*cosine, row[3]+.53*sine))
    gain = d.loads[-1] - d.loads[max(0,len(d.loads)-21)]
    return np.clip([gain/12., dry/30., dx/2., dy/2.], -1., 1.), history


def _discount(target, history):
    # A visible patch already swept without collecting loses support for
    # at most three seconds. It stays selectable if nothing better is seen.
    hits = sum((target.x-x)**2+(target.y-y)**2 < .48**2 for x,y in history)
    return min(.65, .13*hits)


def _unclaimed(x,y,target,peers):
    dx,dy = target.x-x,target.y-y
    for px,py,vx,vy in peers:
        for t in (0., .55):
            rx,ry = px+t*vx-x,py+t*vy-y
            u = min(1.,max(0.,(rx*dx+ry*dy)/max(.01,dx*dx+dy*dy)))
            if math.hypot(rx-u*dx,ry-u*dy)<1.30:
                return False
    return True


def _side_patch(t):
    return abs(t.x)>=2.75 and abs(t.y)<=2.05 and t.mass>=4. and t.distance<=2.5


def best_patch(pose,image,peers,*,history=(),preferred=None,side_pickup=False):
    x,y = pose[:2]*8
    candidates=[]
    for t,v in visible_targets(pose,image,neutral=True,wall_reach=side_pickup):
        if t.mass<2.5 or not .68<t.distance<3.65 or not _unclaimed(x,y,t,peers):
            continue
        swept=_discount(t,history)
        if side_pickup and _side_patch(t) and swept<.26:
            v*=1.+.52*min(1.,(t.mass-3.)/3.)
        candidates.append((v*(1.-swept),t))
    if not candidates:
        return None
    value,patch=max(candidates,key=lambda pair:pair[0])
    # Small changes in visible surface area can otherwise reverse a turn.
    # Reacquire a *current*, unclaimed observation near the original field
    # coordinates. A substantially better alternative wins immediately.
    if preferred is not None:
        retain=.66 if side_pickup and _side_patch(preferred) else .78
        near = [(v,t) for v,t in candidates
                if v>=retain*value and math.hypot(t.x-preferred.x,t.y-preferred.y)<.55]
        if near:
            return max(near,key=lambda pair:pair[0])[1]
    # Adjacent camera sectors can be votes for the same physical patch.
    # Do not average opposing patches into an empty midpoint.
    if any(v>.83*value and math.hypot(other.x-patch.x,other.y-patch.y)>1.2
           for v,other in candidates):
        return None
    return patch


class Pickup:
    """Blend before PPO samples. Unmodified actor authority and action likelihood."""
    def __init__(self,n,*,memory=False,adaptive=False,side_pickup=False):
        if side_pickup and not (memory and adaptive):
            raise ValueError("Side pickup requires tracked camera targets")
        self.side_pickup=side_pickup
        self.side_seen=self.side_ticks=self.side_early=0
        self.last = [-100]*n
        self.ticks = self.events = 0
        self.inputs = np.zeros((n,8),np.float32) if memory else None
        self.edge_ticks = self.dry_ticks = 0
        self.tracks = [None]*n if adaptive else None
        self.tracked_ticks = self.strong_ticks = 0

    def apply(self,slots,drivers,obs,cmd,tick):
        pose = obs["proprio"]
        if self.inputs is not None:
            self.inputs.fill(0.)
        for i,(slot,d) in enumerate(zip(slots,drivers,strict=True)):
            p = pose[i]
            history = ()
            if self.inputs is not None and d.phase=="collect" and d.loads:
                self.inputs[i,:4],history = recent_pickup(d,p,tick)
                self.dry_ticks += int(self.inputs[i,1]>=1.)
            far = p[1]*8 > 2.25
            # At the far lip consider only inward targets already screened by
            # visible_targets and home_drive. Do not expand the home approach.
            limit = 2.65 if self.inputs is not None and far else 2.25
            dry=d.phase=="collect" and len(d.loads)>=11 and len(set(d.loads[-11:]))==1
            if (d.phase!="collect" or tick<300 or (not dry and not self.side_pickup)
                    or not d.loads or d.retry or d.clearance_start is not None
                    or d.escape_until>tick or d.shift.target or d.shift.blocked
                    or abs(p[1]*8)>limit or abs(p[0]*8)>3.29
                    or slot.dumping or slot.controller._feed
                    or cmd[i,3]<=.25 or max(cmd[i,5:])>.25):
                if self.tracks is not None:
                    self.tracks[i] = None
                continue
            peers=[(*other[:2]*8,*other[4:6]*4) for j,other in enumerate(pose) if i!=j]
            # Permit two missed camera observations, without steering on them.
            # Limit preference to 0.8 s from acquisition, never from refresh.
            preferred = None
            if self.tracks is not None and self.tracks[i] is not None:
                start,anchor = self.tracks[i]
                duration=22 if self.side_pickup and _side_patch(anchor) else 8
                if 0 < tick-self.last[i] <= 3 and tick-start <= duration:
                    preferred = anchor
            patch=best_patch(p,obs["surround"][i],peers,history=history,preferred=preferred,
                             side_pickup=self.side_pickup)
            motion=home_drive(p,patch,neutral=True,wall_reach=self.side_pickup)
            if motion is None or (far and motion[1]>=0.):
                continue
            swept = _discount(patch,history)
            side=self.side_pickup and _side_patch(patch) and swept<.26
            if not dry and not side:
                continue
            self.side_seen+=int(side)
            if self.inputs is not None:
                self.inputs[i,4:] = ((patch.x-p[0]*8)/4.,(patch.y-p[1]*8)/4.,
                                     min(patch.mass/12.,1.),swept)
            following=preferred is not None and math.hypot(
                patch.x-preferred.x,patch.y-preferred.y)<.55
            if not dry:
                # Show PPO the target while fresh pickups continue. Blend
                # only after 0.5 s dry or one isolated gain on a tracked line.
                recent=d.loads[-6:]
                if (len(recent)<6 or max(recent)-min(recent)>int(following)
                        or (patch.mass<6. and not following)):
                    continue
                self.side_early+=1
            self.edge_ticks += int(far)
            # Stay within the team's +/-0.45 residual authority. After two
            # seconds without a pickup, give a dense unswept patch more
            # weight so even a conflicting base command can change sign.
            weight,cap = .32,.27
            if self.tracks is not None:
                if following:
                    self.tracked_ticks += 1
                else:
                    self.tracks[i] = (tick,patch)
                if (len(d.loads)>=21 and len(set(d.loads[-21:]))==1
                        and patch.mass>=5. and swept<.26):
                    weight,cap = .50,.42
                    self.strong_ticks += 1
            if side:
                weight,cap=max(weight,.46),max(cap,.40)
                self.side_ticks+=1
            shift = np.clip(weight*(np.asarray(motion)-cmd[i,:3]),-cap,cap)
            cmd[i,:3] += shift
            if tick-self.last[i]>1:
                self.events += 1
                d.events.append(dict(t=tick,kind="camera_pickup",mass=round(patch.mass,2),
                                     x=round(patch.x,3),y=round(patch.y,3),load=int(d.loads[-1])))
            self.last[i]=tick
            self.ticks+=1

    def report(self):
        data = dict(cue_robot_s=self.ticks/10,cue_events=self.events)
        if self.inputs is not None:
            data.update(far_cue_robot_s=self.edge_ticks/10, dry_after_3s_robot_s=self.dry_ticks/10)
        if self.tracks is not None:
            data.update(tracked_robot_s=self.tracked_ticks/10,dense_cue_robot_s=self.strong_ticks/10)
        if self.side_pickup:
            data.update(side_visible_robot_s=self.side_seen/10,side_cue_robot_s=self.side_ticks/10,
                        side_early_robot_s=self.side_early/10)
        return data


class WallSweep:
    """Camera-only steering prior for an oblique sweep near a neutral side wall."""

    def __init__(self, n):
        self.last = [None]*n
        self.ticks = self.gain = self.starts = self.pinned = 0

    def report(self):
        return dict(cue_robot_s=self.ticks/10, starts=self.starts,
                    next_tick_gain=self.gain, backoff_robot_s=self.pinned/10)

    def apply(self, slots, drivers, obs, cmd, tick, traffic, blocked, before, state):
        from .pile_observation import pile_observation
        from frc_rebuilt.rules import FIELD_WIDTH_M
        for i,(slot,d,p,a) in enumerate(zip(slots,drivers,obs["proprio"],cmd,strict=True)):
            last = self.last[i]
            self.last[i] = None
            continuing = last is not None and last[0]==tick-1 and last[1]==d.starts
            if continuing and d.phase=="collect" and d.loads:
                self.gain += max(0,d.loads[-1]-last[2])
            x,y = map(float,traffic.xy[i])
            side = math.copysign(1.,x)
            if (tick<300 or blocked[i] or d.phase!="collect" or len(d.loads)<6
                    or d.retry or d.clearance_start is not None or d.escape_until>tick
                    or d.shift.blocked or d.shift.target or slot.dumping or slot.controller._feed
                    or min(a[3:5])<=.25 or max(a[5:])>.25 or a[0]*side<-.42
                    or not 2.30<=abs(x)<3.58 or abs(y)>1.92
                    or traffic.nearest[i]<2.05 or traffic.closest[i]<1.65
                    or max(d.loads[-6:])-min(d.loads[-6:])>int(continuing)):
                continue
            vx,vy=map(float,traffic.velocity[i])
            sn,cs=map(float,p[2:4])
            if side*cs<-.15 or abs(y+vy*(.1+abs(vy)/6.))>2.05:
                continue
            _,history=recent_pickup(d,p,tick)
            peers=[(*xy,*traffic.velocity[j]) for j,xy in enumerate(traffic.xy) if j!=i]
            best=None
            for mass,fwd,left,dist in pile_observation(obs["surround"][i]):
                if mass<3.5 or not .52<dist<2.5:
                    continue
                dx=float(dist*(cs*fwd-sn*left))
                dy=float(dist*(sn*fwd+cs*left))
                if (not 3.55<=side*(x+dx)<FIELD_WIDTH_M/2 or abs(y+dy)>2.05
                        or abs(dy)<.42):
                    continue
                along=math.copysign(1.,dy)
                if along*vy<-.65 or along*a[1]<-.43:
                    continue
                # Angle the roller so its outer end runs beside the wall while
                # the chassis translates along the row, clear of the bumpers.
                ux,uy=side*.66,along*math.sqrt(1.-.66**2)
                err=math.atan2(cs*uy-sn*ux,cs*ux+sn*uy)
                if abs(err)>1.52:
                    continue
                target=HomeTarget(x+dx,y+dy,float(mass),float(dist),err)
                swept=_discount(target,history)
                if swept>=.26 or not _unclaimed(x,y,target,peers):
                    continue
                rank=mass*(1.-swept)/(.5+dist/1.6+abs(err)/2.5)
                if continuing and along==last[3]:
                    rank*=1.35
                if best is None or rank>best[0]:
                    best=(rank,along,err,dx,dy,mass,swept)
            if best is None:
                continue
            _,along,err,dx,dy,mass,swept=best
            margin=3.26-abs(x)
            outward=np.clip(.95*margin-.30*side*vx,-.38,.44)
            if margin<=0:
                outward=min(0.,outward)
            speed=min(.58,.30+.30*abs(dy),.9*(2.05-along*y))
            yaw=np.clip(err-.25*float(p[6]),-.66,.66)
            if abs(x)>3.39:
                # Unload wall contact before rotating a bumper corner.
                yaw=0.
                speed=min(.36,speed)
            desired=np.array([side*outward,along*speed,yaw])
            prior=a[:3]+.8*(desired-a[:3])
            prior=before[i]+np.clip(prior-before[i],-.43,.43)
            # Check the blended drive, including braking room and moving peers.
            if any(abs(y+vy*.12+prior[1]*2.25*(dt-.12))>2.05
                   or any(math.dist(traffic.xy[i]+traffic.velocity[i]*.12+prior[:2]*2.25*(dt-.12),
                                    xy+dt*traffic.velocity[j])<1.60
                          for j,xy in enumerate(traffic.xy) if i!=j)
                   for dt in (.35,.7)):
                continue
            a[:3]=prior
            state[i,PICKUP_INPUTS.start+4:PICKUP_INPUTS.stop]=(dx/4.,dy/4.,min(mass/12.,1.),swept)
            if not continuing:
                d.events.append(dict(t=tick,kind="wall_sweep",side=int(side),along=int(along),
                                     load=int(d.loads[-1]),mass=round(float(mass),2)))
                self.starts+=1
            self.last[i]=(tick,d.starts,d.loads[-1],along)
            self.pinned+=int(abs(x)>3.39)
            self.ticks+=1


class SideCredit:
    """Training signal from measured pickups and verified goals only.

    IDs never enter the actor. Discounted potential cancels on release,
    spill or the horn, including on a subsequent capture by another robot.
    """
    def __init__(self,n):
        self.held=[set() for _ in range(n)]
        self.active=[False]*n
        self.pending={}
        self.first=self.scored=self.ticks=0

    def prepare(self,pose,cmd,drivers,controlled):
        for i,d in enumerate(drivers):
            p=pose[i]
            x,y=p[0]*8+.53*p[3],p[1]*8+.53*p[2]
            self.active[i]=bool(controlled[i] and d.phase=="collect" and cmd[i,3]>.25
                                and abs(x)>=2.75 and abs(y)<=2.25)
            self.ticks+=int(self.active[i])

    def observe(self,slots,seen,gamma,*,final):
        reward=np.zeros(len(slots),np.float32)
        for i,s in enumerate(slots):
            held=set(s.controller.magazine)
            before=len(self.held[i])
            self.held[i].intersection_update(held)
            if self.active[i]:
                new=held-seen
                self.held[i].update(new)
                self.first+=len(new)
                for ball in new:
                    self.pending[ball]=i
            reward[i]+=.14*((0. if final else gamma*len(self.held[i]))-before)
        for s in slots:
            for ball in s.match_scored_this_step:
                owner=self.pending.pop(ball,None)
                if owner is not None:
                    self.scored+=1
                    reward[owner]+=.05
        return reward

    def report(self):
        return dict(side_first=self.first,side_scored=self.scored,
                    side_intake_robot_s=self.ticks/10)
