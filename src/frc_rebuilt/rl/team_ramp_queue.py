"""Relieve sustained, same-direction return jams on the home BUMP."""
from __future__ import annotations

import math
import numpy as np

from .team_recovery import LANE
from .team_spacing import _closest
from .team_trench import _isolated


def _stalled(driver, xy, tick, radius):
    # Require actual unsuccessful motion, not proximity in a moving convoy.
    if len(driver.path) < 8:
        return False
    rows = driver.path[-8:]
    return (all(r[0]==tick-8+j and r[1]=="return" and math.dist(r[2:4],xy)<radius
                for j,r in enumerate(rows))
            and sum(math.hypot(r[7],r[8]) for r in rows) > 8*.14)


def _nearby(k, member, xy, vel):
    return _closest(xy[k]-xy[member],vel[k]-vel[member],.55) < 1.80


def _no_gain(driver, xy, tick):
    # Allow sideways rocking against FUEL, but never interrupt steady travel.
    rows = driver.path[-15:]
    return (len(rows)==15 and all(
        r[0]==tick-15+j and r[1]=="return" and abs(r[3]-xy[1])<.26
        and abs(r[2]-xy[0])<.44 for j,r in enumerate(rows))
        and sum(math.hypot(r[7],r[8]) for r in rows)>3.)


def _reset_move(p, origin_y, elapsed, *, feedback=False):
    # The front axis in proprio is (p[3],p[2]). Square the nearer end
    # to the BUMP rather than spinning the loaded robot through 180 deg.
    x,y = p[:2]*8
    dx = math.copysign(LANE,x)-x
    error = math.remainder(math.atan2(p[3],p[2]),math.pi)
    # Contact with the BUMP can absorb most of the first six commands.
    # Allow extra ticks only while the chassis still needs clearance.
    retreat = elapsed<(12 if feedback else 6) and y<origin_y+.32
    if feedback and origin_y<=-3.50 and retreat:
        return 0.,.30,0.
    if not retreat and abs(error)<.48 and abs(dx)<.20:
        return None
    # A front corner turning away from the HUB sweeps at most .64 m
    # (match_contacts). Leave the longer rear bumper .73 m either side.
    front_only = x*p[3]<0 and p[2]>0
    inner = 1.25 if front_only else 1.34
    turn = np.clip(error-.78*p[6],-.40,.40) if inner<=abs(x)<=1.72 else 0.
    return np.clip(dx-.55*p[4],-.24,.24),.30 if retreat else 0.,turn


class RampQueue:
    """A local clearance maneuver. No route, load or shooter decisions."""
    def __init__(self, *, assist=False, reset_approach=False, feedback_reset=False):
        self.assist = assist
        self.assisting = False
        self.reset_approach = assist and reset_approach
        self.feedback_reset = self.reset_approach and feedback_reset
        self.failed = {}
        self.resets = 0
        self.resetting = False
        self.aligned_at = None
        self.active = None
        self.previous = None
        self.expired_pair = None
        self.retry = self.starts = self.timeouts = self.ticks = 0

    def report(self):
        result = dict(starts=self.starts,timeouts=self.timeouts,robot_s=self.ticks/10)
        if self.reset_approach:
            result["resets"] = self.resets
        return result

    def apply(self,slots,drivers,pose,cmd,tick,overridden):
        mask = np.zeros(len(drivers),bool)
        self.expired_pair = None
        consecutive = self.previous == tick-1
        self.previous = tick
        # Track failures per stalled leader. A real change of approach
        # rearms it, but rocking or our own short retreat does not.
        for i,(_,x,y) in list(self.failed.items()):
            if (not consecutive or drivers[i].phase!="return" or pose[i,8]*8<=2
                    or abs(pose[i,0]*8-x)>.70 or not -.32<pose[i,1]*8-y<.90):
                del self.failed[i]
        if tick < self.retry or (not self.assist and self.active is None and
                                 sum(d.phase=="return" for d in drivers)<2):
            return mask
        xy,vel = pose[:,:2]*8.,pose[:,4:6]*4.
        eligible = [i for i,d in enumerate(drivers)
                    if d.phase=="return" and not overridden[i] and not slots[i].dumping
                    and not slots[i].controller._feed and max(cmd[i,5:])<=.25]

        def clear(group, assisting=False):
            lead = group[0]
            x,y = xy[lead]
            if not (.94<=abs(x)<=2.30 and -4.05<y<(-2.10 if assisting else -2.52)):
                return False
            if assisting and pose[lead,8]*8<=2:
                return False
            for i in group:
                if (i not in eligible or x*xy[i,0]<=0 or abs(xy[i,0]-x)>1.15
                        or not .60<abs(xy[i,0])<2.63):
                    return False
            if any(xy[b,1]-xy[a,1]<.25 for a,b in zip(group,group[1:])):
                return False
            # An unrelated chassis, especially a shooter in front of the
            # leader, retains its space. Recheck coasting peers each tick.
            for k in range(len(drivers)):
                if k in group:
                    continue
                if any(_nearby(k,i,xy,vel) for i in group):
                    return False
                if (xy[k,1]<y and _closest(xy[k]-xy[lead],
                        vel[k]+np.array([0.,1.2]),.8)<1.48):
                    return False
            return True

        if self.active is None:
            self.assisting = False
            self.resetting = False
            for i in sorted(eligible,key=lambda k:xy[k,1]):
                x,y = xy[i]
                if (not (-3.95<y<-2.6 and .96<=abs(x)<=2.28)
                        or math.hypot(*vel[i])>.32 or not _stalled(drivers[i],xy[i],tick,.17)):
                    continue
                behind = sorted((k for k in eligible if xy[k,1]>y+.25
                                 and abs(xy[k,0]-x)<1.15),key=lambda k:xy[k,1])
                if not behind:
                    continue
                j = behind[0]
                if math.dist(xy[i],xy[j])>=1.40 or not _stalled(drivers[j],xy[j],tick,.30):
                    continue
                # A third returner close behind must brake before the
                # middle robot can unlock. Keep the order for this attempt.
                group = (i,j,*(k for k in behind[1:] if _nearby(k,j,xy,vel)))
                if not clear(group):
                    continue
                self.active = tick,group
                self.starts += 1
                drivers[i].events.append(dict(t=tick,kind="ramp_queue",followers=list(group[1:]),
                                              xy=xy[i].tolist()))
                break
            else:
                if not self.assist:
                    return mask
                # A single loaded robot can also wedge at the approach. Let
                # one stalled follower back off, leaving other traffic alone.
                for i in sorted(eligible,key=lambda k:xy[k,1]):
                    x,y = xy[i]
                    if (not (-3.84<y<-2.12 and 1.<abs(x)<2.12)
                            or vel[i,1]<-.38 or not _no_gain(drivers[i],xy[i],tick)):
                        continue
                    group = (i,*(k for k in eligible if .36<xy[k,1]-y<1.42
                                 and abs(xy[k,0]-x)<.85 and _stalled(drivers[k],xy[k],tick,.30)))
                    if len(group)>2 or (len(group)==1 and y>=-2.52) or not clear(group,True):
                        continue
                    attempts = self.failed.get(i,(0,x,y))[0] if len(group)==1 else 0
                    if attempts>=2:
                        # An isolated, square chassis can also wedge just
                        # past the usual cutoff. Only back straight off it.
                        crest = (self.feedback_reset and -3.65<=y<=-3.50
                                 and abs(abs(x)-LANE)<.18 and abs(pose[i,2])>=.95
                                 and math.hypot(*vel[i])<=.08 and abs(pose[i,6])*6<=.15)
                        if (attempts>2 or not (-3.50<y<-2.62 or crest)
                                or not _isolated(pose,i,x,y,1)):
                            continue
                        self.failed[i] = (3,x,y)
                        self.resetting = True
                        self.aligned_at = None
                        self.resets += 1
                    self.origin_y = y
                    self.active = tick,group
                    self.assisting = True
                    self.starts += 1
                    kind = "ramp_reset" if self.resetting else "ramp_assist"
                    drivers[i].events.append(dict(t=tick,kind=kind,followers=list(group[1:]),
                                                  xy=xy[i].tolist()))
                    break
                else:
                    return mask
        start,group = self.active
        i = group[0]
        timeout = tick-start>=(12 if self.assisting else 18)
        safe = consecutive and clear(group,self.assisting)
        move = None
        if self.resetting:
            if self.aligned_at is None:
                move = _reset_move(pose[i],self.origin_y,tick-start,feedback=self.feedback_reset)
                if self.feedback_reset and self.origin_y<=-3.50 and xy[i,1]<=-3.50:
                    safe = (safe and abs(pose[i,2])>=.95 and abs(abs(xy[i,0])-LANE)<.18
                            and tick-start<12)
                if move is None:
                    self.aligned_at = tick
                else:
                    safe = safe and _isolated(pose,i,*xy[i],1,lateral=move[0]*3.)
            # Allow two additional drive ticks to decelerate out of reverse.
            limit = 20 if self.feedback_reset else 10
            push_ticks = 14 if self.feedback_reset else 12
            timeout = (tick-start>=limit if self.aligned_at is None else tick-self.aligned_at>=push_ticks)
        if timeout or not safe:
            if timeout and safe and len(group)==2:
                # Valid only on this tick. Never signal an interlock abort.
                self.expired_pair = group
            self.timeouts += int(timeout)
            kind = "ramp_assist_end" if self.assisting else "ramp_queue_end"
            if self.resetting:
                kind = "ramp_reset_end"
            elif (self.reset_approach and self.assisting and len(group)==1 and timeout and safe
                  and self.origin_y-xy[i,1]<.12):
                n,x,y = self.failed.get(i,(0,*xy[i]))
                self.failed[i] = (n+1,x,y)
            drivers[i].events.append(dict(t=tick,kind=kind,ticks=tick-start,
                                          timeout=timeout,xy=xy[i].tolist()))
            self.active = None
            self.retry = tick+12
            return mask

        # Translate along the existing lane without spinning a corner into
        # either support. Release on the home downslope. A follower can
        # withdraw only into a free gap with a clear rear approach.
        dx = math.copysign(LANE,xy[i,0])-xy[i,0]
        cmd[i,:3] = move if move is not None else (
            np.clip(dx-.55*pose[i,4],-.24,.24),-.46 if abs(dx)<.32 else -.18,0.)
        for idx,k in enumerate(group[1:],1):
            gap = xy[k,1]-xy[group[idx-1],1]
            room = idx==len(group)-1 or xy[group[idx+1],1]-xy[k,1]>1.70
            if room:
                room = all(_closest(xy[j]-xy[k],vel[j]-np.array([0.,.70]),.7)>=1.42
                           for j in range(len(drivers)) if j not in group[:idx+1])
            cmd[k,:3] = (0.,.28 if gap<1.44 and room and xy[k,1]<.9 else 0.,0.)
        mask[list(group)] = True
        self.ticks += len(group)
        return mask
