"""Resolve same-direction return merges from shared poses and trip phases.

A loaded robot can ask the team policy about switching sides on flat carpet
when two teammates occupy its approach. A separate short yielding maneuver
protects an aligned robot from an outboard merge. Neither controls the feeder.
"""
from __future__ import annotations

import math
import numpy as np

from frc_rebuilt.rl.match_guards import enabled
from .team_recovery import LANE
from .team_spacing import _closest
from .team_timing import HZ
from .stage_d import MATCH_DURATION_S


def _lateral_clear(i, side, xy, vel, *, split=False):
    # Only cross on the neutral flat. Recheck the next second of coasting
    # teammates every control tick, including a peer leaving the shooting bay.
    x,y=xy[i]
    if not -1.98 < y < 1.95 or vel[i,1] < -1.1 or y+min(0.,vel[i,1])*.42 < -2.03:
        return False
    if side*vel[i,0] < -1.15:
        return False
    if split:
        # Account for coasting during the reversal, including the first
        # few ticks after the driver accepts a wider route change.
        if (abs(x)>2.90 or abs(x+.42*vel[i,0])>3.18 or
                abs(y+.42*vel[i,1])>1.88):
            return False
    elif abs(x)>2.05:
        return False
    travel=np.array([side*min(1.5, max(0., 1.2-side*x)), max(0.,-1.22-y)])
    for j in range(len(xy)):
        if j==i:
            continue
        if _closest(xy[j]-xy[i],vel[j]-travel,1.) < 1.18:
            return False
        if side*xy[j,0]>.50 and -5.85<xy[j,1]<y+1.4:
            return False
    return True


def _offer(i, drivers, xy, vel):
    x,y=xy[i]
    if abs(x)>1.85:
        return None
    side=-1 if x>0 else 1
    peers=[j for j in range(len(xy)) if j!=i]
    # Only suggest a switch when both peers occupy the same approach,
    # including blocked shooting positions. Respect a moving convoy.
    if len(peers)!=2 or not all(
            drivers[j].phase in ("return","shoot") and -side*xy[j,0]>.32
            and -6.55<xy[j,1]<y+1.0 for j in peers):
        return None
    if all(vel[j,1]<-.35 for j in peers) or not _lateral_clear(i,side,xy,vel):
        return None
    return side, float((abs(x)+1.15)/1.45)


def _split_offer(i, slots, drivers, xy, vel, tick):
    """Offer the trailing robot an earlier choice before a loaded three-way merge."""
    left = MATCH_DURATION_S - tick/HZ
    if len(drivers)!=3 or not 13. <= left <= 30.:
        return None
    x,y = xy[i]
    # Start on flat carpet, outside the ordinary switch band. Preserve
    # the existing close-range and fast-convoy decisions.
    if not (1.85 < abs(x) <= 2.60 and abs(y)<=1.25):
        return None
    if any(d.phase!="return" or not 0<=tick-d.starts<=3*HZ
           or len(slots[j].controller.magazine)<15 for j,d in enumerate(drivers)):
        return None
    side = -1 if x>0 else 1
    peers = [j for j in range(3) if j!=i]
    if (not all(-side*xy[j,0]>.32 and -4.5<xy[j,1]<=y-1.35 for j in peers)
            or all(vel[j,1]<-.35 for j in peers)
            or not _lateral_clear(i,side,xy,vel,split=True)):
        return None
    return side, float((abs(x)+1.15)/1.45)


def _after_timeout(i, pair, eligible, drivers, xy, vel, cmd):
    """One chance for the follower to split before the leader reverses."""
    if pair is None or pair[1] != i or pair[0] not in eligible or len(xy)!=3:
        return None
    lead = pair[0]
    x, y = xy[i]
    u, v = xy[lead]
    if (not .25 <= abs(x) <= 1.85 or x*u <= 0 or abs(x-u) > 1.05
            or not -3.17 < v < -2.30 or abs(abs(u)-LANE) > .46
            or y <= v or math.dist(xy[i], xy[lead]) < 1.45
            or any(math.hypot(*vel[k]) > .35 for k in pair) or cmd[lead,1] < .25):
        return None
    side = -1 if x > 0 else 1
    # A teammate leaving the opposite bay can reach the new lane during
    # the switch, even when it is beyond the short-range projection.
    if any(k not in pair and side*xy[k,0] > 0 and d.phase=="exit"
           for k,d in enumerate(drivers)) or not _lateral_clear(i,side,xy,vel):
        return None
    return side, float((abs(x)+1.15)/1.45)


class ReturnTraffic:
    def __init__(self):
        self.allow_split=enabled("FRC_RETURN_SPLIT")
        self.switch=None
        self.yielding=None
        self.retry=0
        self.offered=set()
        self.offers=self.switched=self.cleared=self.yields=self.ticks=0

    def report(self):
        return dict(offers=self.offers, switched=self.switched, cleared=self.cleared,
                    yields=self.yields, robot_s=self.ticks/HZ)

    def apply(self, slots, drivers, traffic, cmd, tick, prior, choose, *, expired_pair=None):
        changed=np.zeros(len(slots),bool)
        xy,vel=traffic.xy,traffic.velocity
        eligible=[i for i,d in enumerate(drivers) if d.phase=="return" and not prior[i]
                  and not slots[i].dumping and not slots[i].controller._feed
                  and max(cmd[i,5:])<=.25 and len(slots[i].controller.magazine)>2]
        if self.switch is None and tick/HZ < MATCH_DURATION_S-10:
            for i in sorted(eligible,key=lambda j:abs(xy[j,0])):
                key=i,drivers[i].starts
                if key in self.offered:
                    continue
                offer=_offer(i,drivers,xy,vel)
                split=False
                if offer is None and self.allow_split:
                    offer=_split_offer(i,slots,drivers,xy,vel,tick)
                    split=offer is not None
                after_queue = offer is None and expired_pair is not None
                if after_queue:
                    offer = _after_timeout(i,expired_pair,eligible,drivers,xy,vel,cmd)
                if offer is None:
                    continue
                self.offered.add(key)
                self.offers+=1
                side,cost=offer
                accepted=bool(choose(i,side,cost))
                event = dict(t=tick,kind="return_side",side=side,
                             accepted=accepted,cost=round(cost,2))
                if after_queue:
                    event["after_queue"] = True
                if split:
                    event["triple_split"] = True
                drivers[i].events.append(event)
                if accepted:
                    self.switch=i,side,tick,drivers[i].starts,split
                    self.switched+=1
                break
        if self.switch is not None:
            i,side,start,trip,split=self.switch
            x,y=xy[i]
            valid=(i in eligible and tick-start<(32 if split else 26) and drivers[i].starts==trip
                   and _lateral_clear(i,side,xy,vel,split=split))
            clear=bool(valid and side*x>=1.05)
            if valid:
                # The normal actor already ran with the old handoff this tick.
                # Keep the lateral command through the instant of crossing.
                cmd[i,0]=side*np.clip(1.25-side*x-.23*side*vel[i,0],.19,.74)
                cmd[i,1]=np.clip(.8*max(0.,-1.24-y)-.24*vel[i,1],0.,.42)
                changed[i]=True
                eligible.remove(i)
            if clear:
                # Re-enter the frozen return actor at the measured crossing
                # pose. Its lane choice depends on the normalized handoff x.
                drivers[i].handoff_x=float(x/8.)
                self.cleared+=1
            if clear or not valid:
                drivers[i].events.append(dict(t=tick,kind="return_side_end",clear=clear,
                                              ticks=tick-start))
                self.switch=None
        if self.yielding is None and tick>=self.retry:
            pair=self._merge(eligible,xy,vel,cmd)
            if pair is not None:
                lead,i=pair
                self.yielding=lead,i,tick
                self.yields+=1
                drivers[i].events.append(dict(t=tick,kind="merge_yield",peer=lead))
        if self.yielding is not None:
            lead,i,start=self.yielding
            x,y=xy[i]
            if (tick-start>=12 or i not in eligible or lead not in eligible
                    or not -2.4<y<.5 or xy[lead,1]<y-1.32 or xy[lead,1]>y+1.
                    or x*xy[lead,0]<=0 or abs(x)<2.0
                    or not self._rear_clear(i,lead,xy,vel)):
                self.yielding=None
                self.retry=tick+15
                drivers[i].events.append(dict(t=tick,kind="merge_yield_end",ticks=tick-start))
            else:
                # Cancel the inward component and let the aligned peer
                # through. Back off only while the adjacent lane is clear.
                cmd[i,:2]=(0., .24 if y-xy[lead,1]<.40 else 0.)
                changed[i]=True
        self.ticks+=int(changed.sum())
        return changed

    @staticmethod
    def _rear_clear(i,lead,xy,vel):
        return all(_closest(xy[j]-xy[i],vel[j]-np.array([0.,.65]),.85)>=1.4
                   for j in range(len(xy)) if j not in (i,lead))

    def _merge(self,eligible,xy,vel,cmd):
        for lead in eligible:
            x,y=xy[lead]
            if abs(abs(x)-LANE)>.34 or not -2.45<y<.3 or vel[lead,1]>.45:
                continue
            for i in eligible:
                u,v=xy[i]
                if (i==lead or u*x<=0 or not 2.12<abs(u)<3.32 or not -2.35<v<.3
                        or abs(y-v)>.87 or not .65<abs(u-x)<1.94):
                    continue
                if (math.copysign(1.,x)*cmd[i,0]<-.15
                        and self._rear_clear(i,lead,xy,vel)):
                    return lead,i
        return None
