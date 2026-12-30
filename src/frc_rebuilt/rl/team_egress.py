"""Optional later-cycle TRENCH versus BUMP decision for a shared PPO policy."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import numpy as np

from .cycle_v2 import CyclePhase
from .team_recovery import LANE, _move
from .team_trench import CENTER, HOME, NEUTRAL, CLEARANCE
from .team_timing import MATCH_FRAMES

BRAKE_AHEAD = 1.86


def _waiting_at_mouth(lane, peers):
    # The last guided pose still has to clear a teammate ahead of it.
    # A fast passer should not invalidate a choice several seconds away.
    return any(abs(px-lane)<1.15 and -1.86<=py<NEUTRAL+CLEARANCE+BRAKE_AHEAD
               and math.hypot(vx,vy)<.30 for px,py,vx,vy in peers)


def _busy(lane,peers):
    # Check both the current position and a short odometry projection.
    return any(abs(x+dt*vx-lane)<1.15 and -5.32<y+dt*vy<-1.86
               for x,y,vx,vy in peers for dt in (0.,.65))


def _path_blocked(x,y,tx,ty,peers):
    dx,dy = tx-x,ty-y
    for px,py,vx,vy in peers:
        for dt in (0.,.5):
            rx,ry = px+dt*vx-x,py+dt*vy-y
            u = min(1.,max(0.,(rx*dx+ry*dy)/max(.01,dx*dx+dy*dy)))
            if math.hypot(rx-u*dx,ry-u*dy)<1.18:
                return True
    return False


@dataclass
class Exit:
    start: int
    choice: bool
    lane: float
    crossing: bool = False
    fallback: bool = False
    blocked_ticks: int = 0
    last_blocked: int = -1
    mouth_abort: int | None = None
    reoffered_at: int | None = None


def _stalled_bump(e, driver, tick, x, y, pose, peers):
    """Revisit only a refused route or a transient mouth obstruction."""
    if (e.reoffered_at is not None or e.crossing or tick-e.start < 50
            or tick >= MATCH_FRAMES-60 or getattr(driver,"release_clock",None) is None
            or (e.choice and (not e.fallback or e.mouth_abort is None
                              or tick-e.mouth_abort < 24))):
        return False
    # Slow on flat carpet outside the BUMP. Avoid redirecting a moving
    # chassis, a normal ramp approach or a robot already under the roof.
    if (not (2.25 < abs(x) < 3.42 and -6.32 < y < -5.16)
            or math.hypot(pose[4], pose[5])*4 > .30 or abs(pose[6])*6 > .32
            or any(math.hypot(px-x,py-y)<1.30 for px,py,_,_ in peers)):
        return False
    path = getattr(driver,"path",())
    return len(path)>=8 and all(
        row[0]==tick-j and row[1]=="exit" and math.hypot(row[2]-x,row[3]-y)<.21
        for j,row in enumerate(reversed(path[-8:]),1))


class Egress:
    """Choose at departure, with an optional second offer after a stall."""
    def __init__(self,n,*,check_mouth=False,check_fold=False,oncoming=False):
        self.active = [None]*n
        self.check_mouth = check_mouth
        self.deferred = set()
        self.mouth_blocks = 0
        self.check_fold = check_fold
        self.reoffer = (os.getenv("FRC_TRENCH_REOFFER")=="1" and check_mouth and check_fold)
        self.reoffers = 0
        self.fold_blocks = 0
        self.oncoming = oncoming
        self.oncoming_offers = self.oncoming_trench = 0
        self.decisions = self.trench = self.fallback = self.servo = 0
        self.times = {"trench":[], "bump":[]}

    def report(self):
        result = dict(choices=self.decisions,selected_trench=self.trench,fallbacks=self.fallback,
                      guided_robot_s=self.servo/10,completed_s=self.times)
        if self.check_mouth:
            result["mouth_blocks"] = self.mouth_blocks
        if self.check_fold:
            result["fold_blocks"] = self.fold_blocks
        if self.reoffer:
            result["reoffers"] = self.reoffers
        if self.oncoming:
            result.update(oncoming_offers=self.oncoming_offers,oncoming_trench=self.oncoming_trench)
        return result

    def apply(self,coord,slots,drivers,pose,cmd,tick,*,defer=None):
        held = np.zeros(len(drivers),bool)
        xy = pose[:,:2]*8.
        velocities = pose[:,4:6]*4.
        reserved = {e.lane for e in self.active if e and e.choice and not e.fallback}
        for i,(slot,d) in enumerate(zip(slots,drivers,strict=True)):
            e = self.active[i]
            x,y = map(float,xy[i])
            if d.phase != "exit":
                if e and d.phase=="collect":
                    actual = "trench" if abs(x)>2.72 else "bump"
                    elapsed = (tick-e.start)/10
                    self.times[actual].append(elapsed)
                    d.events.append(dict(t=tick,kind="exit_complete",route=actual,seconds=elapsed))
                self.active[i] = None
                self.deferred.discard(i)
                continue
            if defer is not None and defer[i]:
                continue
            if (not d.handoffs or slot.cycle_v2.phase is not CyclePhase.LEAVE
                    or slot.dumping or slot.controller._feed or max(cmd[i,5:]) > .25):
                continue
            peers = [(*xy[j],*velocities[j]) for j in range(len(xy)) if j!=i]
            retry = (self.reoffer and e is not None
                     and _stalled_bump(e,d,tick,x,y,pose[i],peers))
            if e is None or retry:
                # A small retained load can travel through the trench only
                # when it clears the swept volume. Require the actual fold
                # below, even after the route choice has already been made.
                fast = getattr(d, "release_clock", None) is not None
                if (y>HOME-CLEARANCE-.12 or abs(x)<.55
                        or len(slot.controller.magazine) > (2 if fast else 0)
                        or (fast and not slot.controller.compact_feeder_ready)):
                    continue
                lane = math.copysign(CENTER,x)
                bump = math.copysign(LANE,x)
                if (lane in reserved or _busy(lane,peers)
                        or _path_blocked(x,y,lane,-5.50,peers)):
                    continue
                if self.check_mouth and _waiting_at_mouth(lane,peers):
                    if not retry and i not in self.deferred:
                        self.deferred.add(i)
                        self.mouth_blocks += 1
                        d.events.append(dict(t=tick,kind="trench_mouth_busy",lane=lane))
                    # Leave the original BUMP drive active while the route
                    # is unavailable. Do not sample a masked-off decision.
                    continue
                busy = _busy(bump,peers)
                turn = math.atan2(float(pose[i,3]),float(pose[i,2]))
                # A weak travel cost prior. It can be overturned by the
                # residual actor; give both choices nonzero sampling support.
                benefit = abs(x-bump)-abs(x-lane)
                # A returning teammate occupying the near BUMP can erase its
                # distance advantage. Keep the actual distance in the PPO
                # features and let the actor choose either eligible route.
                conflict = self.oncoming and any(
                    j!=i and peer.phase=="return" and abs(xy[j,0]-bump)<.85
                    and -4.70<xy[j,1]<-.80 and velocities[j,1]<=.10
                    for j,peer in enumerate(drivers))
                travel = max(0.,benefit) if conflict else benefit
                prior = float(np.clip(travel*1.10+.95*busy-.2*abs(turn),-2.,2.))
                yes = coord.choose_exit(i,prior,benefit,busy)
                # Count one decision per actor call. Keep the first offer's
                # timestamp for route duration, resetting only the servo timer.
                self.active[i] = e = Exit(e.start if retry else tick,yes,lane,
                                           reoffered_at=tick if retry else None)
                self.decisions += 1
                self.trench += int(yes)
                d.events.append(dict(t=tick,kind="exit_choice",trench=yes,prior=prior,
                                     x=x,y=y,busy=bool(busy)))
                if retry:
                    self.reoffers += 1
                    d.events[-1]["reoffer"] = True
                if conflict:
                    self.oncoming_offers += 1
                    self.oncoming_trench += int(yes)
                    d.events[-1]["oncoming"] = True
                if yes:
                    reserved.add(lane)
            if not e.choice or e.fallback:
                continue
            p = pose[i]
            dx = e.lane-x
            yaw = math.atan2(float(p[3]),float(p[2]))
            # Fold before the leading edge reaches the roof. The simulator's
            # contact, slew, clearance and deployment checks remain in force.
            folded = max(slot.controller.container_extension,slot.controller.intake_extension)<.05
            blocked = any(abs(px-e.lane)<1.05 and 0<py-y<BRAKE_AHEAD for px,py,_,_ in peers)
            mouth = self.check_mouth and not e.crossing and _waiting_at_mouth(e.lane,peers)
            # The hopper can be empty while the intake still holds a FUEL.
            # Give transient obstructions a full second to roll clear. Keep
            # the interlock intact and only abandon a route on open carpet.
            if (self.check_fold and not e.crossing and not folded and
                    not slot.controller.compact_feeder_ready):
                e.blocked_ticks = e.blocked_ticks+1 if e.last_blocked==tick-1 else 1
                e.last_blocked = tick
            else:
                e.blocked_ticks = 0
            fast = getattr(d, "release_clock", None) is not None
            fold_blocked = e.blocked_ticks >= (6 if fast else 11)
            if (not e.crossing and folded and abs(dx)<.105 and abs(yaw)<.13
                    and abs(p[4])<.06 and y>=-6.42 and not blocked and not mouth):
                e.crossing = True
            age = tick-(e.start if e.reoffered_at is None else e.reoffered_at)
            if ((mouth or fold_blocked or age>=42 or (age>=12 and _busy(e.lane,peers)))
                    and y<HOME-CLEARANCE-.23):
                # Only back on open carpet may the normal exit controller
                # take over. Never issue a cross-field command under the roof.
                e.fallback = True
                self.fallback += 1
                if mouth:
                    e.mouth_abort = tick
                    self.mouth_blocks += 1
                    d.events.append(dict(t=tick,kind="trench_mouth_abort",lane=e.lane))
                elif fold_blocked:
                    self.fold_blocks += 1
                    d.events.append(dict(t=tick,kind="trench_fold_blocked",lane=e.lane,
                                         seconds=(e.blocked_ticks-1)/10))
                d.events.append(dict(t=tick,kind="exit_fallback",x=x,y=y))
                continue
            if y >= NEUTRAL+CLEARANCE:
                continue
            cmd[i] = (0.,0.,0.,-1.,-1.,-1.,-1.)
            if e.crossing or y>=HOME-CLEARANCE:
                # A folded chassis is 0.86 m wide in a 1.28 m passage.
                # Hold aim in the slot, retaining a margin at each support.
                cmd[i,0] = np.clip(1.35*dx-.72*p[4],-.18,.18)
                cmd[i,2] = np.clip(yaw-.72*p[6],-.14,.14)
                if folded and not blocked and abs(dx)<.18 and abs(yaw)<.23:
                    cmd[i,1] = .90
            else:
                # Finish yaw inside the side wall's turning envelope, then
                # slide the folded chassis into the narrower roof corridor.
                turning = abs(yaw)>.12 or abs(p[6])>.12
                align = math.copysign(3.05,x) if turning else e.lane
                cmd[i,:3] = _move(p,align,-5.50,[q[:2] for q in peers],face=True)
                limit = .63*math.sqrt(abs(yaw))
                cmd[i,2] = np.clip(cmd[i,2],-limit,limit)
            held[i] = True
            self.servo += 1
        return held
