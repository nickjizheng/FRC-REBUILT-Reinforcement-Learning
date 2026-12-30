"""Camera-based receive candidates from short, causal teammate messages.

Radio packets contain only sender, measured launch count, commanded lane and
time. They are soft evidence. No landing, FUEL ID or privileged map is read.
"""
from dataclasses import dataclass
import math

from .home_fuel import visible_targets, pass_view


@dataclass(frozen=True)
class Message:
    sender: int
    aim: tuple[float,float]
    count: int
    tick: int

    @property
    def bank(self):
        return self.aim,self.count,self.tick


class TeamRadio:
    strategic = False
    def __init__(self):
        self.messages = {}
        self.looked = {}
        self.claims = {}
        self.sent = 0
        self.late = 0
        self.confirmed = 0
        self.looks = 0

    def send(self, sender, aim, count, tick):
        if not count or aim is None:
            return
        x,y = map(float,aim)
        if not math.isfinite(x+y) or y>=0 or count<0:
            raise ValueError("Invalid blue pass announcement")
        key = sender, x>=0
        old = self.messages.get(key)
        if old and tick<=old.tick:
            return
        self.sent += count
        if old and tick-old.tick<=10 and math.dist(old.aim,(x,y))<.25:
            count += old.count
        self.messages[key] = Message(sender,(x,y),count,tick)

    def transmit(self, slots, tick):
        for i,slot in enumerate(slots):
            count = len(slot.match_ferry_fired_this_step)
            if count:
                controller = slot.controller
                aim = controller.last_aim_solution or {}
                target = aim.get("target_xy") if aim.get("mode")=="ferry" else None
                # A physical release can arrive after the driver changes
                # modes. Bound this fallback to the roller transit window
                # plus one control period. Never reuse an older volley.
                if target is None and getattr(controller,"last_ferry_feed_xy",None) is not None:
                    if slot.clock_s <= controller._ferry_release_until + .100001:
                        target = controller.last_ferry_feed_xy
                        self.late += count
                self.send(i,target,count,tick)

    def claim(self, robot, tick, target):
        self.claims[robot] = (tick,target)

    def recent(self, robot, tick):
        """Muzzle reports available before deciding to keep collecting.

        Match the existing sent and age scales. These are peer launch
        counts, never a claim about what has actually landed or remains.
        """
        peers = [m for m in self.messages.values()
                 if m.sender != robot and 0 <= tick - m.tick <= 80]
        if not peers:
            return 0., 0.
        return min(1., sum(m.count for m in peers) / 64), (tick-max(m.tick for m in peers))/500

    def available(self, robot, tick, target):
        return all(i==robot or tick-when>=40 or
                   math.hypot(t.x-target.x,t.y-target.y)>=1.10
                   for i,(when,t) in self.claims.items())

    def select(self, robot, tick, s, image, *, empty):
        """Return a visible patch, a lane cue and an optional short look.

        The learned policy can reject both. Long-lived messages can only
        support a real visible patch, never a blind cross-court drive.
        """
        self.claims.pop(robot,None)
        peers=[m for m in self.messages.values()
               if m.sender!=robot and 0<=tick-m.tick<=450]
        best, cue, value = None, None, 0.
        for target, score in visible_targets(s,image):
            if not self.available(robot,tick,target):
                continue
            # A rolling pass can end at the driver wall. Compare its lateral
            # lane, then let current camera mass and travel cost dominate.
            def support(m):
                return (max(0.,1-abs(m.aim[0]-target.x)/1.55) *
                        (1-(tick-m.tick)/451) * min(1.,m.count/16))
            m=max(peers,key=support,default=None)
            confidence=support(m) if m else 0.
            score *= 1+.40*confidence
            if score>value:
                best, cue, value=target, m if confidence else None, score
        if best:
            self.confirmed += int(cue is not None)
            return best, cue, None
        if empty:
            for m in sorted(peers,key=lambda m:(m.tick,m.count),reverse=True):
                if tick-m.tick>80 or self.looked.get((robot,m.sender),-1)>=m.tick:
                    continue
                look=pass_view(s,m.aim,None)
                if look and self.available(robot,tick,look):
                    self.looked[robot,m.sender]=m.tick
                    self.looks+=1
                    return None,m,look
        return None,None,None

    def report(self):
        return dict(announced=self.sent,late_announced=self.late,
                    visible_offers=self.confirmed,look_offers=self.looks)


class Relay(TeamRadio):
    """Soft priors for short passes to a teammate with time and hopper space."""
    strategic = True

    @staticmethod
    def side(s):
        x = float(s[0])*8
        # solve_ferry uses the rear-mounted shooter's bearing at midfield.
        return math.copysign(1., x if abs(x)>.2 else -float(s[3]))

    def support(self, robot, tick, target):
        # Only the lane survives roll-out. Do not infer an actual landing.
        return max((max(0.,1-abs(m.aim[0]-target.x)/1.4) *
                    (1.-(tick-m.tick)/250) * min(1.,m.count/12)
                    for m in self.messages.values()
                    if m.sender != robot and 0 <= tick-m.tick < 250), default=0.)

    def adjustment(self, kind, state, i, features, tick, parity, after_pause):
        from .shift_timing import CHANNELS, prep_ticks, window
        if kind not in ("leave","ferry","home"):
            return 0.
        f = dict(zip(CHANNELS,map(float,features),strict=True))
        if not f["announced"]:
            return 0.
        if kind=="home":
            # On a closed top-up, sent is the fresh message support for
            # this specific visible target. Leave time to settle again.
            return (1.3*f["sent"]*min(1.,f["patch"]*3)
                    if f["wait"]>0 and f["sweep_slack"]>0 else 0.)
        if kind=="ferry" and f["sent"]>0:
            return -.8  # Review after the first burst, keep the refill budget.
        eta=10*f["return"]
        delay=prep_ticks(tick,parity,eta,after_pause=after_pause)
        if delay<0:
            return 0.
        wait,_=window(tick+delay,parity,after_pause=after_pause)
        # No incentive to abandon a productive pickup to spend a long
        # staging interval parked. Preserve the measured 1.3/s refill cost.
        load=f["load"]*64
        if wait < eta+1.25+1.6+12/14+12/1.3 or delay>25 or load<34:
            return -1. if kind=="ferry" else 0.
        side=self.side(state[i])
        busy=any(m.aim[0]*side>0 and 0<=tick-m.tick<=60 for m in self.messages.values())
        receiver=False
        for j,p in enumerate(state):
            if j==i:
                continue
            busy |= bool(p[17]>.5 and self.side(p)==side)
            if p[0]*side*8<.65 or not 0 < p[8]*64 <= 50:
                continue
            if p[16]>.5 or (p[15]>.5 and p[1]*8<-.5):
                receiver=True
        if busy or not receiver:
            return -1.75 if kind=="ferry" else 0.
        return 1.5 if kind=="ferry" else .85*min(1.,(load-34)/12)
