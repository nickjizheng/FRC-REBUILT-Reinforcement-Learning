"""Protect the hopper and intake at the far TRENCH uprights."""

from collections import deque
import math
import numpy as np

from frc_rebuilt.competition_robot import BLUE_TRENCH_CLEAR_X_MIN_M, CAD_HORIZONTAL_RETRACT_M
from frc_rebuilt.rl.match_guards import enabled
from .team_trench import NEUTRAL, _isolated


def _corner_risk(p, x, y, extension):
    # Only a fast diagonal sweep from the BUMP side toward the inner edge.
    # A straight trench transit, slow pickup or turn in place stays learned.
    side = math.copysign(1., x)
    vx, vy, omega = float(p[4])*4, float(p[5])*4, float(p[6])*6
    if not (abs(x) < 2.4511 and side*vx > .35 and vy > .5
            and math.hypot(vx,vy) > 1. and abs(omega) > .4
            and p[2] > .35 and side*p[3] > .20):
        return False
    # Project the fixed inner CAD corner into the moving hopper frame.
    # The front board reaches .525 m forward and .360 m sideways. Hold
    # current extension over three drive decisions, allowing 20 mm margin.
    retract = CAD_HORIZONTAL_RETRACT_M * (1.-extension)
    if retract >= .10:
        return False
    heading = math.atan2(p[2], p[3])
    for dt in (.1,.2,.3):
        dx,dy = side*2.4511-x-vx*dt, 3.048-y-vy*dt
        angle = heading + omega*dt
        c,s = math.cos(angle),math.sin(angle)
        if .20 < c*dx+s*dy < .545-retract and abs(c*dy-s*dx) < .38:
            return True
    return False


def _front_gap(p):
    # Project the closest point on the post's neutral face into the intake
    # frame. The pickup shaft is 0.493 m ahead of the chassis origin.
    x,y = float(p[0])*8, float(p[1])*8
    if not (2.45 <= y < -NEUTRAL and p[2] > .35):
        return None
    edge = min(BLUE_TRENCH_CLEAR_X_MIN_M,max(2.4511,abs(x)))
    dx,dy = math.copysign(edge,x)-x, -NEUTRAL-y
    forward = float(p[3])*dx+float(p[2])*dy
    sideways = float(p[3])*dy-float(p[2])*dx
    if .20 < forward < .55 and abs(sideways) < .25:
        return forward
    return None


def _side_strike(p, x, y, action, extension):
    """A sideways collection sweep into either edge of a far upright."""
    if not (2.0 < y < 2.85 and extension >= .68):
        return False
    # Approach the post from the BUMP or from the outside trench lane.
    edge = math.copysign(min(BLUE_TRENCH_CLEAR_X_MIN_M, max(2.4511, abs(x))), x)
    dx = edge-x
    if not dx:
        return False
    toward = math.copysign(1., dx)
    vx, vy, omega = float(p[4])*4, float(p[5])*4, float(p[6])*6
    if (toward*p[3] <= .80 or p[2] <= .05 or toward*vx <= .55
            or vy <= -.32 or abs(omega) <= .30
            or toward*action[0] <= .18 or action[1] <= -.23):
        return False
    # Project the measured corner across the braking interval. Include 4 cm
    # around the rotating board for the step between two odometry readings.
    front = .525 - CAD_HORIZONTAL_RETRACT_M * (1.-extension)
    yaw = math.atan2(p[2], p[3])
    for dt in (.15, .20, .25, .30):
        u, v = dx-vx*dt, 3.048-y-vy*dt
        c, s = math.cos(yaw+omega*dt), math.sin(yaw+omega*dt)
        if .26 < c*u+s*v < front+.045 and abs(c*v-s*u) < .40:
            return True
    return False


class PostClearance:
    """Match-local mechanical correction based on measured pose and prior commands."""

    def __init__(self,n, *, protect_corner=False):
        self.protect_corner = protect_corner
        self.protect_side = enabled("FRC_UPRIGHT_CLEARANCE")
        self.side_start = [None]*n
        self.side_rearm = [0]*n
        self.side_starts = self.side_ticks = self.side_retreated = 0
        self.corner_ticks = [0]*n
        self.braked = [False]*n
        self.corner_starts = self.corner_total = 0
        self.contacts = [deque(maxlen=6) for _ in range(n)]
        self.active = [None]*n
        self.next_tick = [0]*n
        self.previous = None
        self.starts = self.ticks = self.timeouts = 0

    def report(self):
        result = dict(starts=self.starts,robot_s=self.ticks/10,timeouts=self.timeouts)
        if self.protect_corner:
            result.update(corner_starts=self.corner_starts,corner_robot_s=self.corner_total/10)
        if self.protect_side:
            result.update(upright_starts=self.side_starts, upright_robot_s=self.side_ticks/10,
                          upright_retreat_s=self.side_retreated/10)
        return result

    def _side_brake(self, i, d, slot, pose, action, x, y, tick, allowed, contiguous):
        start = self.side_start[i]
        eligible = allowed and action[3] > .25 and 2.0 < y < -NEUTRAL
        if start is not None:
            if (not contiguous or not eligible or tick-start >= 4
                    or action[1] <= -.30 or pose[i,5]*4 < -.55):
                self.side_start[i] = None
                d.events.append(dict(t=tick,kind="upright_end",ticks=tick-start))
                return False
        elif (not eligible or self.corner_ticks[i] or tick < self.side_rearm[i]
              or not _side_strike(pose[i],x,y,action,slot.controller.container_extension)):
            return False
        else:
            self.side_start[i] = tick
            self.side_rearm[i] = tick+12
            self.side_starts += 1
            d.events.append(dict(t=tick,kind="upright_brake",xy=(x,y)))
        # Cancel the transverse sweep and yaw. Only ask for a short motion
        # away from the post if the existing teammate forecast permits it.
        retreat = _isolated(pose,i,x,y,-1)
        action[:3] = (0., -.40 if retreat else 0., 0.)
        self.side_ticks += 1
        self.side_retreated += int(retreat)
        return True

    def _brake(self, i, d, slot, p, action, x, y, tick, allowed, contiguous):
        # Require a fresh approach before rearming, even if the drive
        # keeps requesting the same maneuver after the three-tick cap.
        if y < 1.65 or abs(abs(x)-2.4511) > 1.4:
            self.braked[i] = False
        elapsed = self.corner_ticks[i]
        eligible = (allowed and 1.65 < y < -NEUTRAL and action[3] > .25
                    and p[5] >= 0 and action[1] >= 0)
        if elapsed:
            if not eligible or not contiguous or elapsed >= 3:
                d.events.append(dict(t=tick,kind="corner_brake_end",xy=(x,y),ticks=elapsed))
                self.corner_ticks[i] = 0
                return False
        elif (not eligible or self.braked[i] or tick < self.next_tick[i]
              or not _corner_risk(p,x,y,slot.controller.container_extension)):
            return False
        else:
            self.braked[i] = True
            self.corner_starts += 1
            d.events.append(dict(t=tick,kind="corner_brake",xy=(x,y)))
        # Stop in place, even with a teammate alongside. No forced reverse,
        # no change to intake, fold interlock, feeder, or shooter commands.
        action[:3] = 0.
        self.corner_ticks[i] += 1
        self.corner_total += 1
        return True

    def apply(self,slots,drivers,pose,cmd,tick,overridden):
        mask = np.zeros(len(drivers),bool)
        contiguous = self.previous == tick-1
        self.previous = tick
        for i,(d,s,p) in enumerate(zip(drivers,slots,pose,strict=True)):
            x,y = float(p[0])*8,float(p[1])*8
            load = int(round(float(p[8])*8))
            state = self.active[i]
            history = self.contacts[i]
            allowed = (not overridden[i] and d.phase=="collect" and not s.dumping
                       and not s.controller._feed and max(cmd[i,5:]) <= .25)
            if state is None:
                if not contiguous:
                    history.clear()
                if self.protect_side and self._side_brake(
                        i,d,s,pose,cmd[i],x,y,tick,allowed,contiguous):
                    history.clear()
                    mask[i] = True
                    continue
                if self.protect_corner and self._brake(
                        i,d,s,p,cmd[i],x,y,tick,allowed,contiguous):
                    history.clear()
                    mask[i] = True
                    continue
                gap = _front_gap(p) if allowed and tick >= self.next_tick[i] else None
                if gap is None or cmd[i,3] <= .25:
                    history.clear()
                    continue
                history.append(load)
                # Six pose samples, no gain, and sustained turning in the
                # five preceding applied commands. Never inspect a future
                # sample or change a command already credited to PPO.
                if (len(history)<6 or len(set(history))>1 or gap>=.47 or p[5]<-.10
                        or len(d.path)<5 or any(row[0]!=tick-j for j,row in enumerate(
                            reversed(d.path[-5:]),1))
                        or sum(abs(row[9]) for row in d.path[-5:])<2.
                        or not _isolated(pose,i,x,y,-1)):
                    continue
                history.clear()
                self.active[i] = (tick,load)
                self.starts += 1
                d.events.append(dict(t=tick,kind="post_clear",xy=(x,y),load=load,gap=gap))
            else:
                start,initial = state
                timeout = tick-start >= 12
                if (not contiguous or not allowed or timeout or load!=initial
                        or not 2.20 < y < -NEUTRAL or not _isolated(pose,i,x,y,-1)):
                    self.active[i] = None
                    self.next_tick[i] = tick+10
                    self.timeouts += int(timeout)
                    d.events.append(dict(t=tick,kind="post_clear_end",xy=(x,y),
                                         ticks=tick-start,timeout=timeout,load=load))
                    continue
            # Stow through the existing joints, stop turning and back away
            # along the field axis. No lateral sweep across either upright.
            cmd[i] = (0.,-.50,0.,-1.,-1.,-1.,-1.)
            mask[i] = True
            self.ticks += 1
        return mask
