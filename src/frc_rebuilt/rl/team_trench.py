"""Opt-in recovery for isolated TRENCH and far BUMP support stalls."""
from collections import deque
import math

import numpy as np

from frc_rebuilt.competition_robot import (
    BLUE_TRENCH_ALLIANCE_EDGE_Y_M as HOME,
    BLUE_TRENCH_NEUTRAL_EDGE_Y_M as NEUTRAL,
    BLUE_TRENCH_CLEAR_X_MAX_M,
    BLUE_TRENCH_CLEAR_X_MIN_M,
)


CENTER = (BLUE_TRENCH_CLEAR_X_MAX_M + BLUE_TRENCH_CLEAR_X_MIN_M) / 2
MIDDLE = (HOME + NEUTRAL) / 2
# Keep folded through the same roof margin used by match_contacts.folding_required.
CLEARANCE = .60


def _isolated(pose, i, x, y, direction, lateral=0.):
    """Check the next second of straight travel against broadcast odometry."""
    for j, p in enumerate(pose):
        if j == i:
            continue
        dx, dy = float(p[0])*8-x, float(p[1])*8-y
        if math.hypot(dx, dy) < 1.75:
            return False
        vx = float(p[4])*4 - lateral
        vy = float(p[5])*4 - 1.25*direction
        t = min(1., max(0., -(dx*vx+dy*vy) / max(.001, vx*vx+vy*vy)))
        if math.hypot(dx+t*vx, dy+t*vy) < 1.45:
            return False
    return True


def _far_stall(history, p):
    # At the far support a collector may only be asking for ~0.1 translation
    # while running the intake. Require a steady load AND heading throughout,
    # so a stationary sweep, active pickup or deliberate hold stays learned.
    if abs(float(p[6])*6) > .20 or math.hypot(*p[4:6])*4 > .08:
        return False
    if any(n != history[-1][5] or math.hypot(c-p[2], s-p[3]) > .14
           for _, _, _, c, s, n, _ in history):
        return False
    mean_drive = sum(row[2] for row in history)/len(history)
    intaking = sum(row[6] for row in history) >= len(history)*.75
    return mean_drive >= .25 or (intaking and mean_drive >= .04)


class TrenchRecovery:
    """One match at 10 Hz. Call after the ordinary team recovery, before PPO."""

    def __init__(self, n, *, inner_bump=False, return_only=False, protect_lip=False,
                 loaded_lip=False):
        self.inner_bump = inner_bump
        self.return_only = return_only
        self.protect_lip = protect_lip
        self.loaded_lip = loaded_lip
        self.braking = [None] * n
        self.braked = [False] * n
        self.tries = [0] * n
        # Allow the usual driver two seconds to free itself before takeover.
        self.history = [deque(maxlen=20) for _ in range(n)]
        self.escape = [None] * n
        self.home_lip = [False] * n
        self.phase = [None] * n
        self.previous = None

    def _approach(self, i, slot, d, pose, action, x, y, tick, busy, contiguous):
        # Ferry 77 and 84. A full-height container cannot follow an intake
        # under the roof when the folding interlock is occupied. Stop the
        # approach before contact. Leave a loaded return and empty exit alone.
        p = pose[i]
        if not (abs(abs(x)-CENTER) <= .40 and HOME-CLEARANCE < y < NEUTRAL+.75):
            self.braked[i] = False
            self.tries[i] = 0
        start = self.braking[i]
        eligible = (d.phase == "collect" and not busy and not slot.dumping
                    and not getattr(slot.controller,"_feed",False)
                    and not slot.controller.compact_feeder_ready and p[8] > 0.
                    and action[3] > .25 and max(action[5:]) <= .25
                    and abs(abs(x)-CENTER) <= .32 and NEUTRAL < y < NEUTRAL+CLEARANCE)
        if start is None:
            if (not eligible or self.braked[i] or y > NEUTRAL+.31
                    or p[2] > -.76 or p[5]*4 > .08 or action[1] >= -.05):
                return False
            self.braking[i] = start = tick
            self.braked[i] = True
            d.events.append(dict(t=tick,kind="trench_brake",xy=(x,y)))
        elif (not eligible or not contiguous or tick-start >= 10
              or y >= NEUTRAL+.53 or action[1] > .15):
            d.events.append(dict(t=tick,kind="trench_brake_end",xy=(x,y),
                                 ticks=tick-start,timeout=tick-start>=10 and y<NEUTRAL+.53))
            self.braking[i] = None
            return False
        action[:3] = (0., .35 if _isolated(pose,i,x,y,1) else 0., 0.)
        return True

    def apply(self, slots, drivers, pose, cmd, tick, overridden):
        """Modify only new overrides and return their additional drive mask."""
        extra = np.zeros(len(self.history), bool)
        contiguous = self.previous == tick-1
        self.previous = tick
        for i, history in enumerate(self.history):
            p, d = pose[i], drivers[i]
            x, y = float(p[0])*8, float(p[1])*8
            far = y > 0.
            trench = abs(abs(x)-CENTER) <= .32
            # Outside of the far ramp, against the inner TRENCH upright.
            # Permit a wider envelope only while backing away from it.
            inner = (self.inner_bump and far and d.phase == "collect"
                     and .95 <= abs(x) < 1.30)
            bump = inner or (far and 1.30 <= abs(x) <= 2.23)
            in_zone = ((trench or bump) and 2.15 < y <= -HOME if far else
                       trench and HOME-CLEARANCE < y < NEUTRAL+CLEARANCE)
            # The return driver gets its own chance to leave the far lip.
            # Collection dwell must not consume that driver's stall budget.
            if not contiguous or (far and self.phase[i] != d.phase):
                history.clear()
                self.escape[i] = None
            self.phase[i] = d.phase
            if self.protect_lip and self._approach(
                    i, slots[i], d, pose, cmd[i], x, y, tick, overridden[i], contiguous):
                history.clear()
                self.escape[i] = None
                extra[i] = True
                continue
            if ((self.return_only and (far or d.phase != "return"))
                    or overridden[i] or slots[i].dumping or max(cmd[i, 5:]) > .25
                    or getattr(getattr(slots[i], "controller", None), "_feed", False)
                    or d.phase not in ("collect", "return", "exit")
                    or (far and d.phase == "exit") or not in_zone):
                history.clear()
                self.escape[i] = None
                continue

            load = int(round(float(p[8])*8))
            if self.escape[i] is None:
                if self.protect_lip and self.tries[i] >= 2:
                    continue
                # Plus 170 and Sprint 241 stalled 3 and 48 mm outside the roof.
                # Match the far lip's 10 cm tolerance only for a loaded return.
                # Require two fresh seconds independent of any collection.
                lip_return = (self.loaded_lip and not self.return_only and d.phase == "return"
                              and load > 2 and cmd[i, 3] <= .25 and NEUTRAL < y <= NEUTRAL+.10)
                if self.home_lip[i] != lip_return:
                    history.clear()
                    self.home_lip[i] = lip_return
                if inner:
                    # Main 73, beside the opposing HUB. Only back down the
                    # neutral slope after a sustained failed intake attempt.
                    detect = (abs(x) >= 1. and -NEUTRAL <= y <= -MIDDLE
                              and cmd[i,3] > .25)
                elif bump:
                    detect = 1.75 <= abs(x) and 2.75 <= y <= -MIDDLE
                elif far:
                    # A loaded chassis can catch the far TRENCH with its
                    # center still on the neutral side of the roof edge.
                    lip = .10 if self.loaded_lip and d.phase == "return" and load > 0 else 0.
                    detect = -NEUTRAL-lip <= y <= -HOME
                else:
                    # Ferry 77 oscillated at -3.00 m with 27 onboard. A
                    # bumper can still be under the roof just outside it.
                    detect = lip_return or HOME <= y <= NEUTRAL + (.10 if self.return_only else 0.)
                if not detect:
                    history.clear()
                    continue
                needed = 30 if inner else 20
                if history.maxlen != needed:
                    history = self.history[i] = deque(maxlen=needed)
                history.append((x, y, math.hypot(*cmd[i, :2]), float(p[2]), float(p[3]),
                                load, bool(cmd[i, 3] > .25)))
                if len(history) < history.maxlen:
                    continue
                # Alternating drive requests can cancel. Require persistent
                # effort and a small footprint, not just low net displacement.
                if (math.hypot(*p[4:6])*4 > .15
                        or max(math.hypot(x-row[0], y-row[1]) for row in history) > .12):
                    continue
                if self.return_only and any(row[5] != load for row in history):
                    continue
                if far or lip_return:
                    if not _far_stall(history, p):
                        continue
                elif sum(row[2] for row in history) < .25*len(history):
                    continue
                direction = -1 if far or y < MIDDLE else 1
                start = tick
            else:
                start, direction, initial = self.escape[i]
                if ((far and load > initial) or (self.return_only and load != initial)
                        or (self.home_lip[i] and (d.phase != "return" or load != initial
                                                  or cmd[i, 3] > .25))):
                    self.escape[i] = None
                    continue
            history.clear()
            # Move away from the support on a BUMP. Never steer across
            # the upright to reach a different lane.
            target = 1.65 if bump else CENTER
            dx = math.copysign(target, x)-x
            trim = max(-.12, min(.12, dx-.5*float(p[4])))
            if tick-start >= 20 or not _isolated(pose, i, x, y, direction, 2.25*trim):
                self.escape[i] = None
                continue
            if self.escape[i] is None:
                self.escape[i] = start, direction, load
                self.tries[i] += 1
                reason = ("trench_lip_stall" if self.return_only or self.home_lip[i] else
                          "inner_bump_stall" if inner else "far_bump_stall" if bump else
                          "far_trench_stall" if far else "trench_stall")
                d.events.append(dict(t=tick, kind="recovery", reason=reason,
                                     xy=(x, y), direction=direction))

            # Do not turn a bumper into the support or try to open the
            # hopper under the roof. Use ordinary field-relative commands.
            cmd[i] = (trim, .55*direction, 0., -1., -1., -1., -1.)
            extra[i] = True
        return extra
