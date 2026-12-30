"""Local, field-centric recovery for collisions after a team return.

A parked robot may lose its turning clearance when a teammate pushes it.
Use measured pose, muzzle count, clock and teammate positions only. No
changes to physics, launch eligibility, custody or reward are made here.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os

import numpy as np

from . import stage_d
from .cycle_v2 import CyclePhase
from .team_spacing import _closest

LANE = 1.52
# Home tower uprights x [-.16, .74] behind y -7.16. Allow the same swept
# corner as home_fuel, plus a little room for braking at the walls.
TOWER_LEFT, TOWER_RIGHT, TOWER_FRONT = -.90, 1.48, -6.42
HOLD = (0., 0., 0., -1., 1., -1., -1.)


def _trial(out, index, name):
    first = index - (index - 3) % 8
    marker = out / f"{name}_{first:04}.json"
    if index < 3 or not marker.is_file():
        return False
    if json.loads(marker.read_bytes()) != dict(version=1, first_index=first):
        raise ValueError("Invalid ramp exit trial")
    return True


def crest_trial(out, index):
    return _trial(out,index,"exit_crest")


def loaded_turn_trial(out,index):
    return _trial(out,index,"loaded_turn")


def tight_turn(x, y):
    return (y < -7.44 or abs(x) > 3.24 or
            (y < TOWER_FRONT and TOWER_LEFT < x < TOWER_RIGHT))


def _near(x, y, peers):
    return min((math.hypot(x-px, y-py) for px, py in peers), default=10.)


def _lane(x, y, peers, avoid=None):
    def cost(lane):
        # Prefer the near bump unless the approach is occupied. Do not
        # switch sides across the tower before coming forward.
        clearance = min((abs(px-lane) for px, py in peers if -5.95 < py < -2.7), default=4.)
        return (abs(x-lane) + 4.5*max(0., 1.3-clearance)
                + (3.8 if lane == avoid else 0.))
    return min((LANE, -LANE), key=cost)


def _parking(x, y, peers, *, avoid=()):
    """Find space to rotate and feed, favoring a short translation."""
    candidates = [(side*px, py) for side in (1,-1)
                  for px, py in ((1.60,-5.54), (2.75,-5.94), (.45,-6.04), (2.02,-6.81))]
    if avoid:
        # A tilt correction needs a different support point. Do not trade
        # a blocked shot for a target occupied or reserved by another robot.
        candidates = [g for g in candidates if _near(*g, peers) >= 1.3 and _near(*g, avoid) >= .75]
        if not candidates:
            return None
    def cost(goal):
        gx, gy = goal
        d = math.hypot(x-gx, y-gy)
        gap = _near(gx, gy, peers)
        # In a stalled dump require an actual change of stance.
        return (d + 5*max(0., 1.55-gap) + 6*max(0., .85-d)
                + (.8 if x*gx < 0 else 0.) + (.5 if gy < -6.4 else 0.))
    return min(candidates, key=cost)


def _clip(v, limit=.65):
    return max(-limit, min(limit, v))


def _move(p, gx, gy, peers, *, face=False):
    x, y = float(p[0])*8, float(p[1])*8
    dx, dy = gx-x, gy-y
    heading = math.atan2(float(p[3]), float(p[2]))
    near_tower = y < TOWER_FRONT and TOWER_LEFT < x < TOWER_RIGHT
    if y < TOWER_FRONT and (near_tower or x*gx < 0 or TOWER_LEFT < gx < TOWER_RIGHT):
        # First slide clear of the upright, without rotating a corner into it.
        edge = 1.61 if x > .29 else -1.05
        dx = edge-x if near_tower else 0.
        dy = max(dy, -5.92-y)
    elif y > -5.06 and abs(dx) > .5:
        # Back away from the HUB/support before translating across it.
        dx, dy = 0., -5.62-y
    vx, vy = 1.18*dx-.56*float(p[4]), 1.1*dy-.56*float(p[5])
    if y < -7.36:
        vy = max(.42, vy)
    for px, py in peers:
        rx, ry = x-px, y-py
        d = math.hypot(rx, ry)
        if 0. < d < 1.24:
            # Cancel motion into a teammate. Retain lateral authority.
            nx, ny = rx/d, ry/d
            away = max(0., -vx*nx-vy*ny+min(.32, (1.24-d)*1.6))
            vx, vy = vx+nx*away, vy+ny*away
    turn = 0.
    if face and not tight_turn(x, y) and _near(x, y, peers) > 1.15:
        turn = _clip(heading-.78*float(p[6]))
    return _clip(vx), _clip(vy), turn


@dataclass
class _State:
    phase: str = ""
    start: int = 0
    launches: int = 0
    no_release: int = 0
    requested: bool = False
    last_shot: int = -100
    target: tuple | None = None
    at: int = 0
    settle: int = 0
    retry_after: int = 0
    crossing: bool = False
    crossing_at: int = -100
    continued: bool = False
    anchor: tuple | None = None
    progress_at: int = 0
    tilt_ticks: int = 0
    parking_from: tuple | None = None
    alternate: bool = False
    opposing_since: int | None = None
    last_conflict: int = -10
    withdrawing: int | None = None
    yield_after: int = 0
    slide_until: int = 0
    crest_anchor: tuple | None = None
    crest_since: int = 0
    crest_last: int = -2
    crest_used: bool = False
    exit_retries: int = 0
    loaded_stroke: int | None = None
    stroke_last: int = -2


def _tilt_deg(controller):
    # Read the current WXYZ quaternion before env.step. The cached aim may
    # predate the last physics substep, especially during a closed HUB.
    _, (_, qx, qy, _) = controller.chassis_pose()
    up_z = 1. - 2. * (float(qx)**2 + float(qy)**2)
    return math.degrees(math.acos(max(-1., min(1., up_z))))


def _event(driver, tick, reason, **details):
    driver.events.append(dict(t=tick, kind="recovery", reason=reason, **details))


def _diagnostics(slot):
    c = slot.controller
    aim = c.last_aim_solution or {}
    speed = c.measured_flywheel_rps()
    return dict(yaw_error=round(float(aim.get("yaw_error_deg",0)), 3),
                tilt=round(float(aim.get("tilt_deg",0)), 3),
                blocked=aim.get("blocked_reason", ""), feeding=bool(c._feed),
                wheel_rps=round(speed, 2) if speed is not None else None,
                requested_rps=round(float(c.flywheel_command_rps), 2),
                onboard=len(c.magazine), releases=int(c.shots_fired))


class AllianceRecovery:
    """Per-match state. Return a mask for commands outside PPO control."""

    def __init__(self, n, *, tilt_recovery=False, keep_crossing=False, crossing_grace=False,
                 ramp_yield=False, efficient_exit=False, crest_retry=False, loaded_turn=False):
        self.states = [_State() for _ in range(n)]
        self.tilt_recovery = tilt_recovery
        self.keep_crossing = keep_crossing
        self.crossing_grace = crossing_grace
        self.ramp_yield = ramp_yield
        self.efficient_exit = efficient_exit
        self.crest_retry = crest_retry
        self.loaded_turn = loaded_turn

    def apply(self, slots, drivers, pose, cmd, tick, *, exit_control=None):
        xy = [(float(s[0])*8, float(s[1])*8) for s in pose]
        reserved = []
        overridden = np.zeros(len(slots), bool)
        for i, (slot, d, p) in enumerate(zip(slots, drivers, pose, strict=True)):
            state = self.states[i]
            if (state.phase, state.start) != (d.phase, d.starts):
                state = self.states[i] = _State(d.phase, d.starts, int(slot.controller.shots_fired),
                                                 anchor=xy[i], progress_at=tick)
            peers = xy[:i]+xy[i+1:]
            if exit_control is not None and exit_control[i]:
                state.anchor, state.progress_at = xy[i], tick
                state.slide_until = 0
                continue
            if d.phase == "shoot":
                motion = self._shoot(state, slot, d, p, xy[i], peers, reserved, tick, cmd[i])
                if state.target is not None:
                    reserved.append(state.target)
            elif (d.phase == "exit" and d.handoffs and not slot.dumping
                  and slot.cycle_v2.phase is CyclePhase.LEAVE):
                motion = None
                if (self.ramp_yield and len(slot.controller.magazine)<=2 and not slot.controller._feed):
                    if self.crest_retry:
                        self._crest_stall(state, d, i, xy, pose, tick)
                    motion = self._yield_ramp(state,d,i,drivers,xy,pose,tick)
                if self.loaded_turn and motion is None:
                    motion = self._loaded_turn(state,slot.controller,d,i,xy,pose,tick)
                if motion is None:
                    # Restrict both corrections to the recovery controller.
                    # Neither may initiate a detour on a learned departure.
                    old = state.target
                    adjust = (self.efficient_exit and old is not None and tick >= state.yield_after
                              and len(slot.controller.magazine)<=2 and not slot.controller._feed)
                    if adjust:
                        self._aligned_ramp(state,d,i,xy,pose,tick)
                    motion = self._exit(state, d, p, xy[i], peers, tick,
                                        keep_crossing=self.keep_crossing, crossing_grace=self.crossing_grace)
                    if adjust and old == state.target:
                        motion = self._turn_clear(state,d,i,xy,pose,tick,motion)
                    else:
                        state.slide_until = 0
            else:
                continue
            if motion is not None:
                cmd[i] = HOLD
                cmd[i, :3] = motion
                overridden[i] = True
        return overridden

    @staticmethod
    def _loaded_turn(st,c,d,i,xy,pose,tick):
        """Unpin a failed loaded turn on flat home carpet once per departure."""
        start = st.loaded_stroke is None
        if not start and (tick-st.loaded_stroke >= 3 or st.stroke_last != tick-1):
            return None
        x,y=xy[i]
        p=pose[i]
        if (len(c.magazine)<=2 or c._feed or st.target is None or st.crossing
                or st.withdrawing is not None or tick<st.yield_after or tick-st.start<90
                or not 1.25<abs(x)<1.80 or not -5.9<y<-5.20):
            return None
        if start:
            # Replace only a repeat displacement-watchdog retry, never a
            # productive learned command or a crossing that takes longer.
            if (st.exit_retries<1 or tick-st.progress_at<16 or math.dist(st.anchor,xy[i])>.24
                    or abs(x-st.target[0])>.23 or abs(math.atan2(p[3],p[2]))<=.30
                    or 4*math.hypot(*p[4:6])>.08 or 6*abs(p[6])>.15
                    or len(d.path)<12 or any(row[0]!=tick-12+k or row[1]!="exit"
                        or math.dist(xy[i],row[2:4])>.11 for k,row in enumerate(d.path[-12:]))):
                return None
        from .team_trench import _isolated
        side=math.copysign(1.,x)
        if not _isolated(pose,i,x,y,0,lateral=side*1.15) or not _tilt_deg(c)<4.:
            return None
        if start:
            st.loaded_stroke=tick
            st.at,st.progress_at,st.anchor=tick,tick,xy[i]
            _event(d,tick,"exit_loaded_turn",lane=st.target[0],xy=xy[i],load=len(c.magazine))
        st.stroke_last=tick
        return .35*side,0.,0.

    @staticmethod
    def _aligned_ramp(st,d,i,xy,pose,tick):
        # A crowded approach can put an exiting robot straight onto the
        # other BUMP. Don't steer across the HUB once it is moving out.
        x,y = xy[i]
        lane = math.copysign(LANE,x)
        p = pose[i]
        if (st.crossing or x*st.target[0]>=0 or not -5.60<y<-4.80 or abs(x-lane)>.12
                or p[2]<.98 or abs(p[3])>.18 or abs(p[4])>.09 or p[5]<.15):
            return
        for j,(px,py) in enumerate(xy):
            if i==j:
                continue
            vx,vy = 4*pose[j,4:6]
            if (y<py<-1.35 and abs(px-lane)<1.12 or
                    _closest(np.array((px-x,py-y)),np.array((vx,vy-1.30)),1.)<1.12):
                return
        st.target,st.at = (lane,-5.54),tick
        st.anchor,st.progress_at = xy[i],tick
        st.continued = False
        _event(d,tick,"exit_aligned",lane=lane,xy=xy[i])

    @staticmethod
    def _turn_clear(st,d,i,xy,pose,tick,motion):
        # Opposite lane occupied, same failed turn requested again. A
        # short sideways stroke on clear home carpet can free the wheels.
        x,y = xy[i]
        p = pose[i]
        side = math.copysign(1.,x)
        start = tick==st.at and abs(x-st.target[0])<.25 and math.hypot(*p[4:6])<.035 and abs(p[6])<.04
        if not start and tick>=st.slide_until:
            return motion
        from .team_trench import _isolated
        if (st.crossing or p[2]>.8 or not -6.12<y<-5.50 or not .93<abs(x)<1.80
                or not _isolated(pose,i,x,y,0,lateral=-side*1.15)):
            st.slide_until = 0
            return motion
        if start:
            st.slide_until = tick+5
            _event(d,tick,"exit_slide",xy=xy[i])
        return -.50*side,0.,motion[2]

    @staticmethod
    def _crest_stall(st, d, i, xy, pose, tick):
        """An empty exit can retry the same forward command indefinitely at the crest."""
        x,y = xy[i]
        p = pose[i]
        if (st.crest_used or st.withdrawing is not None or not st.crossing
                or st.target is None or tick < st.yield_after or abs(st.target[0]-x) > .18
                or not -3.80 < y < -3.30 or p[2] < .98
                or math.hypot(*p[4:6])*4 > .08 or abs(p[6])*6 > .15):
            st.crest_anchor = None
            return
        if (st.crest_last != tick-1 or st.crest_anchor is None
                or math.dist(xy[i],st.crest_anchor) > .06):
            st.crest_anchor, st.crest_since = xy[i], tick
        st.crest_last = tick
        if tick-st.crest_since < 20:
            return
        from .team_trench import _isolated
        if not _isolated(pose, i, x, y, -1):
            return
        # Reuse the existing straight retreat, rear clearance checks and timeout.
        # The lane is reconsidered only once the chassis reaches home carpet.
        st.crest_used = True
        st.withdrawing = tick
        _event(d,tick,"exit_crest_withdraw",lane=st.target[0],xy=xy[i])

    @staticmethod
    def _yield_ramp(st,d,i,drivers,xy,pose,tick):
        """Back out of persistent opposing traffic before changing lanes."""
        x,y = xy[i]
        lane = math.copysign(LANE,x)
        if st.withdrawing is None:
            if (tick < st.yield_after or abs(lane-x) > .52 or not -5.04 <= y <= -3.32
                    or not any(peer.phase=="return" and abs(px-lane)<.80 and .25<py-y<1.60
                               for peer,(px,py) in zip(drivers,xy))):
                st.opposing_since = None
                return None
            if st.opposing_since is None or st.last_conflict != tick-1:
                st.opposing_since = tick
            st.last_conflict = tick
            if tick-st.opposing_since < 5:
                return None
            st.withdrawing = tick
            _event(d,tick,"ramp_withdraw",lane=lane,xy=xy[i])
        # With a larger separation, the ordinary brake would immediately
        # try driving forward again. Keep the retreat latched until flat.
        if y <= -5.28 or tick-st.withdrawing >= 32 or abs(lane-x)>.65:
            st.withdrawing = st.opposing_since = None
            st.yield_after = tick+15
            if y <= -5.28:
                peers = xy[:i]+xy[i+1:]
                other = _lane(x,y,peers,avoid=lane)
                st.target,st.at,st.anchor,st.progress_at = (other,-5.54),tick,xy[i],tick
                st.crossing = st.continued = False
                _event(d,tick,"ramp_detour",lane=other,xy=xy[i])
            else:
                _event(d,tick,"ramp_withdraw_timeout",xy=xy[i])
            return None
        # Check the rear corridor and a short projected closing distance.
        for j,(px,py) in enumerate(xy):
            if i==j or py>=y:
                continue
            for horizon in (0.,.45):
                if (abs(px+4*pose[j,4]*horizon-x)<1.18
                        and y-py-4*pose[j,5]*horizon<1.48):
                    return 0.,0.,0.
        return 0.,max(-.58,1.12*(-5.55-y)-.55*float(pose[i,5])),0.

    def _shoot(self, st, slot, d, p, xy, peers, reserved, tick, command):
        c = slot.controller
        x, y = xy
        shots = int(c.shots_fired)
        if shots != st.launches:
            st.launches, st.last_shot = shots, tick
            st.no_release, st.requested = 0, False
        if not c.magazine or slot.cycle_v2.phase is not CyclePhase.SCORE:
            st.target = None
            st.tilt_ticks = 0
            return None
        live = stage_d.blue_score_window_open(slot.clock_s, slot.stage_d_first_inactive)
        if live:
            st.no_release += 1
            st.requested |= bool(slot.dumping or command[5] > 0)
        # Never cancel a physical dump. Even an apparent misfire can have
        # a projectile still clearing the nip. Wait for the normal abort.
        if slot.dumping or c._feed or tick-st.last_shot < 4:
            st.tilt_ticks = 0
            return None
        # Wait for six stationary 10 Hz observations on the home carpet.
        # Do not act during the grace period or merely because a new shot
        # would be too late to reach the HUB before the buzzer.
        proactive = (self.tilt_recovery and not live and st.target is None
                     and tick >= st.retry_after and y < -5.06 and not tight_turn(x, y)
                     and math.hypot(float(p[4]), float(p[5])) < .05
                     and not stage_d.blue_hub_eligible(slot.clock_s, slot.stage_d_first_inactive))
        tilt, tilted = None, False
        if self.tilt_recovery and (proactive or st.target is not None):
            from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG
            tilt = _tilt_deg(c)
            tilted = tilt > FIRE_MAX_TILT_DEG
        if st.target is None:
            st.tilt_ticks = st.tilt_ticks + 1 if proactive and tilted else 0
            if tick < st.retry_after or (not live and st.tilt_ticks < 6):
                return None
            failed = (st.requested and st.no_release >= 26 and
                      (slot.dump_aborted_this_step or st.no_release >= 33))
            if not (proactive or failed or tight_turn(x,y) or st.no_release >= 50):
                return None
            st.target = _parking(x, y, peers+reserved, avoid=(xy,) if proactive else ())
            st.parking_from, st.alternate, st.tilt_ticks = xy, False, 0
            if st.target is None:
                st.retry_after = tick+10
                return None
            st.at, st.settle = tick, 0
            if proactive:
                _event(d, tick, "closed_tilt", target=st.target, tilt=tilt)
            else:
                _event(d, tick, "no_release" if failed else "clearance" if tight_turn(x,y) else "aim",
                       target=st.target, **_diagnostics(slot))
        gx, gy = st.target
        braking = math.hypot(gx-x, gy-y) < .22 or (
            tick-st.at >= 19 and not tight_turn(x,y) and _near(x,y,peers) >= 1.25 and y < -5.03)
        stopped = braking and math.hypot(float(p[4]), float(p[5])) < .05
        st.settle = st.settle+1 if stopped and not tilted else 0
        st.tilt_ticks = st.tilt_ticks+1 if stopped and tilted else 0
        bad_stance = tilted and (st.tilt_ticks >= 3 or tick-st.at >= 30)
        if bad_stance and not st.alternate:
            target = _parking(x, y, peers+reserved, avoid=(xy, st.target, st.parking_from))
            if target is not None:
                _event(d, tick, "tilt_retry", xy=xy, tilt=tilt, target=target)
                st.target, st.at, st.alternate, st.tilt_ticks = target, tick, True, 0
                return _move(p, *target, peers)
        if st.settle >= 2 or tick-st.at >= 30 or bad_stance:
            if bad_stance:
                _event(d, tick, "tilt_timeout", xy=xy, tilt=tilt)
            else:
                _event(d, tick, "reparked" if st.settle >= 2 else "repark_timeout", xy=xy)
            st.target, st.no_release, st.requested = None, 0, False
            st.tilt_ticks = 0
            st.retry_after = tick+(20 if bad_stance else 10)
            d.next_gate = tick+1
            return (0.,0.,0.)
        return (0.,0.,0.) if braking else _move(p, gx, gy, peers)

    @staticmethod
    def _exit(st, d, p, xy, peers, tick, *, keep_crossing=False, crossing_grace=False):
        x, y = xy
        # Keep every first opening and productive learned departure intact.
        # The solo prior may reuse an arbitrary parked X as the next bump.
        if math.dist(st.anchor, xy) > .24:
            st.anchor, st.progress_at = xy, tick
        stuck = tick-st.progress_at >= 16
        # A time limit alone cannot justify pulling a moving robot back
        # over the bump. A genuine stall still overrides wheel velocity.
        advancing = y > -4.65 and 1.27 <= abs(x) <= 1.80 and p[5] > .04
        def blocked_ahead(lane):
            return any(0. < py-y < 1.45 and abs(px-lane)<.94 for px,py in peers)

        # A lateral approach can consume most of the 4.5 s retry timer.
        # Do not reverse an aligned, advancing crossing just short of the
        # ramp. Retain the independent displacement watchdog and peer brake.
        if (keep_crossing and st.target is not None and st.crossing
                and not stuck and not advancing and tick-st.at >= 45
                and abs(x-st.target[0]) < .22
                and not blocked_ahead(st.target[0])):
            if p[5] > .04:
                advancing = True
                if not st.continued:
                    _event(d, tick, "exit_progress", lane=st.target[0], xy=xy)
                    st.continued = True
            elif (crossing_grace and tick == st.crossing_at+1 and y < -5.1 and p[5] > 0.
                  and not any(0. < py-y < 2. and abs(px-st.target[0]) < 1.1 for px,py in peers)):
                # Main 87, ferry 77. Allow the very first forward command
                # one additional 100 ms to accelerate after lateral travel.
                advancing = True
                _event(d, tick, "exit_accel", lane=st.target[0], xy=xy)
        if st.target is not None and not st.crossing:
            # A crowded lateral transit can take longer than 4.5 seconds.
            # Allow it to finish if velocity still points toward staging.
            gx, gy = st.target
            closing = (gx-x)*p[4] + (gy-y)*p[5]
            advancing = advancing or closing > .02 or math.dist(xy, st.target) < .35
        if st.target is None:
            unsafe = not 1.27 <= abs(d.exit_lane) <= 1.80
            if not stuck and (advancing or (not unsafe and tick-st.start < 48)):
                return None
            lane = _lane(x, y, peers)
            st.target = (lane, -5.54)
            st.at, st.progress_at, st.anchor = tick, tick, xy
            _event(d, tick, "exit_lane" if unsafe else "exit_stall", old_x=float(d.exit_lane),
                   lane=lane, xy=xy)
        elif stuck or (tick-st.at >= 45 and not advancing):
            # Only retry an existing target. The first detected stall has
            # already been handled by the lane choice above.
            old, gy = st.target
            st.exit_retries += 1
            lane = old
            if y < -4.42:
                lane = _lane(x,y,peers,avoid=lane)
                # On a retry the soft penalty on the previous lane can
                # outweigh a teammate occupying the alternative. Keep the
                # previous target only if its approach is still clear.
                if lane != old and os.getenv("FRC_EXIT_BUSY_VETO") == "1":
                    occupied = [px for px,py in peers if -5.95 < py < -2.7]
                    if (any(abs(px-lane) < .94 for px in occupied)
                            and all(abs(px-old) >= 1.30 for px in occupied)):
                        lane = old
                        _event(d, tick, "exit_busy_veto", lane=lane, xy=xy)
            st.target, st.at = (lane, gy), tick
            st.progress_at, st.anchor, st.crossing = tick, xy, False
            st.continued = False
            _event(d, tick, "exit_retry", lane=lane, old_x=old, xy=xy)
        lane, gy = st.target
        d.exit_lane = lane
        dx = lane-x
        yaw = math.atan2(float(p[3]), float(p[2]))
        # An active crossing has priority over re-alignment. Do not take
        # a lateral shortcut through the HUB from a blocked starting pose.
        blocked = blocked_ahead(lane)
        if abs(dx) > .58:
            st.crossing = False
        if (abs(dx)<.22 and abs(float(p[4]))<.14 and abs(yaw)<.30
                and not blocked and y > -6.45):
            if not st.crossing:
                st.crossing_at = tick
            st.crossing = True
        if st.crossing and not blocked:
            return (_clip(1.25*dx-.52*float(p[4])), .72,
                    _clip(yaw-.78*float(p[6])))
        return _move(p, lane, gy, peers, face=True)
