"""Local, score-first PPO for trench exits, pickup, loaded return and shooting.

Only physical control decisions enter the policy tape. The same trajectory
spans pickup, return and scoring, even in a trip without any stalls.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.rl.return_pilot import PARK, ReturnTrip, align_exit
from scripts.rl.return_score import features
from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG
from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.cycle_pace import (BASE, LEARNED, FLEX, OPEN, RECOVER, COLLECTION,
                                      MODES, NEURAL_MODES, FLEXIBLE_MODES, OPENING_MODES,
                                      RECOVERY_MODES, Experiment, paired_win)
from frc_rebuilt.rl.cycle_v2 import CyclePhase, FieldRegion
from frc_rebuilt.rl.drive_recovery import maneuver, vector
from frc_rebuilt.rl.match_guards import enabled
from frc_rebuilt.rl.stall_monitor import StallMonitor
from frc_rebuilt.rl.pickup_history import pickup_features
from frc_rebuilt.rl.shift_timing import STRATEGY

GAMMA = .9985
STAGES = ("assisted", "trench", "two_trips", "match")
PARKING_Y = -4.94
SETTLE_TICKS = 5  # 0.5 s at the 10 Hz policy rate


def stopped_at_home(s):
    return (s[1]*8 <= PARKING_Y and np.linalg.norm(s[4:6])*4 < .18
            and abs(s[6])*6 < .2)


class Points:
    """Each launch costs 0.5, refunded only on an attributed legal score."""

    def __init__(self, preloads, capacity=None):
        self.seen = set(preloads)
        self.load = len(self.seen)
        self.shots = self.goals = 0
        self.passes = 0
        self.components = Counter(goals=0., miss=0., pickup=0., lost=0., time=0., home=0.)
        self.capacity = capacity
        self.preloads = self.seen.copy()
        self.departure = set()
        self.eligible = set()
        self.rate = 0.

    def depart(self, magazine):
        if self.capacity is not None:
            self.departure = set(magazine)
            self.eligible.clear()

    def arrive(self, magazine, ever_scored):
        if self.capacity is not None:
            # Only a retained load can earn a bonus. Prohibit extra credit
            # for preloads, repeat scores, late pickups and spilled FUEL.
            retained = self.departure.intersection(magazine)
            self.eligible = retained.difference(ever_scored, self.preloads)
            self.rate = 2.*min(1., len(retained)/(.95*self.capacity))**3

    def observe(self, magazine, shots, goals, phase, ever_scored=(), *, passes=0):
        # The controller counts every muzzle crossing, including ferry shots.
        # Passing is neither a missed HUB shot nor a spill.
        shots = int(shots) - int(passes)
        fired, paid = shots - self.shots, int(goals) - self.goals
        if min(fired, paid) < 0 or goals > shots:
            raise ValueError("Non-monotone or unattributed scoring")
        ids = set(magazine)
        # Count a net addition once. Recapturing a spilled ID has no upside.
        added = min(len(ids - self.seen), max(0, len(ids) - self.load))
        lost = max(0, self.load - len(ids) - fired - (passes - self.passes))
        self.passes = passes
        self.seen.update(ids)
        self.load, self.shots, self.goals = len(ids), int(shots), int(goals)
        terms = dict(goals=10.*paid, miss=.5*(paid-fired),
                     pickup=.2*added if phase == "collect" else 0.,
                     lost=-.5*lost if phase in ("collect","return") else 0.,
                     time=-.01)
        if self.capacity is not None and paid and self.eligible:
            fresh = self.eligible.intersection(ever_scored)
            self.eligible.difference_update(fresh)
            if phase == "shoot":
                terms["full_load"] = self.rate * min(len(fresh), paid)
        self.components.update(terms)
        return sum(terms.values())


class Tape:
    def __init__(self):
        self.rows = []
        self.start = 0
        self.reward = 0.
        self.last = None

    def credit(self, tick, amount):
        if self.last is not None:
            self.reward += GAMMA**(tick-self.start)*float(amount)

    def close(self, tick):
        if self.last is not None:
            self.rows.append((self.last, self.reward, tick-self.start))
        self.last = None
        self.reward = 0.
        return self.rows

    def add(self, tick, sample):
        self.close(tick)
        self.start, self.last = tick, sample


def _launch_check(slot, *, check_pose=False):
    """Read tilt from the same solution as the gate, even during an active repark."""
    if slot.cycle_v2.phase is not CyclePhase.SCORE:
        return "phase", False
    if slot.dumping:
        return "feeding", False
    if not slot.controller.magazine:
        return "empty", False
    window = stage_d.blue_score_window_open(slot.clock_s, slot.stage_d_first_inactive)
    if not window and not check_pose:
        return "window", False
    solution = slot.controller.solve_auto_aim("blue")
    tilted = solution.get("tilt_deg", 0.) > FIRE_MAX_TILT_DEG
    if not window:
        return "window", tilted
    if solution["valid"] and not tilted:
        return "ready", False
    return "aim: "+(solution.get("blocked_reason") or "invalid"), tilted


def launch_status(slot):
    return _launch_check(slot)[0]


def launch_allowed(slot):
    return launch_status(slot) == "ready"


class Driver:
    def __init__(self, slot, actor, index, layout, assisted, trips, pace=BASE):
        self.pace = pace
        self.actor, self.index, self.layout = actor, index, layout
        self.assisted, self.trips = assisted, trips
        self.preloads = set(slot.controller.magazine)
        self.points = Points(self.preloads, getattr(actor,"reward_capacity",None))
        self.tape = Tape()
        self.phase = "exit"
        self.trip = self.result = None
        self.path, self.events, self.motion = [], [], []
        self.pile_views = []
        self.starts = self.handoffs = self.returns = self.cycles = 0
        self.launches = self.goal_start = self.first_score = 0
        self.release_clock = None  # Opt in per driver for the fast-departure team profile.
        self.time_from_launch = False
        self.live_volley = False
        self.volley_retry = enabled("FRC_VOLLEY_RETRY")
        self.volley_retry_until = None
        # Separate opt-in for a failed loaded departure. This is outside
        # the normal match guard defaults and never changes the short tail.
        self.loaded_recovery = os.getenv("FRC_LOADED_RECOVERY") == "1"
        self._loaded_exit = self._loaded_used = None
        self._loaded_shoot = False
        self.late_home_enabled = False
        self.late_home_used = False
        self.flight_clear_tick = None
        self._launch_sample = None
        self._quiet_since = None
        self.monitor = StallMonitor(monitor_full_pickups=pace in FLEXIBLE_MODES)
        self.pickup_clearance = False
        from scripts.rl.shift_play import ShiftPlay, ShiftStats
        self.shift = (ShiftPlay(anticipate=getattr(actor, "anticipate", False))
                      if getattr(actor, "strategy", False) else None)
        self.shift_stats = ShiftStats() if self.shift or getattr(actor, "log_shifts", False) else None
        self.enter("exit", 0)

    def enter(self, phase, tick):
        self.phase, self.starts = phase, tick
        self._loaded_shoot = False
        if phase != "exit":
            self._loaded_exit = None
        if phase == "shoot" and self.release_clock is not None:
            self.release_clock.reset()
            self.volley_retry_until = None
        self.early = None
        self.intent = None
        self.free_drive_until = -1
        self.escape_until = tick
        self.escape_action = None
        self.previous_status = None
        self.reparking = False
        self.tilt_ticks = 0
        self.loads = []
        self.gain = 0
        self.retry = self.last_retry = self.retry_count = 0
        self.retry_at = -100
        self.pickup_stall = self.clearance_start = None
        self.next_drive = self.next_gate = tick
        self.empty = self.ready = self.empty_ticks = 0
        self.monitor.clear()
        self.events.append(dict(t=tick, phase=phase))

    def decide(self, kind, s, base, image, tick):
        unified = getattr(self.actor, "unified", False)
        # The shared drive prior is recomputed from the recorded frames in
        # PPO. Never also stash a stale network prediction as an observation.
        if unified and kind != "escape":
            base = PARK
        v = vector(s, base, image, self.trip, tick, self.retry_count, self.last_retry)
        if self.pace != BASE:
            if kind in ("return", "escape"):
                v[12] = getattr(self, "handoff_x", 0.) if self.phase == "return" or not unified else 0.
                if kind == "escape":
                    v[0], v[15] = self.motion_response
            elif kind in ("intent", "leave"):
                v[12] = self.gain / 16.
                if self.pace in RECOVERY_MODES:
                    # Use chamber history and displacement only for these two
                    # decisions. Steering observations retain their old meaning.
                    v[8:13] = pickup_features(self.loads,self.path,s[0]*8,s[1]*8)
                if kind == "leave" and self.intent is not None:
                    v[0] = self.intent
        v[13] = (tick-self.starts)/150
        side = 0. if self.trip is None else self.trip.lane/2
        extra = [tick/1600., float(s[12]), side, float(self.phase=="exit"),
                 float(self.phase=="collect"), float(self.phase=="return"),
                 float(self.phase=="shoot"), min(self.handoffs,4)/4]
        features = np.asarray([*v,*extra], np.float32)
        piles = getattr(self.actor, "piles", False)
        if piles or getattr(self.actor, "log_piles", False):
            from frc_rebuilt.rl.pile_observation import pile_observation
            sectors = (pile_observation(image).ravel() if kind in ("collect", "leave")
                       else np.zeros(64, np.float32))
            if kind == "collect":
                peak = float(sectors[::4].max())
                self.pile_support = peak / (peak + 4.)
            extended = np.concatenate((features, sectors))
            if kind in ("collect", "leave"):
                # Log the same observations on both sides of matched tests.
                # Control inputs remain byte-identical to the original actor.
                self.pile_views.append(dict(tick=tick,kind=kind,features=extended.tolist()))
            if piles:
                features = extended
        if self.shift and kind in STRATEGY:
            features = np.concatenate((features, self.shift.features(tick, s, self.gain, kind)))
        if unified:
            action, sample = self.actor.decide(features, kind, self.index, tick)
        elif getattr(self.actor, "navigation", False):
            from frc_rebuilt.rl.map_navigation import NAVIGATION_KINDS
            if kind in NAVIGATION_KINDS:
                action, sample = self.actor(features, kind, surround=image)
            else:
                action, sample = self.actor(features, kind)
        else:
            action, sample = self.actor(features, kind)
        # All physical rewards during a frozen skill belong to the last
        # strategic choice, discounted by the actual elapsed simulator ticks.
        if not self.shift or kind in STRATEGY:
            self.tape.add(tick, sample)
        if self.shift and kind in STRATEGY:
            self.events.append(dict(t=tick, kind=kind, action=int(action),
                                    onboard=int(round(float(s[8])*8)),
                                    timing=features[96:].tolist()))
            return action
        if kind == "intent":
            self.events.append(dict(t=tick, kind=kind, action=float(action)))
        if kind in ("fire", "leave", "pickup_retry", "return_retry", "turn_early"):
            self.events.append(dict(t=tick, kind=kind, action=int(action),
                                    onboard=int(round(float(s[8])*8))))
        return action

    def _clear_pickup_stall(self, tick, s, base, load):
        """Back out briefly after a failed local recovery. Leave is still learned."""
        start, x, y, held, dx, dy = self.clearance_start
        if (tick-start >= 13 or load != held
                or math.hypot(float(s[0])*8-x, float(s[1])*8-y) >= .80):
            self.clearance_start = self.pickup_stall = None
            if self.shift and held == load:
                self.shift.refill = True
            self.monitor.clear()
            self.next_drive = tick
            return None
        cmd = base.copy()
        cmd[:3] = (dx, dy, 0.)
        return cmd

    def drive(self, kind, s, base, image, tick):
        if getattr(self.actor, "unified", False):
            if kind == "outbound" and not self.handoffs:
                kind = "opening"
            # All three axes are learned every tick, including subsequent
            # exits. Keep only the mechanism masks from the phase controller.
            return self.return_command(s, image, tick, True, drive_kind=kind, base=base)
        returning = kind == "return"
        x, y = s[:2]*8
        load = int(round(float(s[8])*8))
        if kind == "collect" and self.clearance_start is not None:
            cmd = self._clear_pickup_stall(tick, s, base, load)
            if cmd is not None:
                return cmd
        if returning and (y <= -4.30 or not np.any(base[:3])):
            # Do not destabilize the landing or issue a PPO action during a hold.
            self.retry = 0
            if not np.any(base[:3]):
                return base
        if kind in ("collect", "return") and (not returning or y > -4.30):
            if tick-self.retry_at >= 12:
                reason = self.monitor.push(kind, (x,y), load, base[:2],
                                           self.trip.lane if returning else None)
                if reason:
                    self.monitor.clear()
                    if self.pickup_clearance and kind == "collect" and reason == "pickup_stall":
                        prev = self.pickup_stall
                        self.pickup_stall = (tick, float(x), float(y), load)
                        # First let the normal recovery work. Require two stalls
                        # nearby, without a pickup between them. Use only pose
                        # and hopper history. Do not record a fake PPO action.
                        if (prev and tick-prev[0] <= 45 and load == prev[3]
                                and math.hypot(x-prev[1], y-prev[2]) < .55
                                and all(n == load for n in self.loads[-(tick-prev[0]+1):])):
                            self.clearance_start = (*self.pickup_stall,
                                                    -.60*float(s[3]), -.60*float(s[2]))
                            self.retry, self.retry_at = 0, tick
                            self.events.append(dict(t=tick, kind="pickup_clearance", onboard=load,
                                                    previous_stall=prev[0]))
                            return self._clear_pickup_stall(tick, s, base, load)
                    self.retry = self.decide("return_retry" if returning else "pickup_retry",
                                             s, base, image, tick)
                    self.events[-1]["cause"] = reason
                    self.last_retry = self.retry
                    self.retry_at, self.retry_load = tick, load
                    self.retry_count += 1
                    self.next_drive = tick
            if self.retry:
                if not returning and load > self.retry_load:
                    self.retry = 0
                else:
                    cmd = maneuver(self.retry, tick-self.retry_at, returning, s, base)
                    if cmd is not base:
                        if returning:
                            self.trip.committed = False
                        return cmd
                    self.retry = 0
        if (self.pace in FLEXIBLE_MODES and kind == "outbound" and tick >= self.next_drive
                and tick-self.starts >= 12 and len(self.path) >= 12
                and tick >= self.free_drive_until):
            # When a robot is pinned the normal residual cannot cancel a
            # persistent forward command. Give the network the full joystick
            # range without prescribing a direction or a recovery path.
            if max(math.hypot(r[2]-x,r[3]-y) for r in self.path[-12:]) < .18:
                self.free_drive_until = tick+12
                self.retry_count += 1
                self.events.append(dict(t=tick, kind="outbound", cause="blocked"))
        free = kind == "outbound" and tick < self.free_drive_until
        if self.pace in OPENING_MODES and kind == "outbound" and not self.handoffs and not free:
            # Give the learned opening actor every drive axis at 10 Hz. The
            # previous controller's command is an input, never added on top.
            cmd = base.copy()
            cmd[:3] = self.decide("opening", s, base, image, tick)
            self.next_drive = tick + 1
            return cmd
        if tick >= self.next_drive:
            if free:
                base = base.copy()
                base[:3] = 0.
            self.residual = self.decide(kind, s, base, image, tick)
            self.next_drive = tick + 4
        if free:
            cmd = base.copy()
            cmd[:3] = np.tanh(2.*self.residual)
            return cmd
        limits = {"collect": (.23,.23,.24), "return": (.38,.38,.30),
                  "outbound": (.20,.18,.20)}[kind]
        if kind == "collect" and getattr(self.actor, "piles", False):
            # Give PPO enough yaw authority to counter a conflicting nominal
            # turn. Hold the action bounds fixed over the same four ticks.
            xy = .23 + .10*self.pile_support
            limits = (xy, xy, .24 + .36*self.pile_support)
        cmd = base.copy()
        cmd[:3] = np.clip(base[:3] + self.residual * np.asarray(limits), -1., 1.)
        return cmd

    def return_command(self, s, image, tick, allow_escape, controller=None, *,
                       drive_kind="return", base=None, tilt_blocked=False):
        """Let PPO explore a sustained joystick move when wheel commands fail.

        Test only command effort and observed change in position and heading.
        The learned head chooses all three axes. It receives the previous
        commands, actual response, ordinary camera features and proprioception.
        """
        cmd = PARK.copy() if base is None else base.copy()
        unified = getattr(self.actor, "unified", False)
        if unified and drive_kind == "collect" and self.gain > 0:
            allow_escape = False
        if not allow_escape and tick < self.escape_until:
            # An action cancelled for parking must not resume after a bounce.
            self.escape_until = tick
        if self.pace == COLLECTION and tick < self.escape_until:
            # A reversal takes longer than six ticks at the physical slew
            # limit. Return control to the normal actor once free to move.
            if math.dist(self.escape_origin, s[:2]*8) >= .30:
                self.escape_until = tick
        if allow_escape and tick < self.escape_until:
            cmd[:3] = self.escape_action
            return cmd
        if (allow_escape and tick >= self.escape_until + 12
                and len(self.path) >= 12 and len(self.motion) >= 12):
            x, y = s[:2]*8
            rows = self.path[-12:]
            shift = max(math.hypot(r[2]-x,r[3]-y) for r in rows)
            turn = max(math.hypot(m[0]-s[2],m[1]-s[3]) for m in self.motion[-12:])
            effort = sum(math.hypot(r[7],r[8]) for r in rows)/12.
            # A sustained turn can also fail under load. Average signed
            # commands first so alternating yaw corrections cancel out.
            yaw_effort = abs(sum(r[9] for r in rows)/len(rows))
            turning = getattr(self.actor,"turn_recovery",False) and yaw_effort > .50
            # Low commanded speed can itself be the cause of a stalled pickup.
            # Offer the learned escape actor full control, never a swerve script.
            # At home the return policy can request almost zero motion even
            # when the chassis is stranded above the firing tilt limit.
            if shift < .15 and turn < .20 and (effort > .35 or turning or unified or tilt_blocked):
                previous = PARK.copy()
                previous[:3] = np.mean([r[7:10] for r in rows],axis=0)
                self.motion_response = (shift,turn)
                self.retry_count += 1
                self.escape_action = self.decide("escape",s,previous,image,tick)
                self.escape_origin = (float(x),float(y))
                self.escape_until = tick+(15 if self.pace == COLLECTION else 6)
                cmd[:3] = self.escape_action
                self.events.append(dict(t=tick,kind="escape",shift=shift,turn=turn,
                                        effort=effort,action=cmd[:3].tolist()))
                if turning:
                    self.events[-1]["yaw_effort"] = yaw_effort
                if self.pace == COLLECTION and getattr(controller, "_drive_indices", None):
                    # Diagnostic only. Keep wheel and tilt telemetry out of
                    # the observation, stall trigger and reward.
                    pos,q = controller.chassis_pose()
                    speed = controller._np(controller.articulation.get_joint_velocities())
                    self.events[-1].update(
                        height_m=float(pos[2]), up_cos=float(1-2*(q[1]**2+q[2]**2)),
                        wheels_rad_s={k:float(speed[i]) for k,i in controller._drive_indices.items()})
                return cmd
        cmd[:3] = self.decide(drive_kind,s,PARK,image,tick)
        return cmd

    def observe_points(self, slot, tick, goals):
        confirmed = 0
        if self.shift_stats:
            previous = len(self.shift_stats.converted)
            # A closed-HUB sweep still owns its original SCORE trip. Only
            # classify the previous command as a home pickup for diagnostics.
            topping_up = self.shift and self.shift.topup_target is not None
            self.shift_stats.observe(slot, "home" if topping_up else self.phase, tick)
            confirmed = len(self.shift_stats.converted) - previous
        if tick:
            c = slot.controller
            paid = goals - self.points.goals
            r = self.points.observe(c.magazine, c.shots_fired, goals, self.phase,
                                    getattr(slot.custody,"ever_scored",()),
                                    passes=self.shift_stats.fired if self.shift_stats else 0)
            if confirmed and getattr(self.actor, "train_conversions", False):
                # A small training bonus for closing the entire chain. Count
                # each ID once, on an actual, newly credited legal goal only.
                if confirmed > paid:
                    raise ValueError("Conversion exceeds verified goal increment")
                self.points.components["conversion"] += float(confirmed)
                r += confirmed
            self.tape.credit(tick,r)

    def _exit_command(self, s, image, tick, base):
        if getattr(self.actor, "unified", False):
            return self.drive("outbound",s,PARK if self.handoffs else base,image,tick)
        if self.handoffs:
            # Start the next physical cycle by driving out over the bump.
            dx = self.exit_lane - float(s[0])*8
            nominal = PARK.copy()
            yaw = math.atan2(s[3],s[2])
            nominal[:3] = (np.clip(1.3*dx-.55*s[4],-.65,.65),
                           .74 if abs(dx)<.38 and abs(yaw)<.42 else .04,
                           np.clip(yaw-.6*s[6],-.8,.8))
            cmd = self.drive("outbound",s,nominal,image,tick)
            return self.shift.protect_exit(cmd, s, dx) if self.shift else cmd
        if self.assisted:
            return base
        return self.drive("outbound",s,base,image,tick)

    def _live_volley_reason(self, slot, tick, reason):
        """Keep a productive volley briefly and avoid waiting through a closed SHIFT."""
        clock, c = self.release_clock, slot.controller
        if (clock.started is None or len(c.magazine) <= 2
                or slot.cycle_v2.phase is not CyclePhase.SCORE):
            return reason
        if not stage_d.blue_score_window_open(slot.clock_s, slot.stage_d_first_inactive):
            if reason is None and not slot.dumping and not c._feed:
                from frc_rebuilt.rl.shift_timing import window
                # Only leave early between scoring windows, never at the horn.
                wait, _ = window(tick, slot.stage_d_first_inactive, after_pause=True)
                if wait > 0:
                    return "window_closed"
            return reason
        age = tick - clock.started
        if (reason == "deadline" and age < 100 and clock.last_launch is not None
                and tick - clock.last_launch <= 7):
            if age == 60:
                self.events.append(dict(t=tick, kind="volley_extend", onboard=len(c.magazine)))
            return None
        # The first deadline can interrupt an active feed retry or the final
        # part of a repark. Grant one short interval for the normal fire gate
        # to recover. A request alone does not count as a muzzle crossing.
        if (self.volley_retry and reason == "deadline" and age < 100
                and len(c.magazine) >= 15 and clock.last_launch is not None):
            if self.volley_retry_until is None and tick - clock.last_launch <= 40:
                budget = min(18, 100 - age)
                usable = stage_d.blue_score_window_open(
                    slot.clock_s + budget/10, slot.stage_d_first_inactive)
                if usable and ((slot.dumping and slot.dump_mode == "score"
                                and not getattr(slot, "dump_lost_aim_ticks", 0))
                               or (not slot.dumping and launch_allowed(slot))):
                    self.volley_retry_until = tick + budget
                    self.events.append(dict(t=tick, kind="volley_retry", onboard=len(c.magazine),
                                            until=self.volley_retry_until, since_launch=tick-clock.last_launch))
            if self.volley_retry_until is not None and tick < self.volley_retry_until:
                return None
        return reason

    def _resume_loaded(self, slot, s, tick):
        """A stalled exit can ask the existing shooter about its retained load once."""
        pending = self._loaded_exit
        if (pending is None or tick-self.starts < 60 or pending[:2] != (self.handoffs, self.starts)
                or self.handoffs != self.returns or not self.handoffs
                or self._loaded_used == self.handoffs or self.flight_clear_tick != tick):
            return False
        c, cycle = slot.controller, slot.cycle_v2
        if (cycle.phase is not CyclePhase.LEAVE or cycle.region is not FieldRegion.HOME
                or slot.dumping or c._feed or cycle._score_dump_active
                or not self.shift or self.shift.blocked or self.shift.topup_target is not None
                or len(pending[2].intersection(c.magazine)) < 15):
            return False
        x,y = map(float, s[:2]*8)
        peers = getattr(self, "topup_peers", None)
        # Use the driver's existing teammate positions and projected sweeps.
        # A normal turn, a ramp crossing and a moving departure retain priority.
        if (not peers or not (-7.25 < y < -5.06 and abs(x) < 3.22)
                or any(math.hypot(px-x,py-y) < 1.34 for px,py in peers)
                or len(self.path) < 12 or len(self.motion) < SETTLE_TICKS-1
                or not stopped_at_home(s)
                or any(row[0] != tick-j or row[1] != "exit"
                       or math.hypot(row[2]-x,row[3]-y) >= .19
                       for j,row in enumerate(reversed(self.path[-12:]),1))
                or any(math.hypot(v[2],v[3])*4 >= .18 or abs(v[4])*6 >= .2
                       for v in self.motion[-(SETTLE_TICKS-1):])):
            return False
        if not all(stage_d.blue_score_window_open(slot.clock_s+dt, slot.stage_d_first_inactive)
                   for dt in (0.,1.5)):
            return False
        aim = c.solve_auto_aim("blue")
        if not aim["valid"] or aim.get("tilt_deg",0.) > FIRE_MAX_TILT_DEG:
            return False
        # Remain on this trip. Never mint arrival, load, or cycle credit here.
        self._loaded_used = self.handoffs
        cycle._set_phase(CyclePhase.SCORE)
        self.launches = int(c.shots_fired)
        self.enter("shoot", tick)
        self._loaded_shoot = True
        self.events[-1].update(loaded_recovery=True, onboard=len(c.magazine),
                               exit_seconds=(tick-pending[1])/10)
        return True

    def _release_volley(self, slot, s, image, tick, base, goals, reason):
        """Move on this decision, leaving every airborne shot in the sensor ledger."""
        from frc_rebuilt.rl.volley_release import release_score

        c = slot.controller
        load = len(c.magazine)
        obstructed = load > 2 or not c.compact_feeder_ready
        release_score(slot)
        # An away trip rarely fits in the final 18 s. Reserve 7 s for a
        # short sweep, settling, feeding and flight. End the score request
        # as usual first. A physical feed still in progress rules this out.
        late_home = (self.late_home_enabled and not self.late_home_used
                     and reason == "tail" and 1 <= load <= 2 and not obstructed
                     and 7. <= stage_d.MATCH_DURATION_S - tick/10 <= 18.
                     and not slot.dumping and not c._feed
                     and self.shift is not None and not self.shift.blocked)
        self.events.append(dict(t=tick, kind="volley_exit", reason=reason,
                                onboard=load, obstructed=obstructed))
        if slot.custody.launches.airborne:
            self.events.append(dict(t=tick, kind="exit_in_flight"))
        self.cycles += int(goals > self.goal_start and not self._loaded_shoot)
        if (self.loaded_recovery and self.live_volley and self.time_from_launch
                and reason == "deadline" and load >= 15 and self.handoffs
                and self.handoffs != self._loaded_used and c.shots_fired > self.launches):
            self._loaded_exit = (self.handoffs, tick, frozenset(c.magazine))
        if self.handoffs >= self.trips:
            return self.finish(slot,tick,"unloaded" if not load else "volley_timeout")
        x = float(s[0])*8
        self.exit_lane = self.trip.lane if self.trip is not None else x
        self.trip = None
        if self.shift:
            # Drop a closed-window pickup reservation when the volley ends.
            if self.shift.topup_target is not None:
                if self.shift.team_radio is not None:
                    self.shift.team_radio.claims.pop(self.index, None)
                self.shift.topup_target = None
            if obstructed:
                self.shift.swept = True  # Reuse the protected BUMP approach.
            self.exit_lane = self.shift.exit_x(x)
            offer = late_home or (not load and not obstructed)
            accepted = offer and self.shift.offer_home(self, slot, tick, s, image)
            if late_home:
                # At most one extra sweep per driver, even if no FUEL is
                # collected and the same tail reaches its deadline again.
                self.late_home_used = bool(accepted)
                self.events.append(dict(t=tick, kind="late_home", onboard=load,
                                        accepted=bool(accepted)))
            if accepted:
                cmd = self.shift.sweep(self, slot, tick, s, image)
                if self.phase == "home":
                    return cmd
                # A target already in reach can end the sweep on its first tick.
        if self.phase != "exit":
            self.enter("exit",tick)
        return self._exit_command(s, image, tick, base)

    def act(self, slot, s, image, tick, base, navigator=None):
        c, cycle = slot.controller, slot.cycle_v2
        if self.live_volley:
            # A miss may rest on the HUB indefinitely (Credit 132). Retain its
            # scoring ID. Use continuous launcher telemetry only for permission
            # to reposition a parked shooter during a closed scoring window.
            count = int(c.shots_fired)
            if self._launch_sample != (tick-1, count):
                self._quiet_since = tick
            self._launch_sample = tick, count
            self.flight_clear_tick = tick if tick-self._quiet_since >= 25 else None
        goals = int(slot.custody.fresh_score + slot.custody.recycled_score)
        if goals > slot.router.scored["blue"]:
            raise ValueError("Overcredited score")
        if goals and not self.first_score:
            self.first_score = tick
        self.observe_points(slot, tick, goals)
        if self.shift:
            self.shift.sensors(slot)
            if self.phase == "ferry":
                cmd = self.shift.pass_command(self, slot, tick, s, image)
                if cmd is not None:
                    return cmd
            if self.phase == "home":
                return self.shift.sweep(self, slot, tick, s, image)
        x,y = map(float, s[:2]*8)
        age = tick - self.starts
        if self.phase == "exit":
            if cycle.phase is CyclePhase.COLLECT:
                if self.shift:
                    self.shift.swept = False
                self.enter("collect",tick)
            elif not (self.loaded_recovery and self._resume_loaded(slot,s,tick)):
                return self._exit_command(s, image, tick, base)
        if self.phase == "collect":
            elapsed = tick-self.starts
            load = len(c.magazine)
            # The network's leave gate sees only measured load, not qualifying IDs.
            self.loads.append(load)
            self.gain = load - self.loads[max(0, len(self.loads)-6)]
            ids = set(c.magazine).intersection(cycle.qualified_ids)
            if self.pace != BASE:
                # Any physically collected, scoreable load can be taken home.
                # Neither occupancy nor time forces the neural policy to leave.
                depart = False
                offer = bool(ids) and cycle.phase is CyclePhase.COLLECT
            else:
                depart = load >= 56 or (elapsed >= 165 and load >= 23)
                offer = (load >= 40 or (elapsed >= 104 and load >= 23)) and y > -2.45
            reason = "original"
            if not depart and offer and tick >= self.next_gate:
                if self.pace in FLEXIBLE_MODES and self.intent is None:
                    self.intent = self.decide("intent",s,base,image,tick)
                depart = self.decide("leave",s,base,image,tick)
                self.next_gate = tick+5
                reason = "policy"
            if not depart:
                if self.shift:
                    approach = self.shift.acquire(self, tick, s, image)
                    if approach is not None:
                        return approach
                return self.drive("collect",s,base,image,tick)
            if not ids or cycle.phase is not CyclePhase.COLLECT:
                return self.drive("collect",s,base,image,tick)
            if self.shift:
                if self.shift.offer_ferry(self, slot, tick, s, base, image):
                    return self.shift.pass_command(self, slot, tick, s, image)
                self.shift.target = None
                self.shift.refill = False
                self.shift.departure = (tick, y)
            self.handoff_x = float(s[0])
            if self.pace == BASE:
                self.trip = ReturnTrip(tick/10, x, c.magazine, ids)
            cycle._set_phase(CyclePhase.RETURN)
            self.points.depart(c.magazine)
            self.handoffs += 1
            departure_gain = self.gain  # enter() clears the phase's load history.
            self.enter("return",tick)
            self.events[-1].update(lane=getattr(self.trip,"lane",None), onboard=load, gain_05s=departure_gain,
                                   departure=reason)
        if self.phase == "return":
            trip = self.trip
            if trip is not None:
                trip.measure(s, c.chassis_pose()[0][2])
            # Score from any legal, settled home position, even if a wheel
            # crossed outside the ideal bump corridor.
            parking = y <= PARKING_Y
            self.ready = self.ready+1 if stopped_at_home(s) else 0
            if cycle.phase is CyclePhase.SCORE and (getattr(trip,"crossed",False) or self.ready >= SETTLE_TICKS):
                self.returns += 1
                if self.shift and self.shift.departure:
                    start, departure_y = self.shift.departure
                    self.shift.timing.completed(departure_y, (tick-start)/10)
                    self.shift.departure = None
                self.points.arrive(c.magazine, getattr(slot.custody,"ever_scored",()))
                self.points.components["home"] += 2.
                self.tape.credit(tick,2.)
                self.goal_start = goals
                self.launches = c.shots_fired
                self.enter("shoot",tick)
                self.events[-1].update(onboard=len(c.magazine), measured_bump=getattr(trip,"crossed",None))
            elif self.pace != BASE:
                # The ledger latches SCORE at the home boundary. A knockback
                # can leave the robot jammed far from the parking area with
                # SCORE still latched. Drive until the physical return ends.
                recover = (self.pace in RECOVERY_MODES and not parking
                           and cycle.phase in (CyclePhase.RETURN, CyclePhase.SCORE))
                return self.return_command(s, image, tick, recover, c)
            else:
                # Re-align after a knockback. Never stay latched in reverse
                # when the robot has been pushed clear of the chosen lane.
                if y > -2.7 and (abs(trip.lane-x)>.48 or y > -1.48):
                    trip.committed = False
                nominal = trip.drive(s)
                if np.any(nominal[:3]):
                    delta = navigator(features(trip, s, nominal, tick/10))
                    nominal[:3] = np.clip(nominal[:3]+delta,-1,1)
                return self.drive("return",s,nominal,image,tick)
        if self.phase == "shoot":
            if self.release_clock is not None:
                launched = c.shots_fired > self.launches
                reason = self.release_clock.update(
                    tick, len(c.magazine), int(c.shots_fired),
                    launched if self.time_from_launch else bool(slot.dumping or c._feed or launched))
                # A partially blocked throat may take more than 1.5 s to
                # re-engage. Keep the ordinary recovery active within the
                # six-second budget. The small-tail cap still takes priority.
                if self.time_from_launch and reason=="stalled" and len(c.magazine)>2:
                    reason = None
                if self.live_volley and self.time_from_launch:
                    reason = self._live_volley_reason(slot, tick, reason)
                # An exceptional offer must not replace an exit stall with
                # an unlimited wait for a first shot. Keep the normal fire
                # policy and measured-launch clock once a projectile leaves.
                if (self._loaded_shoot and not launched and reason is None
                        and (tick-self.starts >= 25 or not stage_d.blue_score_window_open(
                            slot.clock_s,slot.stage_d_first_inactive))):
                    reason = "recovery_timeout"
                if reason is not None:
                    return self._release_volley(slot, s, image, tick, base, goals, reason)
            flying = bool(getattr(getattr(slot.custody,"launches",None),"airborne",()))
            if self.shift and getattr(self, "closed_topup", False):
                recent_flight = flying and self.flight_clear_tick != tick
                command = self.shift.closed_pickup(self, slot, tick, s, image, recent_flight,
                                                   stopped_at_home(s))
                if command is not None:
                    return command
            status, tilted = None, False
            if tick >= self.next_gate or self.reparking:
                status, tilted = _launch_check(slot, check_pose=self.reparking)
            prelaunch = self.pace == COLLECTION and bool(c.magazine) and c.shots_fired == self.launches
            can_move = not slot.dumping and not flying and cycle.phase is CyclePhase.SCORE
            self.tilt_ticks = self.tilt_ticks + 1 if prelaunch and can_move and tilted else 0
            if prelaunch and (self.reparking or y > PARKING_Y or self.tilt_ticks >= SETTLE_TICKS):
                # Stay on this trip. A knockback or persistent tilt can block
                # the shot, but neither should pay a second arrival reward.
                if not can_move:
                    self.ready = 0
                    self.escape_until = tick
                    return PARK.copy()
                if not self.reparking:
                    self.reparking = True
                    self.ready = 0
                    self.escape_until = tick  # Exclude PARK ticks from stall detection.
                    self.events.append(dict(t=tick,kind="repark",active=True,onboard=len(c.magazine),
                                            cause="knockback" if y > PARKING_Y else "tilt"))
                if tilted or y > PARKING_Y:
                    self.ready = 0
                    return self.return_command(s,image,tick,True,c,tilt_blocked=tilted)
                # Brake as soon as the platform is level at home. Never let
                # an old escape command resume after a brief level bounce.
                self.escape_until = tick
                self.ready = self.ready+1 if stopped_at_home(s) else 0
                if self.ready < SETTLE_TICKS:
                    return PARK.copy()
                self.reparking = False
                self.events.append(dict(t=tick,kind="repark",active=False,onboard=len(c.magazine)))
            self.empty = self.empty+1 if not c.magazine and not flying else 0
            # A miss can rest on an elevated structure and still be tracked.
            # Allow two seconds for measured flights. Leave the actual launch
            # ledger intact so the simulator alone determines any later score.
            self.empty_ticks = self.empty_ticks+1 if not c.magazine else 0
            # Start turning for the next bump only once the physical dump
            # has finished. The flight ledger still owns every late credit.
            eligible = (self.pace != BASE and self.handoffs < self.trips
                          and cycle.phase is CyclePhase.LEAVE and self.empty_ticks >= 2
                          and not slot.dumping and goals > self.goal_start)
            if eligible and self.early is None:
                self.early = self.decide("turn_early",s,PARK,image,tick)
            turnaround = eligible and self.early
            # An already released projectile needs no chassis support. Preserve
            # both the learned turn choice and custody of every airborne ID.
            rolling_exit = (getattr(self, "release_on_clear", False) and turnaround
                            and self.empty_ticks >= 3 and not c._feed)
            if self.empty>=6 or self.empty_ticks>=21 or (turnaround and self.empty>=2) or rolling_exit:
                if rolling_exit and flying:
                    self.events.append(dict(t=tick, kind="exit_in_flight"))
                elif flying:
                    self.events.append(dict(t=tick, bounded_flight_wait=True))
                self.cycles += int(goals > self.goal_start)
                if self.handoffs >= self.trips:
                    return self.finish(slot,tick,"unloaded")
                self.exit_lane = self.trip.lane if self.trip is not None else x
                if self.shift:
                    self.exit_lane = self.shift.exit_x(x)
                self.trip = None
                if cycle.phase is CyclePhase.SCORE:
                    cycle._set_phase(CyclePhase.LEAVE)
                if self.shift and self.shift.offer_home(self, slot, tick, s, image):
                    return PARK.copy()
                self.enter("exit",tick)
                return PARK.copy()
            cmd = PARK.copy()
            if turnaround:
                cmd[2] = np.clip(math.atan2(s[3], s[2]) - .6*s[6], -.8, .8)
                return cmd
            if tick >= self.next_gate:
                if self.pace == COLLECTION and self.previous_status != status:
                    self.events.append(dict(t=tick,kind="shot_gate",status=status,onboard=len(c.magazine)))
                    self.previous_status = status
                if status == "ready":
                    cmd[5] = 1. if self.decide("fire",s,cmd,image,tick) else -1.
                    self.next_gate = tick + 3
            return cmd
        raise RuntimeError("Invalid stage")

    def finish(self, slot, tick, reason):
        self.rows = self.tape.close(tick)
        p = self.points
        ids = set(slot.custody.ever_scored)
        if len(ids) > p.goals or p.shots < p.goals:
            raise RuntimeError("Invalid physical score ledger")
        self.result = dict(slot=self.index,layout=self.layout,reason=reason,duration=tick/10,
                           handoffs=self.handoffs,returns=self.returns,cycles=self.cycles,
                           verified=p.goals,shots=p.shots,blue=int(slot.router.scored["blue"]),
                           new_scores=len(ids-self.preloads),preload_scores=len(ids & self.preloads),
                           repeat_scores=p.goals-len(ids),first_score=self.first_score/10 or None,
                           components=dict(p.components),reward=sum(p.components.values()),
                           samples=len(self.rows),events=self.events)
        if self.pile_views:
            self.result["pile_views"] = self.pile_views
        if self.shift_stats:
            self.result["shifts"] = self.shift_stats.report()
        return PARK.copy()

def report(episodes):
    keys = ("handoffs","returns","cycles","verified","shots","new_scores")
    totals = {k: sum(int(e[k]) for e in episodes) for k in keys}
    return dict(trials=len(episodes), **totals,
                scored_trips=sum(int(e["verified"]>0) for e in episodes),
                mean_verified=totals["verified"]/len(episodes))


def aggregate(batches):
    count = sum(b["trials"] for b in batches)
    keys = ("handoffs","returns","cycles","verified","shots","new_scores","scored_trips")
    totals = {k:sum(b[k] for b in batches) for k in keys}
    return dict(trials=count, **totals, mean_verified=totals["verified"]/count)


@dataclass
class Plan:
    stage: int = 0
    rounds: int = 0
    block: int = 0
    cursor: int = 0
    updates: int = 0
    samples: int = 0
    serial: int = 0
    eval_fields: int = 0
    learned_reference: bool = False


def checks(stage, block=0):
    return [271000 + 100*block + 10*stage + j for j in range(2)]


def training_seed(out, tag, scheduled):
    """Keep the first retry identical. Isolate a repeatedly hung rollout."""
    if not tag.endswith("_train"):
        return scheduled
    seed = scheduled
    while len(list(out.glob(f"stalled_{tag}_{seed}_*.json"))) >= 2:
        # A separate range preserves the next regular seed and held-out pairs.
        seed += 1 << 24
    return seed


def simulation_args(out):
    """Use the dedicated PhysX CPU dispatcher only for a flagged local run."""
    from frc_rebuilt.rl.camera import CAMERA_KIT_ARGS
    extra = list(CAMERA_KIT_ARGS)
    if (out / "USE_PHYSX_DISPATCHER").is_file():
        extra.append("--/physics/physxDispatcher=true")
    threads = Experiment.read(out).physics_threads
    if threads:
        extra.append(f"--/persistent/physics/numThreads={threads}")
    return extra


def advance(plan, result, baseline):
    rate = result["scored_trips"]/result["trials"]
    ready = (rate >= (.58,.58,.66,.75)[plan.stage] and
             result["mean_verified"] >= (25.,25.,48.,70.)[plan.stage]
             and result["mean_verified"] >= baseline)
    plan.rounds += 1
    reason = "continue"
    if plan.stage < 3 and (ready or plan.rounds >= (3,4,4)[plan.stage]):
        reason = "passed" if ready else "longer_practice"
        plan.stage += 1
        plan.rounds = 0
    plan.block += 1
    plan.cursor = 0
    plan.eval_fields = 0
    return reason


@contextmanager
def worker_diagnostics(stream):
    """Keep Python failures visible before Kit's fast exit and the 360 s watchdog."""
    import faulthandler
    import traceback

    def progress():
        # The watchdog thread can capture a Python stack during a blocked
        # native call. Renew only on real progress, never on a render retry.
        faulthandler.dump_traceback_later(35, repeat=True, file=stream)

    progress()
    try:
        yield progress
    except Exception:
        traceback.print_exc(file=stream)
        stream.flush()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


def rejected_step(seed, tick, rewards, done, info):
    """Use the pre-reset evidence since the live slots may already have reset."""
    stats = info.get("episode_stats", {})
    resets = {}
    for index in np.flatnonzero(done).tolist():
        row = stats.get(index, {})
        resets[index] = (row.get("terminal_phase"), row.get("terminal_reason"))
    invalid = np.flatnonzero(~np.isfinite(rewards)).tolist()
    return (f"Rejected simulator step seed={seed} tick={tick} "
            f"unhealthy={info['unhealthy']} resets={resets} nonfinite_rewards={invalid}")


def batch(env, collector, navigator, actor, seed, assisted, stage, out, progress=None, *,
          observer=None):
    import torch
    from scripts.rl.step_trace import start_trace, record_step, finish_trace
    from frc_rebuilt.rl.match_contacts import record_mechanisms
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    from frc_rebuilt.rl.spatial_ppo import choose, inputs, History
    from frc_rebuilt.rl.return_ppo import decide as steer

    start = time.perf_counter()
    n = len(env.slots)
    diagnostics = ([[] for _ in range(n)] if getattr(getattr(env, "cfg", None),
                                                    "fuel_skirt", False) else None)
    env.rng = np.random.default_rng([seed,2])
    from scripts.rl.shift_play import configure
    configure(env, getattr(actor, "strategy", False))
    obs = env.reset_slots(range(n))
    fields = []
    for i, slot in enumerate(env.slots):
        layout = slot.cycle_v2_stats["fuel_layout"]
        if (len(slot.controller.magazine) != 8 or slot.router.sandbox
                or layout != ("random" if i%2 else "official")):
            raise RuntimeError("Invalid staging")
        slot.router.strict_eligibility = True
        slot.router.rng.seed(int(slot.stage_d_episode_seed))
        fields.append(Driver(slot,actor,i,layout,assisted,(1,1,2,99)[stage],
                             pace=getattr(actor, "pace", BASE)))
        fields[-1].pickup_clearance = getattr(getattr(env, "cfg", None), "pickup_clearance", False)
    history = None
    bound = (400,400,760,1599)[stage]
    try:
        trace = start_trace(out, env, seed)
    except OSError as error:
        print("STEP_TRACE_UNAVAILABLE", error, flush=True)
        trace = None
    for tick in range(bound+1):
        if tick%10 == 0:
            check_commit()
            if (out/"STOP").exists():
                raise InterruptedError("Stop requested")
        commands = np.tile(PARK,(n,1))
        # The frozen collector's recurrent state continues during return
        # on longer stages so the next trip starts with current observations.
        if stage >= 2 or any(a.phase in ("exit","collect") and a.result is None for a in fields):
            frames, state = inputs(obs,"cuda")
            if getattr(actor, "unified", False):
                commands = actor.observe(frames,state,tick)
            else:
                with torch.no_grad():
                    row,commands = choose(collector,frames,state,history,explore=False)
                history = History(row.memory,state,torch.zeros(n,dtype=torch.bool,device="cuda"))
            if assisted:
                align_exit(obs["proprio"],commands)
        if not np.isfinite(obs["proprio"]).all():
            raise RuntimeError("Invalid pose")
        for i,(a,slot) in enumerate(zip(fields,env.slots)):
            if a.result is not None:
                commands[i] = PARK
                continue
            s = obs["proprio"][i]
            age = tick-a.starts
            short = stage < 2
            timeout = (tick==bound or (short and (
                (a.phase in ("exit","collect") and tick>=200)
                or (a.phase=="return" and age>=160) or (a.phase=="shoot" and age>=120))))
            if timeout:
                c = slot.controller
                goals = int(slot.custody.fresh_score+slot.custody.recycled_score)
                a.observe_points(slot, tick, goals)
                commands[i] = a.finish(slot,tick,"horizon" if tick==bound else "timeout_"+a.phase)
            else:
                commands[i] = a.act(slot,s,obs["surround"][i],tick,commands[i],
                                    lambda x: steer(navigator,x,explore=False)[0])
            a.path.append([tick,a.phase,round(float(s[0])*8,4),round(float(s[1])*8,4),
                           len(slot.controller.magazine),a.points.shots,a.points.goals,
                           *[round(float(v),4) for v in commands[i]]])
            # Match the existing trace by index. Preserve the action row format
            # for old readers and keep diagnostic measurements out of rewards.
            a.motion.append([round(float(v),5) for v in s[2:7]])
            if diagnostics is not None:
                record_mechanisms(diagnostics[i], slot.controller, tick)
        if tick % 20 == 0:
            print("OVERNIGHT_TICK",tick,[(a.phase,a.points.load,a.points.goals) for a in fields],
                  round(tick*n/max(.001,time.perf_counter()-start),2),flush=True)
            if progress is not None:
                progress()
        if all(a.result is not None for a in fields):
            finish_trace(trace, tick, env.slots, fields, obs["proprio"])
            break
        if not np.isfinite(commands).all() or np.max(np.abs(commands))>1.00001:
            raise RuntimeError("Invalid controller action")
        if trace is not None:
            record_step(trace, tick, env.slots, fields, obs["proprio"], commands)
        if observer is not None:
            observer.before(tick, env.slots, fields, obs["proprio"], commands)
        obs,legacy,done,info = env.step(commands)
        if info["unhealthy"] or np.any(done) or not np.isfinite(legacy).all():
            raise RuntimeError(rejected_step(seed, tick, legacy, done, info))
        if observer is not None:
            observer.after(tick, env.slots, obs["proprio"])
    elapsed = time.perf_counter()-start
    episodes=[a.result for a in fields]
    if diagnostics is not None:
        for episode, changes in zip(episodes, diagnostics):
            episode["mechanism_changes"] = changes
    for e in episodes:
        if e["verified"]>e["blue"] or not np.isfinite(e["reward"]):
            raise RuntimeError("Bad score/reward")
    return fields, dict(**report(episodes), seconds=round(elapsed,2),
                        field_steps_per_s=round(tick*n/elapsed,3),ticks=tick,
                        official=report(episodes[::2]), random=report(episodes[1::2]))


def atomic(path, writer):
    tmp = path.with_suffix(path.suffix+".tmp")
    writer(tmp)
    for i in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 5:
                raise
            time.sleep(.2)


def write_json(path, obj):
    data=json.dumps(obj,allow_nan=False)
    atomic(path,lambda p:p.write_text(data,encoding="utf8"))


def recovery_credit_mode(out, history):
    """Pin the V5 recovery experiment across watchdog restarts."""
    request = out/"recovery_credit.txt"
    mode = request.read_text(encoding="utf-8-sig").strip() if request.exists() else None
    previous = next((r["ppo"] for r in reversed(history) if "ppo" in r), {})
    prior = previous.get("recovery_credit", {}).get("mode")
    if mode not in (None, "trip_v1") or prior is not None and prior != mode:
        raise ValueError("Unknown or changed recovery_credit.txt for this run")
    return mode


def worker(args,env,progress=None):
    import copy
    import torch
    from scripts.rl import leave_trial, pile_trial, unified_trial
    from frc_rebuilt.rl import unified_ppo
    from scripts.rl.train_recovery import load_drivers
    from frc_rebuilt.rl.score_ppo import (ScorePolicy, NeuralScorePolicy, FlexibleScorePolicy,
                                         OpeningScorePolicy, RecoveryScorePolicy, decide, update,
                                         extend_checkpoint, option_groups, add_intent, add_opener,
                                         add_recovery, CollectionScorePolicy, add_collection,
                                         collection_weights)

    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    collector,navigator,origin=load_drivers(args)
    collector.to("cuda")
    device = next(collector.parameters()).device if isinstance(collector, torch.nn.Module) else "cpu"
    origin.pop("recovery_version",None)
    origin.update(version="score_v1",seed=args.seed,train_batches=args.train_batches)
    learner=ScorePolicy()
    opt=torch.optim.Adam(learner.parameters(),lr=.0009)
    policy=copy.deepcopy(learner)
    plan=Plan()
    out=args.out
    dispatcher = getattr(args, "physx_dispatcher", False)
    physics_threads = getattr(args, "physics_threads", 0)
    champion_pace = BASE
    imitation_sha256 = None
    experiment = Experiment.read(out)
    neural = experiment.challenger != BASE
    collection = experiment.challenger == COLLECTION
    recovery = experiment.challenger in RECOVERY_MODES
    opening = recovery or experiment.challenger == OPEN
    flexible = opening or experiment.challenger == FLEX
    history=[]
    champion=copy.deepcopy(learner.state_dict())
    champion_opt=copy.deepcopy(opt.state_dict())
    latest=out/"latest.pt"
    if latest.exists():
        ck=torch.load(latest,map_location="cpu",weights_only=True)
        if ck["origin"]!=origin:
            raise RuntimeError("Checkpoint mismatch")
        if ck.get("architecture") in NEURAL_MODES and not (out/"cycle_plan.json").exists():
            raise RuntimeError("Restore the neural run's cycle_plan.json before resuming")
        collection = collection or ck.get("architecture") == COLLECTION
        recovery = recovery or ck.get("architecture") in RECOVERY_MODES
        opening = recovery or opening or ck.get("architecture") == OPEN
        flexible = flexible or opening or ck.get("architecture") == FLEX
        neural = neural or flexible or ck.get("architecture") == LEARNED
        resumed_unified = unified_trial.has_unified(ck["policy"])
        if resumed_unified:
            if not collection or ck["architecture"] != COLLECTION:
                raise RuntimeError("Unified checkpoint requires a V5 run")
            learner,opt = unified_trial.restore(ck,device=device)
        elif neural:
            directory = out.with_name(out.name+"-audit")
            def read(name):
                return torch.load(directory/name, map_location="cpu", weights_only=True)
            if ck.get("architecture") not in NEURAL_MODES:
                extend_checkpoint(ck, read("return_drive_v1.pt"), read("leave_v1.pt"))
            if flexible and ck["architecture"] == LEARNED:
                add_intent(ck)
            if opening and ck["architecture"] == FLEX:
                add_opener(ck, read("exit_drive_v3.pt"))
            if recovery and ck["architecture"] == OPEN:
                add_recovery(ck,read("pickup_value_v4.pt"))
            if collection and ck["architecture"] == RECOVER:
                init = collection_weights(directory)
                add_collection(ck,init)
                imitation_sha256 = init.get("imitation_sha256")
                if imitation_sha256:
                    print("RETURN_IMITATION_INIT",imitation_sha256,flush=True)
            if collection:
                learner = pile_trial.configure(CollectionScorePolicy(), ck["policy"])
            elif recovery:
                learner = RecoveryScorePolicy()
            elif opening:
                learner = OpeningScorePolicy()
            else:
                learner = FlexibleScorePolicy() if flexible else NeuralScorePolicy()
            policy = copy.deepcopy(learner)
            base_params = [p for k,p in learner.named_parameters()
                           if k.startswith(("actor.", "critic.", "encoder.", "log_std."))]
            opt = torch.optim.Adam([dict(params=base_params), *option_groups(learner)], lr=.0009)
        plan=Plan(**ck["plan"])
        if not resumed_unified:
            learner.load_state_dict(ck["policy"],strict=True)
            opt.load_state_dict(ck["optimizer"])
        champion,champion_opt=ck["champion"],ck["champion_opt"]
        champion_pace = ck.get("champion_pace", BASE)
        if champion_pace not in MODES:
            raise RuntimeError("Unknown retained controller")
        history=ck["history"]
        torch.set_rng_state(ck["rng"])
        if plan.eval_fields and (plan.eval_fields!=args.num_envs or
                                 history[-1].get("physx_dispatcher",False) != dispatcher or
                                 history[-1].get("physics_threads",0) != physics_threads):
            # Keep both sides on identical field counts and physics scheduling.
            plan.cursor=args.train_batches
            plan.eval_fields=0
    elif neural:
        raise ValueError("Direct return requires a saved score policy to warm-start")
    recovery_credit = recovery_credit_mode(out, history)
    branch = None
    if (getattr(args, "contact_contract", None) or (out/"match_repairs.json").exists()
            or (latest.exists() and ("contact_contract" in ck or "match_branch" in ck))):
        from scripts.rl.resume_match import validate_resume
        if not latest.exists():
            raise ValueError("Missing repaired branch checkpoint")
        branch = validate_resume(args, ck, recovery_credit, experiment)
    if recovery_credit:
        print("RECOVERY_CREDIT", recovery_credit, flush=True)
    print("OVERNIGHT_READY", json.dumps(origin),env.fuel_per_env,len(env.cameras),vars(plan),flush=True)
    while plan.block < args.blocks:
        if (out/"STOP").exists():
            raise InterruptedError("Stop requested")
        if experiment.end_epoch and time.time() >= experiment.end_epoch:
            write_json(out/"DAY_COMPLETE", dict(plan=vars(plan), end_epoch=experiment.end_epoch))
            print("OVERNIGHT_COMPLETE time budget",vars(plan),flush=True)
            return
        stage=plan.stage
        block=plan.block
        j=plan.cursor-args.train_batches
        training=j<0
        # Lock the candidate through paired validation, even on worker restart.
        # The retained controller stays independent of the experiment settings.
        trial_pace = (experiment.challenger if stage == 3 else BASE)
        if j > 0 and stage == 3:
            trial_pace = history[-1].get("trial_pace", BASE)
        if not branch and training and trial_pace == COLLECTION and not plan.eval_fields:
            from scripts.rl.historical_eval import run_one
            if run_one(out, history, origin, env, collector, navigator, dispatcher,
                       physics_threads, experiment.end_epoch, batch, write_json, progress):
                # Recheck STOP and budget between probes and before the next PPO step.
                continue
        if training:
            kind="train"
            seed=args.seed+plan.updates+(branch["seed_offset"] if branch else 0)
        else:
            kind="control" if j%2==0 else "candidate"
            plan.eval_fields=args.num_envs
            seed=checks(stage,block)[j//2]
        assisted=stage==0
        tag=f"{plan.serial+1:04d}_{kind}"
        scheduled_seed = seed
        restart = None
        unified_init = None
        shift_init = None
        if training:
            seed = training_seed(out, tag, scheduled_seed)
            if seed != scheduled_seed:
                print("STALLED_TRAINING_RETRY",tag,scheduled_seed,seed,flush=True)
            if branch and plan.serial == branch["serial"]:
                # evaluation_pair reads this real restart marker before older
                # comparison results. The base snapshot remains byte-identical.
                restart = dict(**branch["reference"], neural_selection=dict(reason="repaired_branch"))
            if branch and trial_pace == COLLECTION and not hasattr(learner, "legacy"):
                shift_init = leave_trial.activate(out, plan, history, origin, learner, opt)
                if not shift_init:
                    shift_init = leave_trial.anticipate(out, plan, history, origin, learner, opt)
                if shift_init:
                    print("SHIFT_TRIAL_START", tag, json.dumps(shift_init), flush=True)
            if not branch and trial_pace == COLLECTION:
                learner,opt,unified_init = unified_trial.activate(
                    out,plan,history,origin,learner,opt,collector,device=device)
                if unified_init:
                    print("UNIFIED_START",tag,json.dumps(unified_init),flush=True)
            if not branch and trial_pace == COLLECTION and not hasattr(learner,"legacy"):
                from scripts.rl.training_restart import maybe_restart
                learner, opt, restart = maybe_restart(
                    out, plan, history, origin, trial_pace, learner, opt)
                if restart:
                    print("TRAINING_RESTART", tag, json.dumps(restart), flush=True)
                if pile_trial.activate(out, plan, history, learner, opt):
                    print("PILE_TRIAL_START", tag, flush=True)
                if pile_trial.activate_fullness(out, plan, history, learner, opt):
                    print("FULL_LOAD_START", tag, flush=True)
                if pile_trial.activate_navigation(out, plan, history, learner, opt):
                    print("NAVIGATION_TRIAL_START", tag,
                          history[-1]["comparison"]["neural_winner"]["source"], flush=True)
        pair, reference = None, None
        if not training and trial_pace == COLLECTION:
            from scripts.rl.neural_selection import evaluation_pair
            pair, reference = evaluation_pair(out, history, j, origin, learner)
        control_pace = COLLECTION if pair else champion_pace
        print("BATCH_START",tag,STAGES[stage],seed,args.num_envs,flush=True)
        if pair:
            print("NEURAL_PAIR",tag,json.dumps(pair),flush=True)
        if kind=="control":
            weights = reference["policy"] if pair else champion
            if collection:
                model = unified_trial.inference(weights,device=device)
            else:
                policy.load_state_dict(weights)
                model=policy
        else:
            model=learner
        model.train(training)
        def actor(x,k,*,surround=None):
            # First comparison uses the previous controller without stall overrides.
            if kind=="control" and not pair and not plan.learned_reference:
                if k in ("pickup_retry","return_retry"):
                    return 0,None
                if k=="leave":
                    return int(x[8]*64>=50),None
            return decide(model,x,k,explore=training,surround=surround)
        unified = hasattr(model,"legacy")
        if training and recovery_credit and (unified or trial_pace != COLLECTION):
            raise ValueError("Trip recovery credit requires the V5 collection policy")
        if unified:
            actor = unified_ppo.MatchActor(model,training)
            print("UNIFIED_POLICY",tag,kind,device,flush=True)
        actor.pace = control_pace if kind == "control" else trial_pace
        actor.strategy = getattr(model, "strategy", None) is not None
        actor.anticipate = bool(getattr(getattr(model, "strategy", None), "anticipate", False))
        actor.train_conversions = actor.anticipate and training
        from scripts.rl.shift_play import sweep_guard
        actor.sweep_exit = actor.strategy and sweep_guard(history, kind, pair)
        actor.log_shifts = bool(pair and getattr(learner, "strategy", None) is not None)
        if actor.strategy:
            print("SHIFT_STRATEGY",tag,kind,flush=True)
        actor.piles = getattr(model, "pile", None) is not None
        actor.navigation = getattr(model, "navigation", None) is not None
        if actor.navigation:
            print("NAVIGATION_MAP", tag, kind, flush=True)
        capacity = (float(model.fullness.capacity) if getattr(model,"fullness",None) is not None
                    else None)
        actor.reward_capacity = capacity if training else None
        actor.turn_recovery = (collection and
                               pile_trial.turn_recovery(history,kind,pair,capacity))
        if actor.turn_recovery:
            print("TURN_RECOVERY",tag,flush=True)
        if capacity is not None:
            print("FULL_LOAD", tag, capacity, "training_bonus", training, flush=True)
        actor.log_piles = bool(pair and getattr(learner, "pile", None) is not None)
        if actor.piles:
            print("PILE_ATTENTION", tag, kind, flush=True)
        if neural and not unified:
            model.learned_return = actor.pace != BASE
            if recovery:
                model.use_pickup_value = actor.pace in RECOVERY_MODES
            if collection:
                model.use_collection = actor.pace == COLLECTION
        print("CYCLE_PACE",tag,actor.pace,"retained",champion_pace,flush=True)
        fields,stats=batch(env,collector,navigator,actor,seed,assisted,stage,out,progress=progress)
        rec=dict(label=tag,block=block,stage=STAGES[stage],kind=kind,seed=seed,
                 empty_wait_cap_s=2.,physx_dispatcher=dispatcher,
                 assisted=assisted, pace=actor.pace, trial_pace=trial_pace,
                 physics_threads=physics_threads, **stats)
        if branch:
            rec["contact_contract"] = args.contact_contract
        if actor.strategy:
            rec["shift_trial"] = 1
            rec["sweep_exit"] = actor.sweep_exit
            if actor.anticipate:
                rec["anticipate"] = True
            if shift_init:
                rec["shift_init"] = shift_init
        if actor.strategy or (pair and getattr(learner, "strategy", None) is not None):
            rec["shifts"] = [a.result["shifts"] for a in fields]
        if pair:
            rec["neural_pair"] = pair
        if unified:
            rec["unified_trial"] = 1
            if unified_init:
                rec["unified_init"] = unified_init
        if actor.piles:
            rec["pile_trial"] = 1
        if actor.navigation:
            rec["navigation_trial"] = 1
        if actor.turn_recovery:
            rec["turn_recovery"] = True
        if capacity is not None:
            rec["full_load"] = capacity
            rec["load_bonus"] = [a.result.get("components",{}).get("full_load",0.)
                                 for a in fields]
        if stage == 3:
            rec["auto_verified"] = [a.path[200][6] for a in fields]
            rec["peak_held"] = [max(row[4] for row in a.path) for a in fields]
        if seed != scheduled_seed:
            rec["replaced_stalled_seed"] = scheduled_seed
        if training:
            if restart:
                rec["training_restart"] = restart
            if imitation_sha256:
                rec["return_imitation_init"] = imitation_sha256
                imitation_sha256 = None
            if unified:
                def report_update(epoch, chunk, total):
                    print("TRIP_TICK unified_ppo",tag,epoch,chunk,total,flush=True)
                    if progress is not None:
                        progress()
                metrics=unified_ppo.update(actor,opt,[a.rows for a in fields],
                                           progress=report_update)
            else:
                metrics=update(learner,opt,[a.rows for a in fields],
                               recovery_credit=recovery_credit)
            if metrics["samples"]==0:
                raise RuntimeError("No real policy samples")
            plan.updates+=1
            plan.samples+=metrics["samples"]
            rec.update(ppo=metrics)
        plan.serial+=1
        plan.cursor+=1
        rec.update(updates=plan.updates,total_samples=plan.samples)
        history.append(rec)
        if plan.cursor==args.train_batches+4:
            window=history[-4:]
            if ([(b["seed"],b["trials"]) for b in window[::2]] !=
                    [(b["seed"],b["trials"]) for b in window[1::2]]):
                raise RuntimeError("Unmatched validation")
            control,candidate=aggregate(window[::2]),aggregate(window[1::2])
            if any(b.get("neural_pair") != pair or
                   b.get("pace", BASE) != (control_pace if b["kind"]=="control" else trial_pace)
                   for b in window):
                raise RuntimeError("Controller changed within a paired validation")
            keep=paired_win(control, candidate,
                            guarded=stage == 3 and (trial_pace != BASE or champion_pace != BASE))
            if pair:
                # The winner is a training benchmark. The previous release
                # and its Adam state remain separate from this competition.
                if not keep:
                    if hasattr(learner,"legacy") or unified_trial.has_unified(reference["policy"]):
                        learner,opt = unified_trial.restore(reference,device=device)
                    else:
                        learner, opt = pile_trial.restore(learner, opt, reference)
            elif keep:
                plan.learned_reference=True
                champion_pace=trial_pace
                champion=copy.deepcopy(learner.state_dict())
                champion_opt=copy.deepcopy(opt.state_dict())
            elif candidate["mean_verified"] < .80*control["mean_verified"]:
                if collection:
                    learner, opt = pile_trial.restore(learner, opt, dict(
                        policy=champion, optimizer=copy.deepcopy(champion_opt)))
                else:
                    learner.load_state_dict(champion)
                    opt.load_state_dict(copy.deepcopy(champion_opt))
            outcome=candidate if keep else control
            verdict=advance(plan,outcome,control["mean_verified"])
            rec["comparison"]=dict(control=control,candidate=candidate,accepted=keep,
                                    retained_pace=COLLECTION if pair else champion_pace,
                                    verdict=verdict,next_stage=STAGES[plan.stage])
            if pair:
                rec["comparison"].update(neural_winner=pair["candidate" if keep else "reference"],
                                         release_pace=champion_pace)
            print("COMPARISON",json.dumps(rec["comparison"]),flush=True)
        write_json(out/(tag+".json"),dict(summary=rec,episodes=[a.result for a in fields],
                                              paths=[a.path for a in fields],
                                              motion=[a.motion for a in fields]))
        payload=dict(origin=origin,plan=vars(plan),history=history,policy=learner.state_dict(),
                     optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                     champion=champion,champion_opt=champion_opt,champion_pace=champion_pace,
                     architecture=COLLECTION if collection else RECOVER if recovery else OPEN if opening else FLEX if flexible
                     else LEARNED if neural else "score_v1")
        if branch:
            payload.update(contact_contract=args.contact_contract, match_branch=branch)
        atomic(latest,lambda p:torch.save(payload,p))
        if training or "comparison" in rec:
            atomic(out/(tag+".pt"),lambda p:torch.save(payload,p))
        # Checkpoint history is authoritative after an interrupted write.
        atomic(out/"metrics.jsonl",lambda p:p.write_text("".join(
            json.dumps(v,allow_nan=False)+"\n" for v in history),encoding="utf8"))
        print("BATCH_DONE",json.dumps(rec,allow_nan=False),flush=True)
    write_json(out/"COMPLETE",dict(plan=vars(plan)))
    print("OVERNIGHT_COMPLETE",vars(plan),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","collector","navigator"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--num-envs",type=int,default=6)
    p.add_argument("--seed",type=int,default=37210)
    p.add_argument("--blocks",type=int,default=12)
    p.add_argument("--train-batches",type=int,default=8)
    args=p.parse_args()
    if (args.num_envs<2 or args.num_envs%2 or args.train_batches<1 or
            args.blocks<1 or args.seed<0 or args.seed+args.blocks*args.train_batches>=271000):
        p.error("Invalid run settings or validation overlap")
    from frc_rebuilt.rl.auxiliary_memory import check_commit
    check_commit(starting=True,assessment_fields=args.num_envs)
    args.out.mkdir(parents=True,exist_ok=True)
    if any((args.out/name).exists() for name in ("STOP", "COMPLETE", "DAY_COMPLETE")):
        return
    if not (args.out/"config.json").exists():
        write_json(args.out/"config.json",{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()})
    simulate(args,worker)


def simulate(args,runner, *, shared_field=False, route_factory=None):
    """Use the identical scene, render, physics and sensor checks for evaluation."""
    os.environ.update(FRC_FIELD="official",FRC_REQUIRE_VIEW_DEPTH="1")
    sys.argv=sys.argv[:1]
    extra = simulation_args(args.out)
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,extra_args=extra))
    try:
        import carb
        args.physx_dispatcher = bool(carb.settings.get_settings().get("/physics/physxDispatcher"))
        args.physics_threads = Experiment.read(args.out).physics_threads
        if args.physics_threads:
            actual = carb.settings.get_settings().get("/persistent/physics/numThreads")
            if actual != args.physics_threads:
                raise RuntimeError(f"Unexpected PhysX worker thread setting {actual}")
            print("PHYSX_THREADS", actual, flush=True)
        print("PHYSX_CPU_DISPATCHER", args.physx_dispatcher, flush=True)
        from scripts.rl.train_spatial import environment_config
        from frc_rebuilt.rl.vec_env import VecCompetitionEnv
        cfg=environment_config("sustained_collect",7511,args.num_envs)
        from frc_rebuilt.rl.match_contacts import configure
        args.contact_contract = configure(args.out, cfg)
        # Same external catch screens on both sides of a strategy comparison.
        from scripts.rl.leave_trial import catch_lobs
        cfg.catch_lobs = shared_field or catch_lobs(args.out)
        if args.contact_contract:
            print("MATCH_CONTACTS", json.dumps(args.contact_contract), flush=True)
        cfg.stage_d_opener_span_s=160.
        cfg.stage_d_score_deadline_guard=True
        cfg.balanced_collection_layouts=True
        cfg.defer_usd=True
        # Kit fast shutdown can otherwise hide an exception during camera
        # initialization, before the rollout diagnostic handler is active.
        with worker_diagnostics(sys.__stderr__):
            if shared_field:
                from frc_rebuilt.rl.team_env import TeamEnv
                env=TeamEnv(cfg)
                # configure() verified this exact USD before constructing the scene.
                env.team_template_sha256=(args.contact_contract or {}).get("sha256")
            elif route_factory is not None:
                env=route_factory(cfg)
            else:
                env=VecCompetitionEnv(cfg)
        try:
            cameras = 0 if route_factory is not None and not shared_field else 4*args.num_envs
            if (env.fuel_per_env!=504 or len(env.cameras)!=cameras or
                    not cfg.stage_d_mask_ineligible_fire or cfg.stage_d_auto_score_press):
                raise RuntimeError("Unexpected physics or scoring contract")
            # Use the supervisor's original stderr descriptor, not Kit's logger.
            with worker_diagnostics(sys.__stderr__) as progress:
                try:
                    runner(args,env,progress=progress)
                except InterruptedError:
                    if not (args.out/"STOP").exists():
                        raise
        finally:
            env.close()
    finally:
        app.close()


if __name__=="__main__":
    main()
