"""Opt-in, block-scoped traffic and transit experiment for the shared field.

Uses the same team weights, masks and observation width. No field object, true
FUEL coordinates or fixed lane assignment enters the policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from .team_play import CHANNELS

# Spare only on the drive call. Strategy decisions continue to see the original
# timing fields, and radio 'sent'/'age' remain available on both calls.
DRIVE_INPUTS = slice(45, 53)
assert CHANNELS.index("sent") >= DRIVE_INPUTS.stop - 45


@dataclass(frozen=True)
class Profile:
    first_index: int
    peak_translation: float
    version: int = 1
    yield_crossing: bool = False
    trench_escape: bool = False
    closed_topup: bool = False
    window_advice: bool = False
    spacing: bool = False
    trench_option: bool = False
    camera_pickup: bool = False
    check_mouth: bool = False
    clock_only: bool = False
    clear_home: bool = False
    keep_crossing: bool = False
    inner_bump: bool = False
    post_clearance: bool = False
    guarded_clock: bool = False
    check_fold: bool = False
    ramp_queue: bool = False
    trench_return: bool = False
    clear_exit: bool = False
    protect_lip: bool = False
    cycle_budget: bool = False
    pickup_memory: bool = False
    close_margin: bool = False
    adaptive_cycle: bool = False
    adaptive_pickup: bool = False
    efficient_exit: bool = False
    reset_approach: bool = False
    return_traffic: bool = False
    loaded_lip: bool = False
    live_volley: bool = False
    side_pickup: bool = False
    strategic_ferry: bool = False
    agile: bool = False
    turn_brake: bool = False
    slide_guard: bool = False

    def __post_init__(self):
        if (self.version != 1 or type(self.first_index) is not int or self.first_index < 3
                or any(type(v) is not bool for v in (self.yield_crossing, self.trench_escape,
                                                      self.closed_topup, self.window_advice, self.spacing,
                                                      self.trench_option, self.camera_pickup, self.check_mouth,
                                                      self.clock_only, self.clear_home, self.keep_crossing,
                                                      self.inner_bump, self.post_clearance,
                                                      self.guarded_clock, self.check_fold,
                                                      self.ramp_queue, self.trench_return, self.clear_exit,
                                                      self.protect_lip, self.cycle_budget,
                                                      self.pickup_memory, self.close_margin,
                                                      self.adaptive_cycle,self.adaptive_pickup,
                                                      self.efficient_exit,self.reset_approach,
                                                      self.return_traffic,self.loaded_lip,self.live_volley,
                                                      self.side_pickup,self.strategic_ferry,self.agile,
                                                      self.turn_brake,self.slide_guard))
                or (self.slide_guard and not self.post_clearance)
                or (self.turn_brake and not self.agile)
                or (self.agile and not (self.camera_pickup and self.spacing and self.yield_crossing))
                or (self.strategic_ferry and not (self.closed_topup and self.window_advice))
                or (self.side_pickup and not self.adaptive_pickup)
                or (self.live_volley and not self.window_advice)
                or (self.return_traffic and not (self.spacing and self.yield_crossing and self.adaptive_cycle))
                or (self.loaded_lip and not self.trench_escape)
                or (self.adaptive_cycle and not self.cycle_budget)
                or (self.adaptive_pickup and not self.pickup_memory)
                or (self.efficient_exit and not self.keep_crossing)
                or (self.reset_approach and not (self.ramp_queue and self.keep_crossing))
                or (self.close_margin and not self.window_advice)
                or (self.pickup_memory and not self.camera_pickup)
                or (self.cycle_budget and not self.window_advice)
                or (self.protect_lip and not self.trench_return)
                or ((self.trench_return or self.clear_exit) and not self.guarded_clock)
                or ((self.check_mouth or self.check_fold) and not self.trench_option)
                or (self.inner_bump and not self.trench_escape)
                or (self.clear_home and not self.spacing)
                or (self.first_index-3) % 8 or not .70 <= self.peak_translation <= 1.):
            raise ValueError("Invalid team transit trial")
        if self.clock_only and (self.peak_translation != .70 or not self.window_advice or
                                self.record().keys() - {"first_index","version","peak_translation",
                                                        "window_advice","clock_only"}):
            raise ValueError("Timing-only trial cannot change motion or recovery")
        if self.guarded_clock and (self.peak_translation != .70 or
                set(self.record()) - {"ramp_queue","trench_return","clear_exit","protect_lip"} != {"first_index","version","peak_translation","window_advice",
                                        "guarded_clock","post_clearance","keep_crossing"}):
            raise ValueError("Guarded clock trial requires timing and mechanical clearance controls")

    def record(self):
        # Preserve the exact v1 schema for checkpoints made before these options.
        return {k:v for k,v in asdict(self).items() if v is not False}


def split_controls(profile):
    """Separate clock advice from all transit features, masks and pressure costs."""
    if profile is None:
        return None, False
    return (None if profile.clock_only or profile.guarded_clock else profile), profile.window_advice


def profile_for(run: Path, index: int):
    """An explicit file selects one block of six PPO and two evaluation matches."""
    if index < 3:
        return None
    start = index - (index-3) % 8
    path = run / f"team_tempo_{start:04}.json"
    if not path.exists():
        return None
    profile = Profile(**json.loads(path.read_text(encoding="utf-8-sig")))
    if profile.first_index != start:
        raise ValueError("Trial file does not match the requested block")
    return profile


class Traffic:
    """Relative field motion at decision time, derived only from shared odometry."""

    def __init__(self, state, *, horizon=.55):
        xy = state[:, :2] * 8.
        vel = state[:, 4:6] * 4.
        self.xy, self.velocity = xy, vel
        rel = xy[None, :, :] - xy[:, None, :]
        dv = vel[None, :, :] - vel[:, None, :]
        current = np.linalg.norm(rel, axis=2)
        np.fill_diagonal(current, np.inf)
        # Closest point over a short horizon of measured motion. Ignore
        # diverging trajectories instead of penalizing every nearby teammate.
        time = np.clip(-(rel*dv).sum(2) / np.maximum((dv*dv).sum(2), 1e-5), 0., horizon)
        closest = np.linalg.norm(rel + time[..., None]*dv, axis=2)
        np.fill_diagonal(closest, np.inf)
        rows = np.arange(len(xy))
        j = closest.argmin(1)
        self.closest = closest[rows, j]
        self.nearest = current.min(1)
        self.unit = rel / np.maximum(current[..., None], .01)
        self.current, self.predicted = current, closest
        # The actor can choose which way to avoid the most likely conflict.
        # Rescale the features near the robot and fade them out in open space.
        weight = np.clip((2.6-self.closest)/1.3, 0., 1.)
        inputs = np.column_stack((rel[rows,j]/3., dv[rows,j]/4.,
                                  time[rows,j]/horizon, self.closest/2.6,
                                  state[j,8], state[j,15]))
        self.inputs = weight[:,None]*np.clip(inputs, -1., 1.)

    def drive_state(self, state):
        enriched = state.copy()
        enriched[:, DRIVE_INPUTS] = self.inputs
        return enriched

    def pressure_cost(self, commands, active):
        # Charge the driver pushing toward an imminent conflict. An idle,
        # retreating or tangential robot is not penalized for being approached.
        into = np.maximum(0., (commands[:,None,:2] * self.unit).sum(2))
        risk = np.clip((1.32-self.predicted)/.35, 0., 1.)
        imminent = np.clip((2.25-self.current)/1.05, 0., 1.)
        return .025 * active * np.minimum(1., (risk*imminent*into).max(1))

    def translation(self, i, phase, command, overridden, peak, *, agile=False):
        """Fraction of the calibrated driver request. Keep yaw independent."""
        pickup = agile and phase=="collect" and command[3]>.25
        if (overridden or (not pickup and (phase not in ("exit", "return") or command[3] > .25))
                or max(command[5:]) > .25):
            return .70
        x, y = self.xy[i]
        strength = math.hypot(command[0], command[1])
        # Fade back to the trained gain for precision maneuvers and braking.
        # Never accelerate a command into a teammate, end wall or sidewall.
        if strength <= .35 or (phase == "return" and y <= -4.35):
            return .70
        clearance = (self.closest[i] - 1.55) / .85
        if agile:
            # Check the requested heading too. The nearest moving teammate
            # can change when accelerating from a standstill.
            speed = 4.59*.70*peak*command[:2]
            velocity = self.velocity[i]
            for dt in (.35,.7):
                projected = self.xy[i]+.15*velocity+(dt-.15)*speed
                if pickup and (abs(projected[0])>3.20 or abs(projected[1])>2.05):
                    return .70
                for j,xy in enumerate(self.xy):
                    if j!=i and math.dist(projected,xy+dt*self.velocity[j])<1.65:
                        return .70
            if pickup:
                coast = .10+math.hypot(*speed)/6
                if (abs(command[2])>.45 or abs(x)>3.20 or abs(y)>2.05
                        or abs(x+coast*speed[0])>3.20 or abs(y+coast*speed[1])>2.05):
                    return .70
        if x*command[0] > 0 and abs(command[0]) > .20:
            clearance = min(clearance, (3.25-abs(x))/.90)
        if y*command[1] > 0 and abs(command[1]) > .20:
            clearance = min(clearance, (7.1-abs(y))/1.30)
        gain = max(0., min(1., float(clearance), (strength-.35)/.40,
                           (.65-abs(float(command[2])))/.35))
        return .70 + (peak-.70)*gain


class Metrics:
    """Diagnostics separate from verified goals and independently replayable."""
    def __init__(self):
        self.faster = self.close_slow = self.transit = 0
        self.cost = 0.
        self.at_30 = self.at_105 = self.at_130 = None

    def step(self, traffic, drivers, slots, commands, override, active, peak, *, agile=False):
        costs = traffic.pressure_cost(commands, active)
        self.cost += float(costs.sum())
        for i, (slot, driver) in enumerate(zip(slots, drivers, strict=True)):
            scale = traffic.translation(i, driver.phase, commands[i], override[i], peak,agile=agile)
            slot.controller.keyboard_translation_scale = scale
            self.faster += int(scale > .701)
            if driver.phase in ("exit","return"):
                self.transit += 1
                if traffic.nearest[i] < 1.25 and math.hypot(*traffic.velocity[i]) < .30:
                    self.close_slow += 1
        return costs

    def scores(self, tick, total):
        if tick == 300:
            self.at_30 = total
        elif tick == 1050:
            self.at_105 = total
        elif tick == 1300:
            self.at_130 = total

    def report(self, total):
        return dict(faster_robot_s=self.faster/10, transit_robot_s=self.transit/10,
                    close_slow_robot_s=self.close_slow/10, pressure_cost=round(self.cost,3),
                    first_30=self.at_30, last_55=total-self.at_105, last_30=total-self.at_130)
