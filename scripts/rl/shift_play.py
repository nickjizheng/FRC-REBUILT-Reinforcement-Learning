"""Physical execution and attribution of the learned match options.

Only sensors and clock feed the actor. Ball IDs are reserved for auditing
the physical outcomes below, never for choosing or steering a sweep.
"""
from collections import Counter
from dataclasses import replace
import math

from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.shift_timing import Timing, prep_ticks, window, visible_parity, CHANNELS
from frc_rebuilt.rl import stage_d
from scripts.rl.return_pilot import PARK


# Keep enough time to brake and settle before the HUB opens. A separate
# physical fire gate still verifies every normal shot.
TOPUP_RESERVE_S = 3.
TOPUP_TICKS = 32


def _clear_topup(s, target, peers):
    """Screen the entire observed approach against teammate odometry."""
    x, y = float(s[0])*8, float(s[1])*8
    dx, dy = target.x-x, target.y-y
    length2 = dx*dx + dy*dy
    if not peers or not 0. < length2 <= 2.5**2:
        return False
    for px, py in peers:
        u = max(0., min(1., ((px-x)*dx+(py-y)*dy)/length2))
        if not math.isfinite(px+py) or math.hypot(px-x-u*dx, py-y-u*dy) < 1.25:
            return False
    return True


def _receiver_clear(s, target, peers, strategic):
    from frc_rebuilt.rl.home_fuel import wall_stance
    if not _clear_topup(s, target, peers):
        return False
    stance = wall_stance(target) if strategic else None
    return stance is None or _clear_topup(s, replace(target,x=stance[0],y=stance[1]), peers)


def configure(env, enabled):
    # Evaluations share one Isaac scene. Set all three before every reset.
    cfg = getattr(env, "cfg", None)
    if cfg is None or not hasattr(cfg, "match_ferry"):
        if enabled:
            raise RuntimeError("Missing match ferry support")
        return
    cfg.match_ferry = cfg.stage_d_ferry = cfg.stage_d_ferry_blackout_only = enabled
    cfg.stage_d_ferry_reward = 0.


def sweep_guard(history, kind, pair):
    """Pin the post-sweep drive interlock to its training rollout."""
    if kind == "train":
        return True
    if not pair:
        return False
    source = pair["reference" if kind == "control" else "candidate"]["source"]
    return bool(next(r for r in reversed(history) if r["label"] == source).get("sweep_exit"))


class ShiftStats:
    def __init__(self):
        self.ticks = Counter()
        self.fired = 0
        self.delivered = set()
        self.recovered = set()
        self.converted = set()
        self.stock = set()
        self.at_home = set()
        self.home_ids = set()
        self.home_scores = set()
        self.last = set()

    def observe(self, slot, phase, tick):
        if tick:
            if stage_d.blue_score_window_open((tick-1)/10, slot.stage_d_first_inactive):
                if phase in ("collect", "exit", "return", "ferry"):
                    self.ticks["away_open"] += 1
                if phase == "home":
                    self.ticks["home_open"] += 1
            elif phase == "shoot" and self.last and not slot.dumping:
                self.ticks["closed_wait"] += 1
        ids = set(slot.controller.magazine)
        # A ball must land, be physically picked up at home, then trigger
        # the credited blue sensor. A later neutral pickup cannot count.
        released = set(getattr(slot, "match_ferry_fired_this_step", ()))
        self.fired += len(released)
        self.stock.difference_update(released)
        self.at_home.difference_update(released)
        landed = set(getattr(slot, "match_ferry_landed_this_step", ()))
        self.delivered.update(landed)
        self.stock.update(landed)
        incoming = ids - self.last
        self.at_home.difference_update(incoming)
        if phase == "home":
            self.home_ids.update(incoming)
            self.at_home.update(incoming & self.stock)
            self.recovered.update(self.at_home)
        else:
            self.home_ids.difference_update(incoming)
        self.stock.difference_update(incoming)
        scored = set(getattr(slot, "match_scored_this_step", ()))
        self.converted.update(scored & self.at_home)
        self.home_scores.update(scored & self.home_ids)
        self.at_home.difference_update(scored)
        self.home_ids.difference_update(scored)
        self.last = ids

    def report(self):
        return dict(ferry_launches=self.fired, delivered_unique=len(self.delivered),
                    recovered_unique=len(self.recovered), converted_unique=len(self.converted),
                    home_scored_unique=len(self.home_scores),
                    away_open_s=self.ticks["away_open"]/10,
                    home_open_s=self.ticks["home_open"]/10,
                    closed_wait_s=self.ticks["closed_wait"]/10)


class ShiftPlay:
    def __init__(self, *, anticipate=False):
        self.anticipate = anticipate
        self.after_pause = False
        self.prep_until = 0
        self.volley = 0
        self.next_review = 0
        self.review_every = 20
        self.gate = None
        self.tilt_start = None
        self.timing = Timing()
        self.target = None
        self.retry_after = 0
        self.departure = None
        self.parity = None
        self.blocked = False
        self.refill = False
        self.refill_until = 0
        self.bank = None
        self.home_memory = None
        self.team_radio = None
        self.lob_blocked_since = None
        self.patch_support = 0.
        self.seeking = False
        self.swept = False
        self.topup_target = None
        self.topup_next = 0

    def exit_x(self, x):
        """Reset the outbound prior after a sweep displaced the firing pose.

        A normal return already crossed at a viable X. A floor pickup can end
        behind the HUB, trench upright or tower. Reuse the existing bump
        centre on the current side, never steer diagonally across the tower.
        """
        return math.copysign(1.52, x) if self.swept else x

    def protect_exit(self, cmd, s, dx):
        """Bound forward motion until the deployed chassis clears the uprights."""
        if not self.swept:
            return cmd
        x, y = float(s[0])*8, float(s[1])*8
        if y < -6.28 and -.95 < x < 1.55:
            # Already alongside the tower, move clear before turning in.
            cmd[1] = max(cmd[1], .38)
        elif y < -6.28 and x > 1.55 and cmd[0] < 0:
            cmd[0] = max(cmd[0], -max(0., x-1.65))
            cmd[1] = max(cmd[1], .38)
        if -5.6 < y < -4.75 and abs(dx) > .23:
            cmd[1] = min(cmd[1], 0.)
        return cmd

    def sensors(self, slot):
        self.parity = slot.stage_d_first_inactive
        self.blocked = getattr(slot.controller, "intake_retry_phase", "idle") in (
            "relief", "retry", "blocked")

    def features(self, tick, s, gain, kind=None):
        sent, age = (self.bank[1], tick-self.bank[2]) if self.bank else (0, 0)
        y, load = float(s[1])*8, float(s[8])*8
        if kind == "home" and self.topup_target is not None:
            # Reuse the learned home head with truthful inactivity and load.
            # No blind pass cue. Slack measures time for this camera patch
            # before braking, not the length of the next scoring window.
            target = self.topup_target
            result = self.timing.observe(tick, self.parity, y, load, gain, self.blocked,
                                         target, after_pause=self.after_pause)
            wait, _ = window(tick, self.parity, after_pause=self.after_pause)
            cost = .6 + abs(target.turn)/2.5 + target.distance/1.3
            result[CHANNELS.index("sweep_slack")] = max(-1., min(1., (wait-TOPUP_RESERVE_S-cost)/5))
            if getattr(self.team_radio,"strategic",False):
                result[CHANNELS.index("sent")] = self.patch_support
            return result
        result = self.timing.observe(tick, self.parity, y, load,
                                     gain, self.blocked, self.target, sent, age,
                                     after_pause=self.after_pause)
        if self.anticipate and kind == "home" and self.home_memory:
            # Looking at a commanded lane used to discard the entire pass
            # before the first camera-based pickup decision. Retain a soft
            # cue for this sweep only. Occluded FUEL is never a target.
            count, when = self.home_memory
            freshness = max(0., 1.-(tick-when)/600)
            support = min(1., self.target.mass/5.) if self.target else 0.
            result[CHANNELS.index("sent")] = min(1., max(0., count-load)/48)*freshness*support
        if self.anticipate and kind == "ferry":
            # Cost of another short burst, replenishment and a loaded return.
            # This is a feature, never a deadline or a forced decision.
            delay = max(0, self.prep_until-tick)
            available, _ = window(tick+delay, self.parity, after_pause=self.after_pause)
            aim = max(0., 1.6-delay/10) if not self.volley else 0.
            burst = min(20, load)
            cost = aim + burst/15 + (self.volley+burst)/6 + self.timing.estimate(y)
            result[CHANNELS.index("sweep_slack")] = max(-1., min(1., (available-cost)/5))
            result[CHANNELS.index("sent")] = min(1., self.volley/64)
        return result

    def offer_ferry(self, d, slot, tick, s, base, image):
        # Leave is a decision to end this pickup. During a blackout there
        # are two ways to do it. Carrying back is always a valid alternative.
        if (tick < self.retry_after or
                visible_parity(tick, self.parity, after_pause=self.after_pause) is None):
            return False
        delay = 0
        if self.anticipate:
            delay = prep_ticks(tick, self.parity, self.timing.estimate(float(s[1])*8),
                               after_pause=self.after_pause)
            if delay < 0:
                return False
            self.prep_until = tick + delay
            self.volley, self.next_review, self.gate = 0, self.review_every, None
            self.tilt_start = None
        elif stage_d.blue_hub_eligible(slot.clock_s, self.parity):
            return False
        if not d.decide("ferry", s, base, image, tick):
            return False
        self.target = None
        d.enter("ferry", tick)
        self.lob_blocked_since = None
        self.last_release = tick + delay
        if self.anticipate:
            d.events[-1].update(prep_ticks=delay, onboard=len(slot.controller.magazine))
        return True

    def prepare(self, d, slot, tick, s, staging):
        """Clear obstructions before handing off to the physical ferry controller."""
        cmd = PARK.copy()
        x, y = float(s[0])*8, float(s[1])*8
        solution = slot.controller.solve_ferry("blue")
        valid = solution["valid"]
        angle = float(solution["yaw_error_deg"])
        tilted = not valid and solution["blocked_reason"].startswith("chassis tilted")
        blocked = (not valid and getattr(self.team_radio,"strategic",False)
                   and solution["blocked_reason"].startswith("HUB blocks"))
        if not blocked:
            self.lob_blocked_since = None
        elif self.lob_blocked_since is None:
            self.lob_blocked_since = tick
        if tilted and self.tilt_start is None:
            self.tilt_start = tick
        # The deployed intake turns through a wider arc than the chassis.
        # Translate toward free carpet, including when pinned on a ramp.
        if abs(x) > 3.04 or abs(y) > 2.1:
            if abs(x) > 3.04:
                cmd[0] = -math.copysign(min(.44, abs(x)-2.8), x)
            if abs(y) > 2.1:
                cmd[1] = -math.copysign(min(.44, abs(y)-1.85), y)
            gate = "clearance"
        elif tilted and 4 <= tick-self.tilt_start < 11:
            # A wheel can perch on FUEL even in the middle of the field.
            # One short translation per attempt, no feed or tilt override.
            cmd[1] = -.32 if y >= -.8 else .32
            gate = "level_chassis"
        elif blocked:
            # The full ballistic check runs again every tick. Stay parked if
            # another robot occupies the path. Never feed on a blocked path.
            lane = self.team_radio.side(s)*1.35
            peers = getattr(d,"topup_peers",None)
            from frc_rebuilt.rl.home_fuel import HomeTarget
            target = HomeTarget(lane,y,0.,abs(lane-x),0.)
            gate = "lob_wait"
            if (not getattr(slot.controller,"_feed",False) and not getattr(slot,"dumping",False)
                    and abs(x)<1.32 and _clear_topup(s,target,peers)):
                cmd[0] = max(-.54,min(.54,1.3*(lane-x)-.60*float(s[4])))
                gate = "lob_slide"
        elif staging:
            if valid:
                error = math.radians(angle)
                limit = min(.8, .63 * math.sqrt(abs(error)))
                cmd[2] = max(-limit, min(limit, error - .25*float(s[6])))
            gate = "pre_aim"
        else:
            # Let the ordinary 30 Hz physical controller align and drive
            # the feeder. It checks eligibility, tilt, speed and deployment.
            cmd[6] = 1.
            if not valid:
                gate = solution["blocked_reason"]
            elif abs(angle) > 2.:
                gate = "turning"
            elif getattr(slot.controller, "_feed", False):
                gate = "feeding"
            else:
                gate = "settling"
        if self.gate != gate:
            self.gate = gate
            d.events.append(dict(t=tick, kind="pass_gate", status=gate,
                                 angle_deg=round(angle, 2), sent=self.volley))
        return cmd

    def pass_command(self, d, slot, tick, s=None, image=None):
        # Remember only the requested lane and muzzle count. The actual
        # landing IDs, location and recovery counters never enter the actor.
        sent = len(getattr(slot, "match_ferry_fired_this_step", ()))
        if sent:
            self.last_release = tick
            self.volley += sent
            sol = getattr(slot.controller, "last_aim_solution", None) or {}
            if sol.get("mode") == "ferry" and sol.get("target_xy"):
                aim = tuple(map(float, sol["target_xy"]))
                previous = self.bank[1] if self.bank and self.bank[0] == aim else 0
                self.bank = (aim, previous+sent, tick)
        live = stage_d.blue_hub_eligible(slot.clock_s, self.parity)
        staging = self.anticipate and tick < self.prep_until
        if self.anticipate:
            stalled = tick - self.last_release >= (18 if self.volley else 39)
        else:
            stalled = tick - self.last_release >= (24 if self.last_release == d.starts else 11)
        if self.lob_blocked_since is not None and tick-self.lob_blocked_since >= 15:
            stalled = True
        done = stalled or not slot.controller.magazine or (live and not staging)
        stop_early = False
        if self.anticipate and not done and self.volley >= self.next_review:
            # Let PPO trade a longer pass for a smaller refill. Use only
            # muzzle observations, never ground-truth landing or goal IDs.
            self.next_review += self.review_every
            stop_early = not d.decide("ferry", s, PARK, image, tick)
            d.events[-1].update(review=True, sent=self.volley)
        if done or stop_early:
            d.events.append(dict(t=tick, kind="ferry_end", stalled=stalled,
                                 onboard=len(slot.controller.magazine)))
            if self.anticipate:
                d.events[-1].update(sent=self.volley, gate=self.gate, partial=stop_early)
            # A failed shot must not monopolize the next pickup decision.
            self.retry_after = tick + (30 if stalled or stop_early else 0)
            self.refill = bool(self.volley) if self.anticipate else self.last_release > d.starts
            d.enter("collect", tick)
            return None
        if self.anticipate:
            return self.prepare(d, slot, tick, s, staging)
        cmd = PARK.copy()
        cmd[6] = 1.
        return cmd

    def acquire(self, d, tick, s, image):
        """Offer a short camera-guided approach after aiming away from the pile."""
        from frc_rebuilt.rl.home_fuel import home_target, home_drive
        if self.refill:
            self.refill = False
            self.target = home_target(s, image, neutral=True)
            if self.target and d.decide("refill", s, PARK, image, tick):
                self.refill_until = tick + 32
                d.events[-1].update(x=self.target.x, y=self.target.y)
            else:
                self.target = None
        if self.target:
            motion = home_drive(s, self.target, neutral=True)
            if tick < self.refill_until and motion is not None:
                cmd = PARK.copy()
                cmd[:3] = motion
                cmd[3] = 1.
                return cmd
            # If the last patch paid off, offer another using a fresh image.
            # An empty or obstructed sweep yields to the normal collector.
            self.refill = bool(d.gain > 0)
            self.target = None
            d.next_drive = tick
        return None

    def closed_pickup(self, d, slot, tick, s, image, flying, stopped):
        """Offer a bounded camera sweep without leaving the current SCORE trip."""
        from frc_rebuilt.competition_robot import FIRE_MAX_TILT_DEG
        from frc_rebuilt.rl.home_fuel import home_drive, visible_targets
        from frc_rebuilt.rl.team_recovery import _tilt_deg

        c = slot.controller
        load = len(c.magazine)
        peers = getattr(d, "topup_peers", None)
        radio = self.team_radio
        strategic = getattr(radio,"strategic",False)
        wait, _ = window(tick, self.parity, after_pause=self.after_pause)
        # Retain headroom for balls already entering the mechanism. Neither
        # the normal away collection nor the decision to return is limited.
        safe = (self.parity is not None and wait > TOPUP_RESERVE_S
                and not stage_d.blue_hub_eligible(slot.clock_s, self.parity)
                and slot.cycle_v2.phase is CyclePhase.SCORE and 0 < load < 60
                and not (slot.dumping or c._feed or flying or d.reparking)
                and _tilt_deg(c) <= FIRE_MAX_TILT_DEG)
        if self.topup_target is None:
            if (not safe or not stopped or tick < self.topup_next
                    or wait < TOPUP_RESERVE_S + TOPUP_TICKS/10):
                return None
            self.topup_next = tick + 5
            candidates = (visible_targets(s,image,wall_reach=True)
                          if strategic else visible_targets(s,image))
            best = None
            for t,value in candidates:
                if (not _receiver_clear(s,t,peers,strategic)
                        or (radio is not None and not radio.available(d.index,tick,t))):
                    continue
                support = radio.support(d.index,tick,t) if strategic else 0.
                score = value*(1.+.85*support)
                if best is None or score>best[1]:
                    best = t,score,support
            if best is None:
                return None
            self.topup_target = target = best[0]
            self.patch_support = best[2]
            accepted = d.decide("home", s, PARK, image, tick)
            d.events[-1].update(closed_topup=True, x=target.x, y=target.y, mass=target.mass)
            if strategic and self.patch_support:
                radio.confirmed += 1
                d.events[-1].update(lane_support=self.patch_support)
            if not accepted:
                self.topup_target = None
                self.topup_next = tick + 30
                return None
            self.topup_start = self.topup_gain = tick
            self.topup_load = self.topup_peak = load
            self.swept = getattr(d.actor, "sweep_exit", False)
            if radio is not None:
                radio.claim(d.index, tick, target)
        if load > self.topup_peak:
            self.topup_peak, self.topup_gain = load, tick
        exhausted = self.topup_peak > self.topup_load and tick-self.topup_gain >= 7
        if (safe and tick-self.topup_start < TOPUP_TICKS and not exhausted
                and _receiver_clear(s, self.topup_target, peers, strategic)):
            motion = (home_drive(s,self.topup_target,wall_reach=True) if strategic
                      else home_drive(s,self.topup_target))
            if motion is not None:
                cmd = PARK.copy()
                cmd[:3], cmd[3] = motion, 1.
                return cmd
        if radio is not None:
            radio.claims.pop(d.index, None)
        d.events.append(dict(t=tick, kind="closed_topup_end", onboard=load,
                             delta=load-self.topup_load, ticks=tick-self.topup_start))
        self.topup_target = None
        self.topup_next = tick + (8 if load > self.topup_load else 30)
        # Fall through to the unmodified shot/repark checks, including on a
        # clock jump. Never synthesize an arrival, a goal, or a phase change.
        return None

    def offer_home(self, d, slot, tick, s, image):
        from frc_rebuilt.rl.home_fuel import home_target, pass_view
        if (slot.dumping or slot.cycle_v2.phase is not CyclePhase.LEAVE or
                not stage_d.blue_score_window_open(slot.clock_s, self.parity)):
            return False
        radio = self.team_radio
        cue = None
        if radio is not None:
            nearby,cue,look = radio.select(d.index,tick,s,image,empty=not slot.controller.magazine)
            self.bank = cue.bank if cue is not None else None
        else:
            nearby = home_target(s, image)
        self.seeking = False
        if d.phase != "home" or radio is not None:
            self.home_memory = None
        if radio is not None:
            if look is not None:
                self.target = look
                self.seeking = bool(d.decide("seek", s, PARK, image, tick))
        elif self.bank and not slot.controller.magazine:
            if self.anticipate:
                self.home_memory = self.bank[1:]
            self.target = pass_view(s, self.bank[0], nearby)
            if self.target:
                self.seeking = bool(d.decide("seek", s, PARK, image, tick))
            self.bank = None  # a single look per volley, never circle on stale memory
        if not self.seeking:
            self.target = nearby
            if not nearby or not d.decide("home", s, PARK, image, tick):
                self.target = None
                return False
        d.enter("home", tick)
        if radio is not None:
            radio.claim(d.index,tick,self.target)
            if cue:
                d.events[-1].update(sender=cue.sender, announced=cue.count,
                                    age_ticks=tick-cue.tick, visible=nearby is not None)
        self.swept = getattr(d.actor, "sweep_exit", False)
        self.start_load = len(slot.controller.magazine)
        self.settle_until = tick
        self.last_gain = tick
        self.peak_load = self.start_load
        d.events[-1].update(x=float(self.target.x), y=float(self.target.y),
                            mass=float(self.target.mass), onboard=self.start_load,
                            seeking=self.seeking)
        return True

    def sweep(self, d, slot, tick, s, image):
        from frc_rebuilt.rl.home_fuel import home_drive
        # Re-evaluate on contact or timeout. No searching in a blind direction.
        load = len(slot.controller.magazine)
        age = tick - d.starts
        motion = home_drive(s, self.target)
        live = stage_d.blue_score_window_open(slot.clock_s, self.parity)
        cmd = PARK.copy()
        if load > self.peak_load:
            self.peak_load, self.last_gain = load, tick
        # Brake once a contacted patch has stopped yielding. A longer blind
        # push at the wall spends valuable launch time without a new view.
        exhausted = load > self.start_load and tick-self.last_gain >= 7
        if self.anticipate and self.seeking and self.target:
            # Picking up a stray ball en route says nothing about a distant
            # pass. Keep the original time and geometry limits on the look.
            remaining = math.hypot(float(s[0])*8-self.target.x, float(s[1])*8-self.target.y)
            exhausted = exhausted and remaining <= .95
        if motion is not None and age < 36 and live and not exhausted:
            self.settle_until = tick + 3
            cmd[:3] = motion
            cmd[3] = 1.
            return cmd
        if live and tick < getattr(self, "settle_until", 0):
            cmd[3] = 1.
            return cmd
        self.target = None
        if self.team_radio is not None:
            self.team_radio.claims.pop(d.index,None)
        d.events.append(dict(t=tick, kind="home_end", onboard=load,
                             delta=load - self.start_load))
        if (age and (self.seeking or load > self.start_load) and live and
                self.offer_home(d, slot, tick, s, image)):
            return cmd
        if load and live:
            # Home pickups need no fictitious away crossing, route credit,
            # arrival bonus or second payment for the original full load.
            slot.cycle_v2._set_phase(CyclePhase.SCORE)
            d.points.eligible.clear()
            d.goal_start = d.points.goals
            d.launches = slot.controller.shots_fired
            d.enter("shoot", tick)
            d.events[-1].update(onboard=load, home_reload=True)
        else:
            d.exit_lane = self.exit_x(float(s[0])*8)
            d.enter("exit", tick)
        return cmd
