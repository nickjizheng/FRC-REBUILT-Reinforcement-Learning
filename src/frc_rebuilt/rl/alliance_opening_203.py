"""203-FUEL pickup path and bounded post-volley egress for unopposed AUTO."""
import math
import numpy as np
from frc_rebuilt.rl import alliance_opening as legacy
from frc_rebuilt.rl.volley_release import ReleaseClock, release_score


def build(options):
    cfg = {**legacy.DEFAULT_SWEEP, **options}
    return [Sweep(i, cfg) for i in range(3)]


def commands(drivers, tick, states):
    center = states[2, :2] * 8
    # The right BUMP also belongs to the center. Do not cut across its
    # shooting position if the right wing needs to abandon the trench.
    drivers[0].shared = bool(center[0] > .50 and -6.65 < center[1] < -3.75)
    if (drivers[2].cfg.get("early_entry", False)
            and all(d.phase=="return" for d in drivers[:2])
            and np.all((np.abs(states[:2,0])*8>1.34) & (states[:2,1]*8<-.75))):
        drivers[2].released = True
    return legacy.commands(drivers, tick, states)


def prepare(drivers, slots):
    for d, slot in zip(drivers, slots, strict=True):
        c = slot.controller
        c.allow_loaded_clear = True
        c.pickup_prespin = bool(d.cfg.get("prespin", False) and d.phase in ("collect","return"))
        d.blocked = not c.compact_feeder_ready
        d.transit = bool(c.intake_transit)
        d.shots = c.shots_fired
        d.extended = max(c.container_extension, c.intake_extension)
        if d.cfg.get("tilt_speed"):
            _, quat = c.chassis_pose()
            w,x,y,z = map(float, quat)
            d.rising = 2*(x*z-w*y) > math.sin(math.radians(1.2))


def after_command(driver, slot, tick):
    if driver.exit_tick == tick:
        release_score(slot)


class Sweep(legacy.Sweep):
    def __init__(self, i, cfg):
        super().__init__(i, dict(cfg, limit=cfg["center_limit"]) if i == 2 else cfg)
        if self.center:
            # The first six waypoints are unchanged. Re-spline the last
            # two with the straight uptake segment from trial 11.
            nodes = self.path[::25].copy()
            nodes[-2] = (cfg["line_start"], -1.98, cfg["line_yaw"], cfg["sweep_speed"])
            nodes[-1] = (cfg["line_end"], cfg["center_y"]+.12, cfg["line_angle"], cfg["sweep_speed"])
            self.path = legacy.spline(nodes)
            self.dist = np.r_[0., np.linalg.norm(np.diff(self.path[:,:2], axis=0), axis=1).cumsum()]
        self.clock = ReleaseClock()
        if self.low is not None:
            for k, key in ((2, "inward_speed"), (3, "arc_speed")):
                part = self.low.parts[k]
                self.low.parts[k] = (*part[:5], cfg.get(key, part[5]), part[6])
        self.bypass = self.blocked = self.transit = self.shared = False
        self.committed = False
        self.rising = False
        self.last_block = None
        self.extended = None
        self.shots = 0
        self.reason = None

    def command(self, tick, p):
        if tick >= 200:
            return super().command(tick, p)
        load = round(float(p[8])*8)
        if self.phase == "shoot":
            self.reason = self.clock.update(tick, load, self.shots, True)
            # The regular retry may still unjam a large load. Keep the
            # six-second absolute deadline and the short one/two-ball tail.
            if self.reason=="stalled" and load>2:
                self.reason = None
            if self.reason:
                self.exit_tick, self.again, self.phase = tick, True, "exit"
        if self.again and not self.center:
            return self.depart(tick, p, load)
        cmd = super().command(tick, p)
        if self.phase == "shoot" and self.clock.started is None:
            self.clock.update(tick, load, self.shots, True)
        # Trial 11 kept the center pickup powered at 59–75, using the
        # standard .70 intake translation scale instead of the travel gain.
        if (self.center and self.phase == "return" and 59 <= load < self.cfg["center_load"]
                and float(p[1])*8 > -.90 and cmd[3] < 0):
            v = cmd[:2] * (self.gain/.70)
            cmd[:2] = v / max(1., float(np.linalg.norm(v)))
            cmd[3] = 1.
        # Cap translation only. Keep the intake and heading controller
        # active as the chassis climbs onto the leading row of FUEL.
        if not self.again and cmd[3]>0 and cmd[5]<0 and float(p[1])*8> -1.60:
            cap = self.cfg.get("tilt_speed") if self.rising else None
            if not self.center and self.phase=="return" and -.94<float(p[1])*8<.20:
                cap = min(cap or 9., self.cfg.get("scoop_speed",9.))
            if cap:
                cmd[:2] /= max(1., float(np.linalg.norm(cmd[:2]))*(3.213*.70)/cap)
        return cmd

    def depart(self, tick, p, load):
        side = self.sign
        x, y = side*float(p[0])*8, float(p[1])*8
        vx, vy = side*float(p[4])*4, float(p[5])*4
        yaw = math.atan2(side*float(p[3]),float(p[2]))
        omega = side*float(p[6])*6
        turn = 1.36*yaw - .19*omega
        age = tick - self.exit_tick
        folded = (p[10] < .05 if self.extended is None else self.extended < .05)

        def drive(dx, dy, roller=False, opened=True):
            scale = max(3.213*(.70 if roller else self.gain), math.hypot(dx, dy))
            return np.clip([side*dx/scale, dy/scale, side*turn, 1 if roller else -1,
                            1 if opened else -1, -1, -1], -1, 1).astype(np.float32)

        if y > -2.48 or self.clear_tick is not None:
            if self.clear_tick is None:
                self.clear_tick = tick
            self.phase = "collect"
            # Clear the post before sliding onto the outside row. Hold
            # heading and lateral position instead of curling into center.
            target = 2.59 if not self.bypass else 1.54
            dx = 2.65*(target-x) - .67*vx
            speed = 1.25 if tick-self.clear_tick < 5 else 1.78
            dy = min(speed, 2.9*(self.cfg["limit"]-y)-.52*max(0.,vy))
            return drive(dx, dy, True)
        # A loaded chamber can still fit. Only the physical obstruction,
        # an incomplete fold or a larger residual load needs the open lane.
        if self.blocked:
            self.last_block = tick
        free_age = tick - (self.last_block if self.last_block is not None else self.exit_tick)
        if (y < -5.02 and not folded and not self.shared
                and (load > 2 or (self.blocked and age >= 8) or free_age >= 14)):
            self.bypass = True
        if self.bypass:
            # The crest perturbs yaw. Once aligned on entry, steer through
            # instead of backing down the ramp to realign at the bottom.
            if abs(x-1.54)<.22 and abs(yaw)<.32 and not self.shared:
                self.committed = True
            lane = 2.86 if self.shared and not self.committed else 1.54
            dy = 2.34 if self.committed else 2*(-5.50-y)-.6*vy
            return drive(2.95*(lane-x)-.60*vx, dy)
        # Clear a loose ball while turning, without firing the kicker.
        clear = self.transit and y < -5.02
        aligned = abs(x-3.33) < .18 and abs(yaw) < .24 and abs(omega) < 1.45
        dy = 2.65 if folded and aligned else min(.68,2.*(-5.30-y)-.45*vy)
        return drive(3.*(3.33-x)-.52*vx, dy, clear, clear)
