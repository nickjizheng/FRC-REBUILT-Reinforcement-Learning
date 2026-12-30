"""Spend the center's existing staging interval on a physical preload volley."""
import math
import numpy as np
from frc_rebuilt.rl import alliance_opening_203 as route
from frc_rebuilt.rl.volley_release import ReleaseClock, release_score

commands = route.commands


def start_center(slot):
    """Initialize the ordinary first cycle for a stationary preloaded home start."""
    from frc_rebuilt.rl.cycle_v2 import CyclePhase
    c=slot.controller
    cycle=slot.cycle_v2
    position,_=c.chassis_pose()
    if (slot.index!=2 or slot.clock_s!=0. or cycle.step_count!=0 or cycle.last_score!=0
            or cycle.phase is not CyclePhase.LEAVE or c.shots_fired or len(c.magazine)!=8
            or abs(float(position[0]))>.08 or abs(float(position[1])+5.70)>.08):
        raise ValueError("Center preload requires the untouched home start")
    cycle.reset(c.magazine,position,phase=CyclePhase.FIRST_CYCLE)


def prepare(drivers,slots):
    if not drivers[2].initialized:
        start_center(slots[2])
        drivers[2].initialized=True
    route.prepare(drivers,slots)


def build(options):
    cfg = {**route.legacy.DEFAULT_SWEEP, **options}
    return [Sweep(i,cfg) for i in range(3)]


def after_command(driver,slot,tick):
    if tick == driver.preload_release:
        release_score(slot)
    route.after_command(driver,slot,tick)


class Sweep(route.Sweep):
    def __init__(self,i,cfg):
        super().__init__(i,cfg)
        self.preloading = self.center
        self.initialized = False
        self.preload_release = None
        self.preload_clock = ReleaseClock()

    def command(self,tick,p):
        if not self.preloading:
            return super().command(tick,p)
        x,y = float(p[0])*8,float(p[1])*8
        yaw = math.atan2(float(p[2]),float(p[3]))
        # Turn the rear toward the HUB while sliding into the right bay.
        target = math.atan2(y+3.6449,x)
        delta = math.remainder(target-yaw,math.tau)
        # At spawn the HUB is exactly behind the intake. Resolve the
        # half-turn tie toward the firing bay, independent of pose noise.
        if abs(abs(delta)-math.pi)<.01:
            delta = -abs(delta)
        load = round(float(p[8])*8)
        if tick>=self.cfg.get("preload_limit",25) or (
                self.phase=="shoot" and self.preload_clock.update(tick,load,self.shots,True)):
            self.preloading = False
            self.preload_release = tick
            self.phase = "exit"
            self.at = 25
            return super().command(tick,p)
        if self.phase=="shoot" or (tick>=8 and abs(delta)<.32 and x>.80) or tick>=13:
            self.phase="shoot"
            return np.array([0.,0.,0.,-1.,1.,1.,-1.],np.float32)
        dx = 3.15*(self.cfg.get("preload_x",1.12)-x)-.57*float(p[4])*4
        dy = 2.60*(-5.70-y)-.55*float(p[5])*4
        scale = max(3.213*self.gain,math.hypot(dx,dy))
        turn = np.clip(1.40*delta-.19*float(p[6])*6,-1.,1.)
        return np.array([dx/scale,dy/scale,turn,-1.,1.,-1.,-1.],np.float32)
