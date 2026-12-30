"""Optional scoring-only motor calibration for physical FUEL."""
from dataclasses import dataclass, replace
import math

from .rollers import DRUM_RADIUS, HOOD_ZERO_DEG, surface_speed


@dataclass(frozen=True)
class ShotProfile:
    drum: float = .95
    guide: float = 6.25
    packed: float = 5.0
    bed: float = 6.0865
    start_bed: float = 1.93875
    start_guide: float = 5.
    packed_trim: float = 0.
    range_trim: float = 0.
    wing_trim: float = 0.
    hood_trim: float = 0.
    far_guide: float | None = None
    far_start_guide: float | None = None
    only_at_stop: bool = False
    # Rows of (HUB distance, first-row trim, stream trim) in m and m/s.
    long_map: list[list[float]] | None = None
    far_floor: list[float] | None = None
    min_long_load: int = 0

    def __post_init__(self):
        if type(self.min_long_load) is not int or not 0 <= self.min_long_load <= 100:
            raise ValueError("Invalid long-range starting load")
        if self.long_map is not None:
            prev = 2.8
            for row in self.long_map:
                if (len(row) != 3 or not prev < row[0] <= 5.7
                        or not all(-.75 <= v <= .25 for v in row[1:])):
                    raise ValueError("Invalid long-range wheel calibration")
                prev = row[0]
            if (len(self.long_map) < 2 or any(self.long_map[0][1:]) or any(self.long_map[-1][1:])):
                raise ValueError("Wheel trims must blend back to the original profile at each end")
        if self.far_floor is not None:
            if (self.only_at_stop or len(self.far_floor)!=3 or not 1. <= self.far_floor[0] <= 6.
                    or not all(2. <= v <= 7.5 for v in self.far_floor[1:])):
                raise ValueError("Invalid far deck calibration")
        if type(self.only_at_stop) is not bool or (self.only_at_stop and self.hood_trim):
            raise ValueError("Stop-only calibration must leave the hood request unchanged")
        for name, low, high in (
            ("drum",.85,1.05), ("guide",4.,8.), ("packed",2.,7.5), ("bed",2.,7.5),
            ("start_bed",1.,6.), ("start_guide",4.,7.5),
            ("packed_trim",-.05,.05), ("range_trim",-.06,.06),
            ("wing_trim",-.10,.10),
            ("hood_trim",-6.,6.),
            ("far_guide",4.,8.), ("far_start_guide",4.,7.5),
        ):
            if name in ("far_guide", "far_start_guide") and getattr(self,name) is None:
                continue
            if not low <= getattr(self,name) <= high:
                raise ValueError(f"{name} outside calibration range")

    @staticmethod
    def pressure(load):
        # Start easing the floor back as the last three rows crowd the tunnel.
        return min(1., max(0., (load - 30.) / 20.))

    def applies(self, pitch_deg):
        # Match the stop tolerance of the stock deck controller. Leave all
        # long-range commands alone when only the near feed was validated.
        return not self.only_at_stop or pitch_deg >= HOOD_ZERO_DEG - .1

    def floor(self, load, sustained, pitch_deg=HOOD_ZERO_DEG):
        if not self.applies(pitch_deg):
            return None
        if self.far_floor is not None and pitch_deg < HOOD_ZERO_DEG - .1:
            start, packed, bed = self.far_floor
            return bed + self.pressure(load) * (packed - bed) if sustained else start
        if not sustained:
            return self.start_bed
        return self.bed + self.pressure(load) * (self.packed - self.bed)

    def trim(self, distance_m, sustained):
        # Unlike the general motor scale this band can be used with the
        # stock far deck, guide and hood. No extrapolation outside the sweep.
        if self.long_map:
            col = 2 if sustained else 1
            for a,b in zip(self.long_map,self.long_map[1:]):
                if a[0] <= distance_m <= b[0]:
                    t = (distance_m-a[0])/(b[0]-a[0])
                    return a[col] + t*(b[col]-a[col])
        return 0.

    def target(self, setpoint, load, sustained, *, initial_load=None):
        start = load if initial_load is None else initial_load
        trim = (0. if setpoint.pitch_deg >= HOOD_ZERO_DEG - .1 or start < self.min_long_load
                else self.trim(setpoint.distance_m, sustained))
        if not self.applies(setpoint.pitch_deg):
            if trim == 0.:
                return setpoint
            speed = setpoint.exit_speed_mps + trim
            return replace(setpoint, exit_speed_mps=speed,
                           motor_target_rps=surface_speed(speed)/(math.tau*DRUM_RADIUS))
        # Feed-forward trim uses only onboard load and the existing HUB range.
        scale = self.drum + self.packed_trim * self.pressure(load)
        scale += self.range_trim * min(1., max(-1., setpoint.distance_m - 2.6))
        # Ramp the compensation only as the hood comes off its upper stop.
        # The flatter wing shots need more energy for the same guide speed.
        wing = min(1., max(0., (setpoint.distance_m - 2.7) / .8))
        scale += self.wing_trim * wing
        speed = setpoint.exit_speed_mps * min(1.05, max(.85, scale)) + trim
        guide = self.guide if sustained else self.start_guide
        far = self.far_guide if sustained else self.far_start_guide
        if far is not None:
            guide += wing * (far - guide)
        return replace(setpoint, exit_speed_mps=speed,
                       pitch_deg=min(HOOD_ZERO_DEG, setpoint.pitch_deg + self.hood_trim * wing),
                       guide_mps=guide,
                       motor_target_rps=surface_speed(speed)/(math.tau*DRUM_RADIUS))
