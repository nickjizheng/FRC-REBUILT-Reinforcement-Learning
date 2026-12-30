"""Optional complete shared-field recordings, isolated from fitting and policy input."""
from pathlib import Path
from types import SimpleNamespace as NS

from scripts.rl import step_trace, overnight
from frc_rebuilt.rl.team_timing import AUTO_TICKS, frame_count, resume_clock


class TeamCapture:
    def __init__(self, out, env, seed, index, *, pause_ticks=0):
        self.out = Path(out)
        self.index = index
        self.env = env
        self.pause_ticks = pause_ticks
        self.trace = step_trace.start_trace(self.out, env, seed, frame_count=frame_count(pause_ticks))
        self.events = []
        self.sensor_events = []
        self.sensor_cursor = 0

    def save(self, tick, drivers, proprio, commands=None):
        slots = self.env.slots
        # The shared 30 Hz router can ingest and release a FUEL between
        # two 10 Hz poses. Retain each raw blue trigger, independent of
        # the driver's custody ledger and the number of frames in the pen.
        triggers = getattr(slots[0].router, "score_events", None)
        if triggers is not None:
            self.sensor_events.extend([tick,int(ball)] for side,ball in triggers[self.sensor_cursor:]
                                      if side=="blue")
            self.sensor_cursor = len(triggers)
        measured = []
        for slot, d in zip(slots, drivers, strict=True):
            c = slot.controller
            goals = int(slot.custody.fresh_score+slot.custody.recycled_score)
            phase = "disabled" if AUTO_TICKS <= tick < AUTO_TICKS + self.pause_ticks else d.phase
            measured.append(NS(phase=phase, points=NS(goals=goals, load=len(c.magazine),
                                                       shots=int(c.shots_fired))))
            if tick:
                fields = dict(launch=slot.match_ferry_fired_this_step,
                              home=slot.match_ferry_landed_this_step,
                              goal=slot.match_scored_this_step)
                if any(fields.values()):
                    self.events.append(dict(tick=tick, robot=slot.index,
                        **{k:sorted(map(int,v)) for k,v in fields.items()}))
        if commands is None:
            step_trace.finish_trace(self.trace,tick,slots,measured,proprio)
            frames = getattr(self.trace, "frames", None)
            if frames is not None:
                record = dict(archive=str(Path(frames.filename).resolve()),frames=tick+1,
                              events=self.events,sensor=int(slots[0].router.scored["blue"]))
                if triggers is not None:
                    record["sensor_events"] = self.sensor_events
                if self.pause_ticks:
                    if tick+1 != frame_count(self.pause_ticks):
                        raise ValueError("Missing physical frames around AUTO pause")
                    record["pause_ticks"] = self.pause_ticks
                overnight.write_json(self.out/f"{self.index:04}_capture.json",record)
        else:
            step_trace.record_step(self.trace,tick,slots,measured,proprio,commands)


def start(out,env,seed,index,*,pause_ticks=0):
    audit=out.with_name(out.name+"-audit")/"full_physics"
    if audit.is_dir():
        return TeamCapture(out,env,seed,index,pause_ticks=pause_ticks)
    return None
