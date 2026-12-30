"""Drive an archived alliance route in a fresh shared Isaac match.

The recorded XY and final joystick requests are guidance, never rigid-body
targets. Team training recorded no yaw, so the heading reference is estimated.
All custody, contacts, passes, launch interlocks and scores are live.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from frc_rebuilt.rl import stage_d
from frc_rebuilt.rl.auxiliary_memory import check_commit
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_credit import TeamCredit
from scripts.rl import overnight, route_phases, shift_play, team_capture

STEPS = 1599
PHASES = {"exit", "collect", "return", "shoot", "ferry", "home"}


def environment(cfg):
    from frc_rebuilt.rl.team_env import TeamEnv

    class RouteTeam(TeamEnv):
        def _build_cameras(self):
            # A route follower consumes only measured pose, never rendered
            # pixels or ground truth FUEL. Keep the physical camera mounts.
            self.cfg.cameras = self.cfg.surround_observation = self.cfg.spatial_only = False
            super()._build_cameras()

    cfg.catch_lobs = True
    return RouteTeam(cfg)


def collection_heading(commands, phases):
    """Estimate orientation during collection from field drive and turn.

    Remove the accumulated turn before averaging circular observations so
    corners do not smear together. These coefficients approximate measured
    yaw on solo route 0131. A low resultant means no reliable correction.
    """
    x, y, w = commands[:, :3].T
    speed = np.hypot(x, y)
    direction = (x + 1j*y) / np.maximum(.02, speed)

    def lag(values, n):
        return values[np.clip(np.arange(len(values))-n, 0, len(values)-1)]

    drift = np.cumsum(.16*(lag(w, 1)+lag(w, 2)+lag(w, 3))/3)
    lead = .4*(lag(w, 1)+w+lag(w, -1))
    raw = (direction+lag(direction, 1)+lag(direction, 2))*np.exp(-1j*(drift+lead))
    raw *= (phases == "collect") & (speed > .25)
    z = np.convolve(np.pad(raw, 19), np.hanning(39), mode="valid")
    return np.angle(z*np.exp(1j*drift)), np.clip(np.abs(z)/24, 0., 1.)


class Route:
    def __init__(self, recording):
        rows = recording["path"]
        if len(rows) != STEPS or any(len(r) != 14 or r[0] != t or r[1] not in PHASES
                                     for t, r in enumerate(rows)):
            raise ValueError("Expected 1599 consecutive pre-action rows")
        self.phases = np.array([r[1] for r in rows])
        self.xy = np.array([r[2:4] for r in rows], float)
        self.commands = np.array([r[7:14] for r in rows], float)
        if (not np.isfinite(self.xy).all() or not np.isfinite(self.commands).all()
                or np.abs(self.commands).max() > 1.
                or np.any((self.commands[:, 5] > 0) & (self.phases != "shoot"))
                or np.any((self.commands[:, 6] > 0) & (self.phases != "ferry"))):
            raise ValueError("Invalid team route")
        self.velocity = np.gradient(self.xy, axis=0)*2.5  # 10 Hz, normalized by 4 m/s
        self.heading, self.confidence = collection_heading(self.commands, self.phases)
        self.omega = np.gradient(np.unwrap(self.heading))*10/6
        self.home = {e["t"]: (e["x"], e["y"]) for e in recording["events"]
                     if e.get("phase") == "home" and "x" in e and "y" in e}
        self.home_target = None
        self.phase = None

    def command(self, slot, p, tick):
        previous = self.phase
        self.phase = phase = str(self.phases[tick])
        if phase != "home":
            self.home_target = None
        elif tick in self.home:
            self.home_target = self.home[tick]
        cmd = self.commands[tick].copy()
        pos = p[:2]*8
        delta = self.xy[tick] - pos
        error = float(np.linalg.norm(delta))
        correction = 1.12*delta + .58*(self.velocity[tick]-p[4:6])
        loaded = bool(slot.controller.magazine)
        if slot.dumping or cmd[6] > 0:
            cmd[:3] = 0.  # the physical aim loop controls the chassis
        elif phase == "shoot" and np.linalg.norm(cmd[:2]) < .01:
            if loaded:
                cmd[:3] = 0.
                if pos[1] > overnight.PARKING_Y:
                    cmd[:2] = np.clip(correction, -.67, .67)
            elif abs(cmd[2]) > .025:
                cmd[2] = np.clip(math.atan2(p[3], p[2])-.6*p[6], -.8, .8)
        else:
            cmd[:2] += correction
            self.turn(cmd, p, pos, tick)

        # As in ShiftPlay.sweep, a real home pickup can be scored directly.
        # Never award a crossing or transfer credit for this transition.
        cycle = slot.cycle_v2
        if (previous == "home" and phase == "shoot" and loaded and not slot.dumping
                and cycle.phase is CyclePhase.LEAVE and pos[1] <= overnight.PARKING_Y
                and stage_d.blue_score_window_open(slot.clock_s, slot.stage_d_first_inactive)):
            cycle._set_phase(CyclePhase.SCORE)
        gate = {"ferry": "collect", "home": "exit"}.get(phase, phase)
        route_phases.sync(slot, gate, previous, cmd, tick)
        if not np.isfinite(cmd).all():
            raise ValueError("Non-finite drive command")
        return np.clip(cmd, -1., 1.).astype(np.float32), error

    def turn(self, cmd, p, pos, tick):
        yaw = math.atan2(p[2], p[3])
        x, y = pos
        # Keep facing into a trench until the deployed chassis clears its
        # post, even on the recorded reversals. Returns cross bumps in reverse.
        trench = abs(x) > 2.94 and abs(y) > 2.72 and abs(y) < 4.1
        if trench and self.phase in ("return", "collect"):
            target = math.copysign(math.pi/2, y)
            if abs(y) > 2.88 and cmd[1]*y < 0:
                cmd[0] = np.clip(1.2*(math.copysign(3.30, x)-x)-.6*p[4], -.28, .28)
        elif self.phase in ("exit", "return") or (
                self.phase == "collect" and 3.05 < y < 4.6 and abs(x) < 2.3):
            target = math.pi/2
        elif self.phase == "collect":
            angle = self.heading[tick]-yaw
            correction = .55*math.atan2(math.sin(angle), math.cos(angle))
            correction += .35*(self.omega[tick]-p[6])
            cmd[2] += self.confidence[tick]*np.clip(correction, -.55, .55)
            return
        elif self.phase == "home" and self.home_target and np.any(cmd[:3]):
            dx, dy = self.home_target-pos
            target = math.atan2(dy, dx)
        else:
            return
        angle = math.atan2(math.sin(target-yaw), math.cos(target-yaw))
        limit = min(.85, .70*math.sqrt(abs(angle)))
        cmd[2] = np.clip(angle-.65*p[6], -limit, limit)


def prepare(args):
    args.team, args.out = args.team.resolve(), args.out.resolve()
    name = f"{args.index:04}"
    if args.out == args.team or args.team in args.out.parents:
        raise ValueError("Use a separate replay directory outside the training run")
    rec = json.loads((args.team/f"{name}_result.json").read_bytes())
    raw = (args.team/f"{name}_paths.json").read_bytes()
    routes = [Route(d) for d in json.loads(raw)]
    if (len(routes) != 3 or rec["index"] != args.index or rec["robots"] != 3
            or rec["stage"] != "match" or rec["layout"] not in ("official", "random")
            or rec["fuel"] != 504 or rec["horizon_s"] != STEPS/10 or rec["start_s"] != 0):
        raise ValueError("Expected a complete shared-field match")
    args.out.mkdir(parents=True, exist_ok=True)
    audit = args.out.with_name(args.out.name+"-audit")/"full_physics"
    if any(p.name not in {"render.log", "render.err", "render.pid"} for p in args.out.iterdir()):
        raise FileExistsError("Use an unused output directory")
    audit.mkdir(parents=True, exist_ok=True)
    for filename in ("cycle_plan.json", "match_repairs.json", "USE_PHYSX_DISPATCHER"):
        src = args.team/filename
        if src.exists():
            shutil.copyfile(src, args.out/filename)
    args.source, args.routes, args.num_envs = rec, routes, len(routes)
    args.digest = hashlib.sha256(raw).hexdigest()


def run(args, env, progress):
    rec, routes = args.source, args.routes
    seed = rec["seed"]
    env.rng = np.random.default_rng([seed, 2])
    env.team_varied = rec["layout"] == "random"
    shift_play.configure(env, True)
    obs = env.reset_slots(range(3))
    slots = env.slots
    if (not env.shared_field or not env.cfg.catch_lobs or env.fuel.count != 504
            or len(slots) != 3 or any(s.cycle_v2_stats["fuel_layout"] != rec["layout"]
            or s.router is not slots[0].router or s.router.sandbox for s in slots)):
        raise ValueError("Incorrect alliance staging")
    capture = team_capture.start(args.out, env, seed, args.index)
    if capture is None or getattr(capture.trace, "frames", None) is None:
        raise RuntimeError("Missing shared physics archive")
    tracker = TeamCredit(3)
    paths = [dict(path=[], events=[], motion=[]) for _ in slots]
    errors = np.empty((STEPS, 3))
    passes = [0]*3
    print("TEAM_ROUTE_START", args.index, seed, rec["layout"], flush=True)
    for t in range(STEPS+1):
        if t % 10 == 0:
            progress()
            check_commit()
            if (args.out/"STOP").exists():
                raise InterruptedError("Route replay stopped")
        p = obs["proprio"]
        goals = [int(s.custody.fresh_score+s.custody.recycled_score) for s in slots]
        loads = [len(s.controller.magazine) for s in slots]
        shots = [int(s.controller.shots_fired)-passes[i] for i, s in enumerate(slots)]
        sensor = int(slots[0].router.scored["blue"])
        if sum(goals) > sensor or any(g > count for g, count in zip(goals, shots)):
            raise RuntimeError("Unattributed team score")
        cmds = None
        if t < STEPS:
            cmds = np.empty((3, 7), dtype=np.float32)
            for i, (driver, slot, path) in enumerate(zip(routes, slots, paths, strict=True)):
                old = driver.phase
                cmds[i], errors[t, i] = driver.command(slot, p[i], t)
                if driver.phase != old:
                    path["events"].append(dict(t=t, phase=driver.phase))
                path["motion"].append(p[i, 2:7].tolist())
                path["path"].append([t, driver.phase, *(p[i, :2]*8).tolist(), loads[i],
                                     shots[i], goals[i], *cmds[i].tolist()])
        capture.save(t, routes, p, cmds)
        if capture.trace.frames is None:
            raise RuntimeError("Physical recording failed")
        if t % 50 == 0 or t == STEPS:
            status = dict(index=args.index, stage="match", control="route", estimated_yaw=True,
                          robots=3, seed=seed, layout=rec["layout"], fuel=504,
                          elapsed_s=t/10, clock_s=slots[0].clock_s, load=loads,
                          phases=[d.phase for d in routes], xy=(p[:, :2]*8).tolist(),
                          shots=shots, ferry_launches=passes, verified=goals,
                          team_score=sum(goals), sensor=sensor, transfer=tracker.report(),
                          parity=slots[0].stage_d_first_inactive,
                          mean_error_m=errors[:min(t+1, STEPS)].mean(axis=0).tolist())
            overnight.write_json(args.out/"progress.json", status)
            print("TEAM_ROUTE", t, loads, goals, sum(goals), status["mean_error_m"], flush=True)
        if t == STEPS:
            break
        obs, reward, done, info = env.step(cmds)
        if info["unhealthy"] or np.any(done) or not np.isfinite(reward).all():
            raise RuntimeError(overnight.rejected_step(seed, t, reward, done, info))
        tracker.observe(slots)
        for i, slot in enumerate(slots):
            passes[i] += len(slot.match_ferry_fired_this_step)

    if not np.all(capture.trace.frames["tick"] == np.arange(STEPS+1)[:, None]):
        raise RuntimeError("Incomplete team recording")
    status.update(source_score=rec["team_score"], source_paths_sha256=args.digest,
                  p95_error_m=np.percentile(errors, 95, axis=0).tolist(),
                  max_error_m=errors.max(axis=0).tolist(),
                  overall_mean_error_m=float(errors.mean()), horizon_s=STEPS/10,
                  archive=str(Path(capture.trace.frames.filename).resolve()))
    overnight.write_json(args.out/f"{args.index:04}_paths.json", paths)
    overnight.write_json(args.out/f"{args.index:04}_result.json", status)
    print("TEAM_ROUTE_COMPLETE", json.dumps(status), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=Path, required=True)
    parser.add_argument("--index", type=int, choices=(17, 24), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_commit(starting=True, assessment_fields=3)
    prepare(args)
    overnight.simulate(args, run, route_factory=environment)


if __name__ == "__main__":
    main()
