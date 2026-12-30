"""Optional live scripted AUTO followed by shared-field PPO, without a reset."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np

from frc_rebuilt.competition_robot import DRIVER_CONTROL_DT_S, FEED_TO_RELEASE_S, KEYBOARD_TRANSLATION_SCALE
from frc_rebuilt.rl import alliance_opening
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_timing import AUTO_TICKS, PAUSE_TICKS, HZ

HANDOFF = AUTO_TICKS + PAUSE_TICKS
# An off request reaches the drive on a controller tick. Leave time for
# a ball already in the rollers to clear the sensor before the horn.
FEED_STOP = AUTO_TICKS - math.ceil((FEED_TO_RELEASE_S + DRIVER_CONTROL_DT_S) * HZ)
HOLD = np.array([0., 0., 0., -1., 1., -1., -1.], np.float32)


def _identity(profile):
    return sha256(json.dumps(profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def upgrade_profile(previous, first, *, tuned=None):
    """Bind the tested route, inherited controller, and release clock to one PPO block."""
    from frc_rebuilt.rl import alliance_opening_203, preload_opening, volley_release
    if (type(first) is not int or first < 3 or (first-3)%8
            or previous.get("version") != 1 or first <= previous["first_index"]):
        raise ValueError("Invalid 203 opening boundary")
    if tuned is not None and tuned.name != "validated_auto.json":
        raise ValueError("Invalid qualified route name")
    route = tuned or Path(__file__).parent/"routes"/"auto203.json"
    profile = dict(version=2, first_index=first, route=route.name, previous_sha256=_identity(previous),
                controller_sha256=sha256(Path(alliance_opening_203.__file__).read_bytes()).hexdigest(),
                release_sha256=sha256(Path(volley_release.__file__).read_bytes()).hexdigest(),
                route_sha256=sha256(route.read_bytes()).hexdigest())
    if json.loads(route.read_bytes()).get("center_preload"):
        profile["preload_sha256"] = sha256(Path(preload_opening.__file__).read_bytes()).hexdigest()
    return profile


def transition_allowed(old, new, index):
    if not new or new["first_index"] != index:
        return False
    if not old:
        return new["version"] == 1
    return (old.get("version")==1 and new.get("version")==2 and (index-3)%8==0
            and new.get("previous_sha256")==_identity(old))


def routine_for(profile):
    if profile.get("version")==2:
        if profile.get("preload_sha256"):
            from frc_rebuilt.rl import preload_opening
            return preload_opening
        from frc_rebuilt.rl import alliance_opening_203
        return alliance_opening_203
    return alliance_opening


def profile_for(out, index):
    """Keep v1 reproducible, including outstanding archived evaluations."""
    path = out / "team_opening.json"
    if not path.exists():
        return None
    profile = json.loads(path.read_bytes())
    first = profile["first_index"]
    if type(first) is not int or first < 3 or profile["version"] != 1:
        raise ValueError("Invalid team opening profile")
    if index < first:
        return None
    digest = sha256(Path(alliance_opening.__file__).read_bytes()).hexdigest()
    if profile["controller_sha256"] != digest:
        raise ValueError("AUTO controller changed since the profile was staged")
    route = profile["route"]
    if route != "8011_early_unwind.json":
        raise ValueError("Unknown team opening")
    raw = (Path(__file__).parent / "routes" / route).read_bytes()
    if sha256(raw).hexdigest() != profile["route_sha256"]:
        raise ValueError("Opening route changed since the profile was staged")
    original = dict(profile, params=json.loads(raw))
    marker = out/"team_opening_203.json"
    if not marker.is_file():
        return original
    next_profile = json.loads(marker.read_bytes())
    if index < next_profile["first_index"]:
        return original
    tuned = out/"validated_auto.json" if next_profile["route"] == "validated_auto.json" else None
    if next_profile != upgrade_profile(original, next_profile["first_index"], tuned=tuned):
        raise ValueError("203 opening or release controller changed since staging")
    raw = (tuned or Path(__file__).parent/"routes"/next_profile["route"]).read_bytes()
    if sha256(raw).hexdigest() != next_profile["route_sha256"]:
        raise ValueError("Qualified opening changed while loading")
    return dict(next_profile, params=json.loads(raw))


def preflight(profile):
    from frc_rebuilt.rl.auto_plan import inspect_plan
    plan = inspect_plan(profile["params"], routine=routine_for(profile))
    if not plan["passed"]:
        raise ValueError("Rejected opening geometry or timing")
    return {name: round(row["gap_m"], 4) for name, row in plan["scenarios"].items()}


def build_opening(profile, large_hopper):
    """Keep the pinned path, time and clearance limits. v11 can finish
    the middle sweep without the old chamber's 59-ball departure trigger.
    """
    params = profile["params"]
    if large_hopper:
        params = dict(params, center_load=math.inf)
    return routine_for(profile).build(params)


def stop_feed(slot):
    if slot.dumping:
        slot.custody.launches.finish_dump()
    slot.dumping = False
    slot.controller.state_machine.set_continuous(False)
    slot.controller.state_machine.finish_single()


def request(routine, drivers, slots, tick, state, *, clear_pickup=True):
    """Exactly the same requests and interlocks in trials and training."""
    if tick >= AUTO_TICKS:
        if tick == AUTO_TICKS:
            for slot in slots:
                c = slot.controller
                stop_feed(slot)
                c.pickup_clear_request = False
                c.pickup_prespin = False
        return np.tile(HOLD, (len(slots), 1))
    if hasattr(routine, "prepare"):
        routine.prepare(drivers, slots)
    cmd = routine.commands(drivers, tick, state)
    for d, s, a in zip(drivers, slots, cmd, strict=True):
        if hasattr(routine, "after_command"):
            routine.after_command(d, s, tick)
        if tick >= FEED_STOP:
            stop_feed(s)
            a[5:7] = -1.
        c = s.controller
        # The archived center return also disabled pickup at 59. Stay on
        # only through the same short scoop before the BUMP approach.
        if (getattr(c, "large_hopper", False) and d.center and d.phase == "return"
                and state[s.index, 1]*8 > -.90 and a[4] > 0 and a[5] < 0 and not s.dumping):
            a[3] = 1.
        c.pickup_clear_request = bool(
            clear_pickup and d.again and not d.center and d.phase == "exit"
            and not s.dumping and a[3] > 0 and a[4] > 0 and a[5] < 0)
        c.keyboard_translation_scale = (float(d.gain) if a[3] < 0 and a[5] < 0
                                        else KEYBOARD_TRANSLATION_SCALE)
        # Match the driver's departure request. Physical crossing and
        # qualification of held FUEL still gate the transition to SCORE.
        if d.phase == "return" and s.cycle_v2.phase is CyclePhase.COLLECT and c.magazine:
            s.cycle_v2._set_phase(CyclePhase.RETURN)
        if (d.phase == "exit" and s.cycle_v2.phase is CyclePhase.SCORE
                and not c.magazine and not s.dumping):
            s.cycle_v2._set_phase(CyclePhase.LEAVE)
    return cmd


def measure(slots):
    return dict(load=[len(s.controller.magazine) for s in slots],
                shots=[int(s.controller.shots_fired) for s in slots],
                goals=[int(s.custody.fresh_score+s.custody.recycled_score) for s in slots],
                sensor=int(slots[0].router.scored["blue"]))


def horn_reading(slots):
    """Include muzzle crossings on the final physics frame before disable."""
    # The last 30 Hz controller poll precedes the camera frame by 1/60 s.
    # Read that pose without stepping physics or commanding rollers. Crossings
    # remain queued for the usual controller update and custody accounting.
    for s in slots:
        if getattr(s.controller, "_muzzle_watch", None):
            s.controller.sync_magazine(s.fuel, set(s.router.pending) | set(s.cycle_v2_reserved_ids))
    return measure(slots)


def scripted_state(driver, slot, phase, p, tick, goals):
    """Keep driver telemetry and trip baselines current without calling its actor."""
    c = slot.controller
    if goals and not driver.first_score:
        driver.first_score = tick
    driver.observe_points(slot, tick, goals)
    if driver.phase == phase:
        return
    if phase == "return":
        driver.handoff_x = float(p[0])
        driver.handoffs += 1
        driver.points.depart(c.magazine)
        if driver.shift:
            driver.shift.departure = (tick, float(p[1])*8.)
    elif phase == "shoot":
        driver.returns += 1
        driver.points.arrive(c.magazine, slot.custody.ever_scored)
        driver.goal_start, driver.launches = goals, int(c.shots_fired)
        if driver.shift:
            driver.shift.departure = None
    elif phase == "exit" and driver.phase == "shoot":
        driver.cycles += int(goals > driver.goal_start)
    driver.enter(phase, tick)
    driver.events[-1]["control"] = "auto"


def handoff(drivers, slots, state):
    """Trust the measured cycle, even if the field kept moving after the horn."""
    phases = []
    for d, s, p in zip(drivers, slots, state, strict=True):
        c = s.controller
        c.keyboard_translation_scale = KEYBOARD_TRANSLATION_SCALE
        c.pickup_clear_request = False
        phase = s.cycle_v2.phase
        if phase is CyclePhase.COLLECT:
            next_phase = "collect"
        elif phase is CyclePhase.LEAVE:
            next_phase = "exit"
        elif phase is CyclePhase.RETURN:
            next_phase = "return"
        elif phase is CyclePhase.SCORE:
            # SCORE can latch while still on the BUMP. Preserve the return
            # until the driver's ordinary home and settle checks pass.
            next_phase = "shoot" if d.phase == "shoot" else "return"
        else:
            # A blocked opening may still be on the original first trip.
            next_phase = d.phase
        d.exit_lane = math.copysign(1.52, float(p[0]))
        if d.shift:
            d.shift.after_pause = True
        if next_phase == "return" and not hasattr(d, "handoff_x"):
            d.handoff_x = float(p[0])
        d.enter(next_phase, AUTO_TICKS)
        d.events[-1].update(control="teleop", onboard=len(c.magazine),
                            cycle=phase.value, physical_tick=HANDOFF)
        phases.append(next_phase)
    return phases


def run_prefix(profile, env, drivers, obs, capture, *, seed, sense, observe, progress, launch_clock=False):
    """Return the live observation after all 230 steps. Recurrent vision is
    warmed via sense. Only observe side effects survive, never PPO samples.
    """
    from scripts.rl import team_capture, overnight
    slots = env.slots
    if len(slots) != 3 or len(env.cameras) != 12 or env.fuel_per_env != 504:
        raise ValueError("Opening requires three robots and one complete shared field")
    large = getattr(env.cfg, "large_hopper", False)
    script = build_opening(profile, large)
    if launch_clock:
        # The opening horn and two-ball tail remain absolute. An attempt
        # with no muzzle crossing cannot start the volley deadline.
        from frc_rebuilt.rl.team_push import LaunchClock
        if profile.get("version") != 2:
            raise ValueError("Launch timing requires the version 2 opening")
        for scripted in script:
            scripted.clock = LaunchClock()
    if any(not KEYBOARD_TRANSLATION_SCALE <= d.gain <= .90 for d in script):
        raise ValueError("Opening speed outside the calibrated range")
    for frame in range(HANDOFF):
        if frame == AUTO_TICKS:
            horn = horn_reading(slots)
        if frame % 10 == 0:
            progress(frame, obs, script)
        state = obs["proprio"]
        sense(obs)
        cmd = request(routine_for(profile), script, slots, frame, state)
        if cmd.shape != (3, 7) or not np.isfinite(cmd).all() or np.abs(cmd).max() > 1.00001:
            raise RuntimeError("Invalid scripted request")
        if frame < AUTO_TICKS:
            for d, s, a, pose, action in zip(drivers, slots, script, state, cmd, strict=True):
                goals = int(s.custody.fresh_score+s.custody.recycled_score)
                scripted_state(d, s, a.phase, pose, frame, goals)
                d.path.append([frame, d.phase, round(float(pose[0])*8, 4), round(float(pose[1])*8, 4),
                               len(s.controller.magazine), int(s.controller.shots_fired), goals,
                               *[round(float(v), 4) for v in action]])
                d.motion.append(pose[2:7].tolist())
        if capture is not None:
            capture.save(frame, script, state, cmd)
        obs, legacy, done, info = env.step(cmd)
        if info["unhealthy"] or done.any() or not np.isfinite(legacy).all():
            raise RuntimeError(overnight.rejected_step(seed, frame, legacy, done, info))
        observe(min(frame+1, AUTO_TICKS))
    at_resume = measure(slots)
    if (at_resume["shots"] != horn["shots"] or
            any(sum(m["goals"]) != m["sensor"] for m in (horn, at_resume))):
        raise RuntimeError("Unexpected disabled release or inconsistent AUTO score")
    team_capture.resume_clock(env, obs)
    phases = handoff(drivers, slots, obs["proprio"])
    if profile.get("version") == 2:
        for d, a in zip(drivers, script, strict=True):
            if d.phase == "shoot" and a.phase == "shoot":
                d.release_clock = a.clock
    data = dict(auto_horn=horn, auto_goals=at_resume["goals"], auto_score=at_resume["sensor"],
                auto_feed_stop_s=FEED_STOP/HZ,
                handoff_load=at_resume["load"], handoff_phase=phases,
                handoff_xy=(obs["proprio"][:, :2]*8).tolist(),
                handoff_parity=slots[0].stage_d_first_inactive)
    if large:
        data["auto_center_limit"] = "time_and_position"
    if profile.get("version") == 2:
        data["auto_departures"] = [dict(tick=a.exit_tick, reason=a.reason,
                                        bypass=a.bypass, cleared=a.clear_tick) for a in script]
    print("TEAM_HANDOFF", json.dumps(data), flush=True)
    return obs, data
