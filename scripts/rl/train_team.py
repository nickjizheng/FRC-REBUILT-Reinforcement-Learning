"""Local two/three-robot shared-field PPO. One physical episode per update."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.rl import overnight, team_opening
from frc_rebuilt.rl.auxiliary_memory import check_commit
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_credit import TeamCredit
from frc_rebuilt.rl.team_recovery import AllianceRecovery, crest_trial, loaded_turn_trial
from frc_rebuilt.rl import team_play as play
from frc_rebuilt.rl import team_tempo
from frc_rebuilt.rl import match_guards


def layout_plan(out, index):
    """Only change the layout mixture between complete PPO/evaluation blocks."""
    marker = out/"team_layout_official.json"
    if marker.is_file():
        plan = json.loads(marker.read_bytes())
        first = plan.get("first_index") if isinstance(plan,dict) else None
        if (type(first) is not int or first < 3 or (first-3)%8
                or plan != {"first_index":first, "version":2, "official_train":6, "official_only":True}
                or plan["official_only"] is not True):
            raise ValueError("Invalid official-only schedule")
        if index >= first:
            return plan
    file = out/"team_layout.json"
    if not file.is_file():
        return None
    plan = json.loads(file.read_bytes())
    first = plan["first_index"]
    if (type(first) is not int or first < 3 or (first-3)%8
            or plan != {"first_index":first, "version":1, "official_train":5}):
        raise ValueError("Invalid team layout schedule")
    return plan if index >= first else None


def _scheduled_control(out, index, control):
    """Enable an opt-in mechanical correction only on a block boundary."""
    marker = out/f"team_{control}.json"
    if not marker.is_file():
        return False
    plan = json.loads(marker.read_bytes())
    first = plan.get("first_index")
    if (type(first) is not int or first < 3 or (first-3)%8
            or plan != {"first_index":first, "version":1}):
        raise ValueError(f"Invalid {control} schedule")
    return index >= first


def crossing_grace(out, index):
    return _scheduled_control(out, index, "crossing_grace")


def continuation_for(out, index, previous):
    """Lock one isolated lineage to its own Adam history for a bounded trial."""
    path = out / "team_continuation.json"
    prior = previous.get("continuation")
    if not path.is_file():
        if prior is not None:
            raise ValueError("Missing continuation schedule")
        return None
    spec = json.loads(path.read_bytes())
    if (not isinstance(spec, dict)
            or set(spec) != {"version", "first_index", "blocks", "lr", "parent_sha256"}
            or type(spec["version"]) is not int or spec["version"] != 1
            or type(spec["first_index"]) is not int or spec["first_index"] < 3
            or (spec["first_index"] - 3) % 8
            or type(spec["blocks"]) is not int or spec["blocks"] < 1
            or spec["lr"] not in (.00015, .0003)
            or not isinstance(spec["parent_sha256"], str) or len(spec["parent_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in spec["parent_sha256"])):
        raise ValueError("Invalid continuation schedule")
    first = spec["first_index"]
    if not first <= index < first + 8 * spec["blocks"]:
        raise ValueError("Outside the requested PPO continuation horizon")
    if index == first:
        if hashlib.sha256((out/"latest_team.pt").read_bytes()).hexdigest() != spec["parent_sha256"]:
            raise ValueError("Unexpected continuation parent")
    elif prior != spec or previous.get("index", index-1) != index-1:
        raise ValueError("Incompatible continuation checkpoint")
    return spec


def configure_value_fit(args, index, team, opt):
    """Apply after any parent restore. Never lose an explicit fit request on a fork."""
    from frc_rebuilt.rl.team_ppo import enable_value_fit
    enabled = "team_value_scale" in opt.param_groups[0]
    if not getattr(args, "rollout_only", False) and (
            getattr(args, "continuation", None) or _scheduled_control(args.out, index, "value_fit")):
        if not enabled and (index-3) % 8:
            raise ValueError("Cannot change critic training inside a team block")
        enable_value_fit(team, opt)
        enabled = True
    return enabled


def corner_brake(out, index, profile):
    return bool(profile and profile.post_clearance and _scheduled_control(out, index, "corner_brake"))


def throat_retry(out, index):
    return _scheduled_control(out, index, "throat_retry")


def short_volley(out, index, opening):
    """Allow the teleop timer to run while a new AUTO is still in trials."""
    return bool(opening and (opening.get("version")==2 or _scheduled_control(out,index,"short_volley")))


def preload_handoff_time(opening):
    """Release an unfinished first cycle during the disabled handoff, without a score event."""
    if opening and opening.get("version")==2 and opening.get("params",{}).get("center_preload"):
        return team_opening.AUTO_TICKS/10
    return 0.


def configure_short_volley(drivers, slots, *, live_volley=False):
    from frc_rebuilt.rl.volley_release import ReleaseClock
    for driver,slot in zip(drivers,slots,strict=True):
        if live_volley and not driver.time_from_launch:
            raise ValueError("Live volley timing requires the first launch clock")
        driver.live_volley = live_volley
        if driver.release_clock is None:
            driver.release_clock = ReleaseClock()
        slot.controller.allow_loaded_clear = True


def stage_hopper(source, out, episodes):
    """Select the worker's USD overlay before Isaac builds the shared field.

    --episodes is exclusive. The supervisor launches fresh workers at 3+8k.
    The actual checkpoint start is verified in hopper_record before any steps.
    """
    marker = out / "team_hopper.json"
    original, target = source / "match_repairs.json", out / "match_repairs.json"
    if marker.is_file():
        plan = json.loads(marker.read_bytes())
        if (not isinstance(plan, dict) or set(plan) - {"version", "first_index", "capacity"}
                or type(plan.get("version")) is not int or plan["version"] != 1
                or type(plan.get("first_index")) is not int or plan["first_index"] < 3
                or (plan["first_index"] - 3) % 8
                or ("capacity" in plan and (type(plan["capacity"]) not in (int, float)
                                           or not 0 < plan["capacity"] <= 504))):
            raise ValueError("Invalid team_hopper.json schedule or capacity")
        if plan["first_index"] < episodes:
            if json.loads(original.read_bytes()) != {"version": 1, "template": "v10"}:
                raise ValueError("Expanded hopper requires a v10 source")
            overnight.write_json(target, dict(version=1, template="v11"))
            return plan
    if original.is_file():
        shutil.copyfile(original, target)
    return None


def stage_sender(out, episodes):
    """Select one complete scheduled eight-game worker, including any retries."""
    from dataclasses import asdict
    from frc_rebuilt.compressed_shot import ShotProfile
    first = episodes - 8
    marker = out / f"team_sender_{first:04}.json"
    if not marker.is_file():
        return None
    spec = json.loads(marker.read_bytes())
    target = out / "match_repairs.json"
    if (first < 3 or (first-3)%8 or not isinstance(spec, dict)
            or set(spec)-{"version", "first_index", "profile", "template"}
            or spec.get("template","v12") not in ("v10","v12","v13","v14","v15")
            or not {"version","first_index","profile"} <= set(spec)
            or spec["version"] != 1 or spec["first_index"] != first
            or not isinstance(spec["profile"], dict)
            or json.loads(target.read_bytes()) != dict(version=1, template="v10")):
        raise ValueError("Invalid sender schedule or incompatible field")
    profile = ShotProfile(**spec["profile"])
    overnight.write_json(target, dict(version=1, template=spec.get("template","v12")))
    return dict(spec, profile=asdict(profile))


def apply_sender(plan, contact, start, previous, env):
    """Never let a retry silently change the foam or the three motor profiles."""
    from frc_rebuilt.compressed_shot import ShotProfile
    template = (contact or {}).get("template")
    if ((not plan and template in ("v12", "v13", "v14", "v15"))
            or (plan and template != plan.get("template","v12"))):
        raise ValueError("Mismatched FUEL material and sender plan")
    if (start-3)%8 and (previous.get("sender") != plan or
                       (plan and previous.get("contact_contract") != contact)):
        raise ValueError("Sender changed within block")
    if not plan:
        return {}
    if not plan["first_index"] <= start < plan["first_index"]+8:
        raise ValueError("Worker straddles sender schedule")
    if len(env.slots) != 3 or any(s.controller.large_hopper for s in env.slots):
        raise ValueError("Sender trial requires three original robots")
    profile = ShotProfile(**plan["profile"])
    for s in env.slots:
        s.controller.compressed_shot = profile
    return dict(sender=plan, contact_contract=contact)


def start_sender_report(slots):
    """Per-match 30 Hz command counts, excluded from observations and rewards."""
    rows = []
    for slot in slots:
        row = dict(score_ticks=0, speed_adjusted_ticks=0, deck_override_ticks=0,
                   min_exit_change_mps=0., max_guide_mps=0.)
        slot.controller.sender_commands = row
        rows.append(row)
    return rows


def save_frozen_match(out, status):
    """Keep the sampled driving decisions but never train or publish weights."""
    if status["stage"] != "match" or status["elapsed_s"] != 159.9:
        raise ValueError("Expected a complete isolated match")
    report = dict(status, rollout_only=True, sampled_ticks=status["ppo_ticks"],
                  ppo_ticks=0, actor_delta=0.)
    overnight.write_json(out/f"{status['index']:04}_result.json", report)
    overnight.write_json(out/"rollout_done.json", dict(index=status["index"]))
    return report


def hopper_record(plan, contact, start, previous, solo):
    """Pin the physical experiment to its first block and the loaded weights."""
    prior = previous.get("contact_contract") or {}
    if bool(plan) != ((contact or {}).get("template") == "v11"):
        raise ValueError("Unexpected team hopper geometry")
    if prior.get("template") == "v11" or previous.get("hopper"):
        if not plan or previous.get("hopper") != plan or prior != contact:
            raise ValueError("Team hopper changed since checkpoint")
    elif plan and (start != plan["first_index"] or prior.get("template") not in (None, "v10")):
        raise ValueError("Start a fresh v11 worker at the scheduled v10 block boundary")

    record = dict(contact_contract=contact)
    if plan:
        record["hopper"] = plan
        fullness = getattr(solo, "fullness", None)
        if "capacity" in plan:
            if fullness is None:
                raise ValueError("No fullness preference in the frozen solo policy")
            # Only this worker's inference copy. Keep raw counts and the /64
            # input convention used by the frozen networks and team optimizer.
            fullness.capacity[...] = plan["capacity"]
        if fullness is not None:
            record["fullness_capacity"] = float(fullness.capacity)
    return record


def collection_plan(out, contact, start, previous, solo):
    """Optional calibrated fullness input and potential for one training lineage."""
    marker = out / "team_collection.json"
    prior = previous.get("collection_plan")
    if not marker.is_file():
        if prior is not None:
            raise ValueError("Missing collection plan for this checkpoint")
        return None
    plan = json.loads(marker.read_bytes())
    if (not isinstance(plan, dict)
            or set(plan) != {"version", "first_index", "capacity", "pickup_weight"}
            or plan["version"] != 1 or type(plan["first_index"]) is not int
            or plan["first_index"] < 3 or (plan["first_index"]-3) % 8
            or type(plan["capacity"]) not in (int, float) or not 0 < plan["capacity"] <= 504
            or type(plan["pickup_weight"]) not in (int, float) or not 0 <= plan["pickup_weight"] <= .3
            or (contact or {}).get("template") != "v15"):
        raise ValueError("Invalid calibrated collection plan")
    if (prior != plan if prior is not None else start != plan["first_index"]):
        raise ValueError("Collection plan changed since checkpoint")
    if getattr(solo, "fullness", None) is None:
        raise ValueError("Expected the frozen solo fullness preference")
    # A soft preference in the inference copy only. It does not cap intake,
    # mask a departure action or alter the original /64 observation units.
    solo.fullness.capacity[...] = plan["capacity"]
    return plan


def pickup_potential(before, after, weight, *, final=False):
    """One physical tick. Zero-duration option rows add no shaping reward.

    Discounting at PPO's gamma cancels intermediate loads, including
    spills and recaptures. Force zero terminal potential so unscored
    cargo at the horn cannot become a bonus.
    """
    future = 0. if final else overnight.GAMMA * np.asarray(after, dtype=np.float32)
    return weight * (future - np.asarray(before, dtype=np.float32))


def schedule(index, *, layout=None):
    # Run the same official opening with and without reflection. Only the
    # second drill trains, and only the full matches count as match scores.
    if index == 0:
        return "mirror_check", False, False, 0, 75
    if index == 1:
        return "opening", True, False, 0, 90
    if index == 2:
        return "shift_drill", True, False, 260, 420
    j = index-3
    if layout is not None and index >= layout["first_index"]:
        if layout.get("official_only") is True:
            return "match", j%8 < 6, False, 0, 1599
        # Five default starts, one perturbed midway through training. Both
        # greedy evaluations run on the same frozen weights, default first.
        return "match", j%8 < 6, j%8 in (3,7), 0, 1599
    return "match", j % 8 < 6, bool(j % 2), 0, 1599


def score(slots):
    return [int(s.custody.fresh_score+s.custody.recycled_score) for s in slots]


def step_reward(slots, tracker, first, seen, elapsed, *, transfers=None):
    """Verified individual and shared goals dominate collection shaping."""
    n = len(slots)
    bonus = tracker.observe(slots)
    goals = np.array([len(s.match_scored_this_step) for s in slots], np.float32)
    # Keep the original fresh-only ledger for comparable diagnostics.
    # A conversion pays once from one ledger, never from both.
    shaped = .20*bonus if transfers is None else .40*transfers.observe(slots)
    r = .65*goals + .35*goals.mean() + shaped
    for i, slot in enumerate(slots):
        if first[i] is None:
            if slot.cycle_v2.phase is CyclePhase.COLLECT:
                first[i] = elapsed/10
                r[i] += .6
                if all(t is not None for t in first):
                    r += .15
            else:
                r[i] -= .008
        # No pickup farming on a repeat capture, teammate spill or preload.
        held = set(slot.controller.magazine)
        if slot.cycle_v2.phase is CyclePhase.COLLECT:
            r[i] += .012*len(held - seen)
        seen.update(held)
    return r


def match_settings(args, index):
    """A frozen comparison can reuse a seed without changing the checkpoint schedule."""
    layout = getattr(args, "layout_plan", None)
    mode = schedule(index, layout=layout)
    seed = getattr(args, "evaluation_seed", None)
    if seed is None:
        if getattr(args, "joint", None):
            from scripts.rl.team_joint import field_seed
            if not layout or layout.get("official_only") is not True or mode[0] != "match":
                raise ValueError("Joint training requires full official matches")
            return (*mode, field_seed(args.joint, args.seed+index))
        return (*mode, args.seed+index)
    if (not getattr(args, "rollout_only", False) or type(seed) is not int or seed < 0
            or not layout or layout.get("official_only") is not True
            or index < layout["first_index"] or mode[0] != "match" or mode[2:] != (False,0,1599)):
        raise ValueError("A comparison seed requires an isolated full official evaluation")
    return "match", False, False, 0, 1599, seed


def rollout(args, env, index, team, solo, frozen, collector, navigator, progress):
    import torch
    from scripts.rl import shift_play
    from frc_rebuilt.rl.spatial_ppo import choose, inputs, History
    from frc_rebuilt.rl.return_ppo import decide as steer
    mixture = getattr(args, "layout_plan", None)
    name, explore, varied, offset, steps, seed = match_settings(args, index)
    opening = getattr(args, "opening", None)
    pause = team_opening.PAUSE_TICKS if opening else 0
    if opening and (name != "match" or offset != 0):
        raise ValueError("Programmed opening requires a full match")
    torch.manual_seed(seed)
    env.rng = np.random.default_rng([seed, 2])
    env.team_varied = varied
    n = len(env.slots)
    shift_play.configure(env, True)
    env.cfg.stage_d_prefix_rescue_s = preload_handoff_time(opening)
    obs = env.reset_slots(range(n))
    if offset:
        # Practice a blackout sooner. The clock, parity and pose observations
        # must agree, and this abbreviated drill is excluded from match stats.
        for slot in env.slots:
            slot.clock_s = offset/10
            slot.stage_d_first_inactive = slot.router.match_first_inactive = "blue"
        obs["proprio"][:, 7] = offset/1600
        obs["proprio"][:, -1] = 1-offset/1600
    profile = getattr(args, "tempo", None)
    trial, window_advice = team_tempo.split_controls(profile)
    metrics = team_tempo.Metrics() if trial else None
    motion = None
    from frc_rebuilt.rl import team_push
    plan_motion = team_push.profile_for(args.out, index)
    from frc_rebuilt.rl import hub_stall
    hub_release = hub_stall.HubStall(n) if hub_stall.enabled(args.out, index) else None
    night = getattr(args,"night_trial",None)
    # Keep the behavior distribution in force through the matching PPO update.
    team.leave_scale = 1.35 if explore and (night or {}).get("variant")=="leave_probe" else 1.
    edge_trial = (night or {}).get("variant") == "hub_edge"
    if edge_trial:
        if hub_release or args.out.name!="plus":
            raise ValueError("Incompatible HUB release trial")
        hub_release = hub_stall.HubStall(n, edge=True)
    lip = curve = speed_trial = None
    from frc_rebuilt.rl.far_lip_guard import FarLipGuard, rapid_trial
    rapid_lip = rapid_trial(args.out, index)
    joint = getattr(args, "joint", None)
    progress_signal = None
    if joint and joint["variant"] == "progress":
        from scripts.rl.team_joint import Progress
        if night or rapid_lip or not trial or not trial.trench_escape or not opening:
            raise ValueError("Progress study requires the standard trench and AUTO profile")
        progress_signal = Progress(n)
        lip = FarLipGuard(n, rapid=True)
    if rapid_lip:
        if night or not plan_motion or not opening:
            raise ValueError("TRENCH trial needs a separate motion block with AUTO")
        lip = FarLipGuard(n, rapid=True)
    if night:
        from frc_rebuilt.rl.circle_sweep import CircleSweep
        from frc_rebuilt.rl.clear_speed import ClearSpeed
        lip = FarLipGuard(n, min_load=16 if night.get("variant")=="lip16" else 32) if night["lip"] else None
        curve = CircleSweep(n,night["circle"]) if night["circle"] else None
        speed_trial = ClearSpeed(night["speed"]) if night["speed"] else None
    push = team_push.Push(plan_motion["stage"]) if plan_motion else None
    if push and not (trial and trial.agile and trial.side_pickup and trial.peak_translation == .85
                     and opening and opening.get("version") == 2):
        raise ValueError("Motion stages need the calibrated team settings")
    if trial and trial.agile:
        from frc_rebuilt.rl.team_motion import Motion
        motion = Motion(n,turn_brake=trial.turn_brake)
    wall_sweep = None
    if (night or {}).get("variant")=="wall_sweep":
        from frc_rebuilt.rl.team_pickup import WallSweep
        if not (trial and trial.side_pickup and push):
            raise ValueError("Wall sweep requires a camera pickup motion block")
        wall_sweep = WallSweep(n)
    crossing = trench = spacing = egress = pickup = return_traffic = side_credit = None
    if trial and trial.camera_pickup:
        from frc_rebuilt.rl.team_pickup import Pickup, SideCredit
        pickup = Pickup(n,memory=trial.pickup_memory,adaptive=trial.adaptive_pickup,
                        side_pickup=trial.side_pickup)
        if trial.side_pickup:
            side_credit = SideCredit(n)
    if trial and trial.trench_option:
        from frc_rebuilt.rl.team_egress import Egress
        egress = Egress(n,check_mouth=trial.check_mouth,check_fold=trial.check_fold,
                        oncoming=(night or {}).get("variant")=="oncoming")
    if trial and trial.spacing:
        from frc_rebuilt.rl.team_spacing import Spacing
        spacing = Spacing(n,clear_home=trial.clear_home)
    trench_ticks = 0
    if trial and trial.yield_crossing:
        from frc_rebuilt.rl.team_crossing import Crossing
        crossing = Crossing(n)
    if trial and trial.return_traffic:
        from frc_rebuilt.rl.team_returns import ReturnTraffic
        return_traffic = ReturnTraffic()
    if profile and (profile.trench_escape or profile.trench_return):
        from frc_rebuilt.rl.team_trench import TrenchRecovery
        trench = TrenchRecovery(n,inner_bump=profile.inner_bump,return_only=profile.trench_return,
                                protect_lip=profile.protect_lip or progress_signal is not None,
                                loaded_lip=profile.loaded_lip)
    slide = None
    if trial and trial.slide_guard:
        from frc_rebuilt.rl.team_slide import SlideGuard
        slide = SlideGuard(n)
    post = None
    brake = corner_brake(args.out, index, profile)
    if profile and profile.post_clearance:
        from frc_rebuilt.rl.team_post_clearance import PostClearance
        post = PostClearance(n, protect_corner=brake)
    keep = bool(profile and profile.keep_crossing)
    ramp_yield = keep and _scheduled_control(args.out,index,"ramp_yield")
    queue = None
    if profile and profile.ramp_queue:
        from frc_rebuilt.rl.team_ramp_queue import RampQueue
        if profile.reset_approach and not ramp_yield:
            raise ValueError("Ramp approach reset requires scheduled ramp right of way")
        queue = RampQueue(assist=ramp_yield, reset_approach=profile.reset_approach,
                          feedback_reset=(night or {}).get("variant")=="return_reset")
    queue_switch = _scheduled_control(args.out, index, "queue_switch")
    if queue_switch and (not ramp_yield or queue is None or return_traffic is None):
        raise ValueError("Queue switch requires ramp and return traffic controls")
    clear_exit = None
    if profile and profile.clear_exit:
        from frc_rebuilt.rl.team_home_clearance import HomeClearance
        clear_exit = HomeClearance(n,exit_only=True)
    from frc_rebuilt.rl.ramp_departure import intervention_plan, RampDeparture
    plan = intervention_plan(args.out,index)
    priority = departure = return_retry = approach = late = None
    if plan:
        if not (ramp_yield and trial and trial.side_pickup and push and egress and opening):
            raise ValueError("Intervention requires team guidance and the calibrated official opening")
        from frc_rebuilt.rl.exit_priority import ExitPriority
        priority = ExitPriority(n)
        if plan["exit"]:
            departure = RampDeparture(n)
        if plan["returns"]:
            from frc_rebuilt.rl.return_unstick import ReturnUnstick
            return_retry = ReturnUnstick(n)
        if plan.get("reservation"):
            from frc_rebuilt.rl.approach_space import ApproachSpace
            approach = ApproachSpace(n)
        if plan["late"]:
            from frc_rebuilt.rl.late_pickup import LatePickup
            late = LatePickup(n)
    grace = keep and crossing_grace(args.out, index)
    crest = ramp_yield and crest_trial(args.out, index)
    loaded_turn = ramp_yield and loaded_turn_trial(args.out, index)
    recovery = AllianceRecovery(n, tilt_recovery=bool(trial),
                                keep_crossing=keep, crossing_grace=grace,ramp_yield=ramp_yield,
                                efficient_exit=bool(trial and trial.efficient_exit),crest_retry=crest,
                                loaded_turn=loaded_turn)
    recovery_ticks = np.zeros(n, dtype=int)
    tracker = TeamCredit(n)
    radio = transfers = None
    strategic = bool(trial and trial.strategic_ferry)
    receive_v2 = getattr(args,"receive_v2",False)
    if receive_v2 or strategic:
        from frc_rebuilt.rl.team_receive import Relay, TeamRadio
        from frc_rebuilt.rl.team_transfers import TransferLedger
        radio, transfers = (Relay() if strategic else TeamRadio()), TransferLedger(n)
    coord = play.Coordination(team, solo, n, explore, radio=radio)
    coord.timing_enabled = bool(plan and plan.get("timing"))
    if coord.timing_enabled and not (window_advice and trial.adaptive_cycle):
        raise ValueError("Timing requires adaptive team windows")
    coord.cycle_budget = bool(trial and trial.cycle_budget)
    coord.close_margin = bool(trial and trial.close_margin)
    coord.adaptive_cycle = bool(trial and trial.adaptive_cycle)
    coord.return_traffic = return_traffic is not None
    drivers = []
    seen = set()
    for i, slot in enumerate(env.slots):
        seen.update(slot.controller.magazine)
        layout = slot.cycle_v2_stats["fuel_layout"]
        if layout != ("random" if varied else "official"):
            raise RuntimeError("Inconsistent team layout")
        d = overnight.Driver(slot, coord.wrap(frozen, i), i, layout, False, 99, pace=frozen.pace)
        # Clear any previous game's teleop opt-in before running the prefix.
        slot.controller.allow_loaded_clear = False
        if night:
            d.late_home_enabled = night["home"]
        if late:
            d.late_home_enabled = True
        d.release_on_clear = bool(trial)
        d.closed_topup = bool(trial and trial.closed_topup)
        if window_advice:
            from frc_rebuilt.rl.team_windows import REVIEW
            d.shift.review_every = REVIEW
        d.pickup_clearance = env.cfg.pickup_clearance
        d.starts = offset
        if radio is not None:
            d.shift.team_radio = radio
        drivers.append(d)
    if len(seen) != 8*n:
        raise RuntimeError("Preload collision")
    initial = dict(index=index, stage=name, explore=explore, layout=layout, seed=seed,
                   robots=n, cameras=len(env.cameras), fuel=int(env.fuel.count),
                   start_s=offset/10, horizon_s=steps/10, starts=env.starts, recovery="clearance_v2")
    initial.update(args.hopper_record)
    initial["match_guards"] = match_guards.record()
    if joint:
        initial["joint"] = joint
    if getattr(args, "value_fit", False):
        initial["independent_value_fit"] = True
    if getattr(args, "continuation", None):
        initial["continuation"] = args.continuation
    if getattr(args, "checkpoint_choice", None):
        initial["checkpoint_choice"] = args.checkpoint_choice
    if getattr(args, "rollout_only", False):
        initial["rollout_only"] = True
        if getattr(args,"weight_edit",None):
            initial["weight_edit"] = args.weight_edit
        if getattr(args,"evaluation_seed",None) is not None:
            initial["evaluation_seed"] = seed
    if push:
        initial["motion_plan"] = plan_motion
    if hub_release:
        initial["hub_release_trial"] = 2 if edge_trial else 1
    if rapid_lip:
        initial["rapid_lip_trial"] = 1
    if night:
        initial["night_trial"] = night
        initial["leave_logit_scale"] = team.leave_scale
    if initial.get("sender"):
        initial["sender_commands"] = start_sender_report(env.slots)
    if profile:
        initial["tempo"] = profile.record()
    if plan:
        initial["drive_intervention"] = plan
    if grace:
        initial["crossing_grace_ticks"] = 1
    if ramp_yield:
        initial["ramp_yield"] = True
    if queue_switch:
        initial["queue_switch"] = True
    if crest:
        initial["exit_crest_trial"] = 1
    if loaded_turn:
        initial["loaded_turn_trial"] = 1
    if brake:
        initial["corner_brake"] = True
    if trial:
        initial["recovery"] = "clearance_tilt_v3"
    if profile and profile.guarded_clock:
        initial["recovery"] = "clearance_v2_ramp_post"
        if profile.trench_return:
            initial["recovery"] += "_trench"
    if mixture:
        initial.update(layout_plan=mixture)
    if opening:
        initial.update(opening=opening, pause_ticks=pause, control="auto_then_team",
                       teleop_ticks=steps-team_opening.AUTO_TICKS)
    print("TEAM_START", json.dumps(initial), flush=True)
    from scripts.rl import team_capture
    capture = team_capture.start(args.out,env,seed,index,pause_ticks=pause) if name=="match" else None
    first, history, start = [None]*n, None, time.perf_counter()

    def checked_progress():
        progress()
        check_commit()
        if (args.out/"STOP").exists():
            raise InterruptedError("Stop requested")

    def sense(observation):
        nonlocal history
        reflected = play.left_view(observation)
        frames, state = inputs(reflected, "cuda")
        row, cmd = choose(collector, frames, state, history, explore=False)
        history = History(row.memory, state, torch.zeros(n, dtype=torch.bool, device="cuda"))
        return reflected, cmd

    def observe(elapsed):
        if radio is not None:
            radio.transmit(env.slots, elapsed+offset)
        if strategic and not receive_v2:
            # Measure recycled passes too, keeping the current training reward.
            transfers.observe(env.slots)
        return step_reward(env.slots, tracker, first, seen, elapsed,
                           transfers=transfers if receive_v2 else None)

    def opening_progress(frame, current, script):
        checked_progress()
        active = min(frame, team_opening.AUTO_TICKS)
        phases = [d.phase for d in script] if frame < team_opening.AUTO_TICKS else ["disabled"]*n
        goals = score(env.slots)
        status = dict(**initial, elapsed_s=active/10, clock_s=active/10, physical_s=frame/10,
                      wall_s=round(time.perf_counter()-start, 2), first_exit_s=first,
                      xy=(current["proprio"][:, :2]*8).tolist(),
                      load=[len(s.controller.magazine) for s in env.slots],
                      phases=phases, verified=goals, team_score=sum(goals),
                      recovering=[False]*n, recovery_ticks=recovery_ticks.tolist(),
                      sensor=int(env.slots[0].router.scored["blue"]),
                      raw_passes=[int(s.ferry_fires) for s in env.slots],
                      transfer=tracker.report(), parity=env.slots[0].stage_d_first_inactive)
        overnight.write_json(args.out/"progress.json", status)
        print("TEAM_AUTO", index, frame, phases, status["load"], goals, flush=True)

    begin = 0
    if opening:
        with torch.no_grad():
            obs, handoff = team_opening.run_prefix(
                opening, env, drivers, obs, capture, seed=seed,
                sense=sense, observe=observe, progress=opening_progress,
                launch_clock=push is not None)
        if coord.rows or coord.decisions:
            raise RuntimeError("Scripted actions cannot train the team policy")
        initial.update(handoff)
        if preload_handoff_time(opening):
            initial["preload_handoff_rescued"] = [bool(s.stage_d_rescued) for s in env.slots]
            if any(s.cycle_v2.phase is CyclePhase.FIRST_CYCLE for s in env.slots):
                raise RuntimeError("Unfinished scripted first cycle at PPO handoff")
        if "sender_commands" in initial:
            initial["auto_sender_commands"] = [row.copy() for row in initial["sender_commands"]]
        begin = team_opening.AUTO_TICKS

    if short_volley(args.out,index,opening):
        initial["short_volley"] = True
        if _scheduled_control(args.out,index,"launch_clock"):
            initial["launch_clock"] = True
            for d in drivers:
                d.time_from_launch = True
        configure_short_volley(drivers,env.slots,live_volley=bool(trial and trial.live_volley))
    retry = bool(opening and throat_retry(args.out,index))
    if retry:
        initial["throat_retry"] = True
        for slot in env.slots:
            slot.controller.throat_retry_enabled = True

    plan = initial.get("collection_plan")
    shaped = plan and explore and not getattr(args, "rollout_only", False)
    if shaped:
        last_load = [len(s.controller.magazine) for s in env.slots]
    for step in range(begin, steps):
        tick = step + offset
        if step % 10 == 0:
            checked_progress()
        with torch.no_grad():
            reflected, cmd = sense(obs)
            coord.state = play.observations(obs, drivers, tick, env.slots[0].stage_d_first_inactive,
                                            radio=radio)
            if progress_signal is not None:
                coord.blocked_motion = progress_signal.observe(tick, coord.state, [d.phase for d in drivers])
            if window_advice:
                coord.window_clock = (tick,env.slots[0].stage_d_first_inactive,bool(opening))
            for i, (d, slot) in enumerate(zip(drivers, env.slots, strict=True)):
                # Keep the left collector's recurrent map in one frame. Later
                # navigation and shooting always operate in true field axes.
                mirror = (i == 1 and d.phase == "exit" and not d.handoffs
                          and slot.cycle_v2.phase is not CyclePhase.COLLECT)
                view = reflected if mirror else obs
                base = play.unmirror(cmd[i]) if i == 1 and not mirror else cmd[i]
                if d.closed_topup:
                    d.topup_peers = [(float(p[0])*8, float(p[1])*8)
                                     for j,p in enumerate(obs["proprio"]) if j != i]
                    if strategic:
                        # Screen the swept segment against both current and
                        # approaching teammates, including during lob staging.
                        d.topup_peers.extend((float(p[0])*8+2.*float(p[4]),float(p[1])*8+2.*float(p[5]))
                                             for j,p in enumerate(obs["proprio"]) if j != i)
                act = d.act(slot, view["proprio"][i], view["surround"][i], tick, base,
                            lambda x: steer(navigator, x, explore=False)[0])
                cmd[i] = play.unmirror(act) if mirror else act
            if radio is None:
                play.announce_passes(drivers, tick)
            if push:
                before_pickup = cmd[:, :3].copy()
            if pickup is not None:
                pickup.apply(env.slots,drivers,obs,cmd,tick)
            guided = np.zeros(n,bool)
            yield_mask = None
            if priority:
                yield_mask = priority.apply(env.slots,drivers,obs["proprio"],cmd,tick,guided)
            if egress is not None:
                play.refresh_phases(coord.state, drivers)
                guided = egress.apply(coord, env.slots, drivers, obs["proprio"], cmd, tick,
                                      defer=priority.defer if priority else None)
            if yield_mask is not None:
                guided |= yield_mask
            if departure:
                guided |= departure.apply(env.slots,drivers,obs["proprio"],cmd,tick,guided)
            override = recovery.apply(env.slots, drivers, obs["proprio"], cmd, tick,exit_control=guided)
            if lip:
                override |= lip.apply(env.slots, drivers, obs["proprio"], cmd, tick, override|guided)
            if trench is not None:
                escaped = trench.apply(env.slots, drivers, obs["proprio"], cmd, tick, override)
                trench_ticks += int(escaped.sum())
                override |= escaped
                guided &= ~escaped
            if slide is not None:
                override |= slide.apply(env.slots, drivers, obs["proprio"], cmd, tick, override|guided)
            if post is not None:
                override |= post.apply(env.slots,drivers,obs["proprio"],cmd,tick,override|guided)
            if approach:
                override |= approach.apply(env.slots, drivers, obs["proprio"], cmd, tick,
                                           override|guided, return_retry)
            if return_retry:
                override |= return_retry.apply(env.slots,drivers,obs["proprio"],cmd,tick,override|guided)
            if queue is not None:
                override |= queue.apply(env.slots,drivers,obs["proprio"],cmd,tick,override|guided)
            if clear_exit is not None:
                # Only the parked shooter may yield. Do not enable the
                # transit trial's steering inputs or its pressure cost.
                override |= clear_exit.apply_pose(env.slots,drivers,obs["proprio"],cmd,tick,override|guided)
            if crossing is not None or spacing is not None:
                # The high-level choices have now all been made. Drive masks
                # and peer phases must refer to the same simultaneous decision.
                play.refresh_phases(coord.state, drivers)
            traffic = team_tempo.Traffic(coord.state, horizon=1.25 if crossing else .55) if trial else None
            if crossing is not None:
                override |= crossing.apply(env.slots, drivers, traffic, cmd, tick, override)
            if return_traffic is not None:
                override |= return_traffic.apply(env.slots, drivers, traffic, cmd, tick,
                                                 override|guided, coord.choose_return,
                                                 expired_pair=queue.expired_pair if queue_switch else None)
            if spacing is not None:
                override |= spacing.apply(env.slots, drivers, traffic, cmd, tick, override|guided)
            if hub_release:
                override |= hub_release.apply(env.slots, drivers, obs["proprio"], cmd, tick, override|guided)
            recovery_ticks += override
            if pickup is not None and pickup.inputs is not None:
                from frc_rebuilt.rl.team_pickup import PICKUP_INPUTS
                # State is rebuilt from sensors next tick. The PPO sample
                # retains exactly these inputs and the resulting drive prior.
                coord.state[:,PICKUP_INPUTS] = pickup.inputs
            if motion is not None:
                motion.apply(env.slots,drivers,obs,cmd,tick,traffic,override|guided)
            if push:
                push.apply(env.slots, drivers, obs, cmd, tick, traffic,
                           override|guided, before_pickup, pickup)
            if curve:
                curve.apply(env.slots, drivers, obs, cmd, tick, traffic, override|guided, before_pickup)
            if wall_sweep:
                wall_sweep.apply(env.slots,drivers,obs,cmd,tick,traffic,override|guided,
                                 before_pickup,coord.state)
            if late:
                late.apply(env.slots,drivers,obs,cmd,tick,traffic,override|guided,before_pickup,coord.state)
            sample = coord.drive(cmd, drivers, overridden=override|guided, traffic=traffic)
            if side_credit is not None:
                side_credit.prepare(obs["proprio"],cmd,drivers,sample.mask[:,0].numpy())
            if trial:
                pressure = metrics.step(traffic, drivers, env.slots, cmd, override|guided,
                                        sample.mask[:,0].numpy(), push.peak if push else trial.peak_translation,
                                        agile=trial.agile)
            if speed_trial:
                speed_trial.apply(env.slots,drivers,obs,cmd,tick,traffic,override|guided)
        if not np.isfinite(cmd).all() or np.abs(cmd).max() > 1.00001:
            raise RuntimeError("Invalid team command")
        for i, (d, slot) in enumerate(zip(drivers, env.slots, strict=True)):
            p = obs["proprio"][i]
            d.path.append([tick, d.phase, round(float(p[0])*8, 4), round(float(p[1])*8, 4),
                           len(slot.controller.magazine), d.points.shots, d.points.goals,
                           *[round(float(v), 4) for v in cmd[i]]])
            d.motion.append(p[2:7].tolist())
        if capture is not None:
            capture.save(tick+pause,drivers,obs["proprio"],cmd)
        obs, legacy, done, info = env.step(cmd)
        if info["unhealthy"] or done.any() or not np.isfinite(legacy).all():
            raise RuntimeError(overnight.rejected_step(seed, tick, legacy, done, info))
        # Read fresh magazine IDs before observe() commits the team's seen set.
        side_reward = (side_credit.observe(env.slots,seen,overnight.GAMMA,final=step+1==steps)
                       if side_credit is not None else None)
        reward = observe(step+1)
        if explore:
            if progress_signal is not None:
                reward -= progress_signal.cost(sample.mask[:,0].numpy(), [d.phase for d in drivers],
                                               [len(s.controller.magazine) for s in env.slots])
            if side_reward is not None:
                reward += side_reward
            if trial:
                reward -= pressure
            if shaped:
                current_load = [len(s.controller.magazine) for s in env.slots]
                reward += pickup_potential(last_load, current_load, plan["pickup_weight"],
                                           final=step+1 == steps)
                last_load = current_load
            coord.rows.append((sample, reward, 1))
        if step % 10 == 9 or step+1 == steps:
            goals = score(env.slots)
            if trial:
                metrics.scores(step+1, sum(goals))
            status = dict(**initial, elapsed_s=(step+1)/10, wall_s=round(time.perf_counter()-start, 2),
                          clock_s=(tick+1)/10, first_exit_s=first, xy=(obs["proprio"][:,:2]*8).tolist(),
                          load=[len(s.controller.magazine) for s in env.slots],
                          phases=[d.phase for d in drivers], verified=goals, team_score=sum(goals),
                          recovering=override.tolist(), recovery_ticks=recovery_ticks.tolist(),
                          sensor=int(env.slots[0].router.scored["blue"]),
                          raw_passes=[int(s.ferry_fires) for s in env.slots],
                          transfer=tracker.report(), parity=env.slots[0].stage_d_first_inactive)
            if radio is not None:
                status.update(all_transfers=transfers.report(),radio=radio.report())
            if opening:
                status.update(physical_s=(tick+1+pause)/10, teleop_score=sum(goals)-initial["auto_score"])
            if crossing is not None:
                status.update(crossing=crossing.report())
            if trench is not None:
                status.update(trench_escape_s=trench_ticks/10)
            if post is not None:
                status.update(post_clearance=post.report())
            if slide is not None:
                status.update(slide_guard=slide.report())
            if queue is not None:
                status.update(ramp_queue=queue.report())
            if return_traffic is not None:
                status.update(return_traffic=return_traffic.report())
            if clear_exit is not None:
                status.update(exit_clearance=clear_exit.report())
            if retry:
                status.update(throat_pulses=[s.controller.throat_pulses for s in env.slots])
            if spacing is not None:
                status.update(spacing=spacing.report())
            if egress is not None:
                status.update(egress=egress.report())
            if motion is not None:
                status.update(motion=motion.report())
            if priority:
                status["exit_priority"] = priority.report()
            if departure:
                status["ramp_departure"] = departure.report()
            if return_retry:
                status["return_unstick"] = return_retry.report()
            if approach:
                status["approach_space"] = approach.report()
            if late:
                status["late_pickup"] = late.report()
            if push:
                status.update(motion_stage=push.report())
            if hub_release:
                status.update(hub_release=hub_release.report())
            if rapid_lip:
                status.update(far_lip=lip.report())
            if crest:
                status["exit_crest_releases"] = sum(
                    e.get("reason")=="exit_crest_withdraw" for d in drivers for e in d.events)
            if loaded_turn:
                status["loaded_turn_releases"] = sum(
                    e.get("reason")=="exit_loaded_turn" for d in drivers for e in d.events)
            if night:
                status.update(far_lip=lip.report() if lip else {}, circle=curve.report() if curve else {},
                              straight=speed_trial.report() if speed_trial else {})
            if night or late:
                status["late_home"] = sum(e.get("kind")=="late_home" and bool(e["accepted"])
                                          for d in drivers for e in d.events)
            if pickup is not None:
                status.update(pickup=pickup.report())
            if progress_signal is not None:
                status["motion_feedback"] = progress_signal.report()
                status["roof_brake"] = lip.report()
                status["home_brakes"] = sum(e.get("kind") == "trench_brake" for d in drivers for e in d.events)
            if wall_sweep:
                status["wall_sweep"] = wall_sweep.report()
            if side_credit is not None:
                status["pickup"].update(side_credit.report())
            overnight.write_json(args.out/"progress.json", status)
            print("TEAM_TICK", index, step+1, status["phases"], status["load"], goals,
                  status["raw_passes"], flush=True)
    if capture is not None:
        capture.save(steps+pause,drivers,obs["proprio"])
    if opening:
        actor_ticks = sum(row[2] for row in coord.rows)
        if actor_ticks != (steps-begin if explore else 0):
            raise RuntimeError("Incorrect PPO time span after AUTO")
        status["ppo_ticks"] = actor_ticks
    status["decisions"] = coord.decisions
    if trial:
        status["tempo_metrics"] = metrics.report(status["team_score"])
        if crossing is not None:
            status["tempo_metrics"].update(crossing.report())
        if spacing is not None:
            status["tempo_metrics"].update(spacing.report())
    from frc_rebuilt.rl.stage_d import blue_hub_eligible
    status["closed_low_load_s"] = [
        sum(row[1]=="shoot" and 0<row[4]<=5 and not blue_hub_eligible(row[0]/10,status["parity"])
            for row in d.path)/10 for d in drivers]
    overnight.write_json(args.out/f"{index:04}_paths.json",
                         [dict(path=d.path, events=d.events, motion=d.motion) for d in drivers])
    return status, coord.rows

def run(args, env, progress):
    import torch
    from frc_rebuilt.competition_robot import KEYBOARD_TRANSLATION_SCALE
    from scripts.rl import train_recovery, unified_trial, match_diagnostic
    from frc_rebuilt.rl.team_ppo import TeamPolicy, update
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    collector, navigator, origin = train_recovery.load_drivers(args)
    collector.to("cuda")
    ck = torch.load(args.source, map_location="cpu", weights_only=True)
    if any(ck["origin"][k] != origin[k] for k in ("contract", "steps", "return_update")):
        raise ValueError("Mismatched frozen checkpoint dependencies")
    solo = unified_trial.inference(ck["policy"])
    frozen = match_diagnostic.actor_for(solo, False, bool(ck["history"][-1].get("turn_recovery")))
    frozen.sweep_exit = bool(ck["history"][-1].get("sweep_exit"))
    team = TeamPolicy(play.WIDTH)
    opt = torch.optim.Adam(team.parameters(), lr=.0003)
    latest = args.out/"latest_team.pt"
    start = 0
    previous = {}
    if latest.exists():
        previous = torch.load(latest, map_location="cpu", weights_only=True)
        args.weight_edit = previous.get("evaluation_only")
        if args.weight_edit and (not getattr(args, "rollout_only", False)
                                 or getattr(args,"evaluation_seed",None) is None):
            raise ValueError("An edited checkpoint requires an isolated frozen comparison")
        if previous["contract"] != args.contract:
            raise ValueError("Mismatched team run")
        team.load_state_dict(previous["policy"], strict=True)
        opt.load_state_dict(previous["optimizer"])
        start = previous["next"]
    elif getattr(args,"init_from",None):
        # Only a new run can inherit weights. All its later restarts must
        # use its own versioned contract and optimizer state.
        previous = torch.load(args.init_from,map_location="cpu",weights_only=True)
        if previous.get("evaluation_only"):
            raise ValueError("Evaluation-only weights cannot seed training")
        base = {k:v for k,v in args.contract.items() if k not in ("receive_v2","parent_sha256")}
        if previous["contract"] != base or previous["next"] >= args.episodes:
            raise ValueError("Incompatible team seed checkpoint or empty continuation")
        team.load_state_dict(previous["policy"], strict=True)
        opt.load_state_dict(previous["optimizer"])
        start = previous["next"]
    from scripts.rl import team_joint
    args.joint = team_joint.plan_for(args.out, start, latest, previous.get("result", {}),
                                    args.episodes, getattr(args, "rollout_only", False))
    args.hopper_record = hopper_record(args.hopper, args.contact_contract, start,
                                       previous.get("result", {}), solo)
    args.hopper_record.update(apply_sender(args.sender, args.contact_contract, start,
                                           previous.get("result", {}), env))
    plan = collection_plan(args.out, args.contact_contract, start, previous.get("result", {}), solo)
    if plan:
        args.hopper_record.update(collection_plan=plan, fullness_capacity=float(solo.fullness.capacity))
    if args.check_recovery:
        from scripts.rl.check_team_recovery import validate
        validate(env, args.out, progress)
    for index in range(start, args.episodes):
        if (args.out/"STOP").exists():
            return
        if getattr(args,"finish_at",None) and time.time()>=args.finish_at:
            overnight.write_json(args.out/"complete.json", dict(episodes=index,reason="deadline"))
            return
        args.tempo = team_tempo.profile_for(args.out, index)
        args.layout_plan = layout_plan(args.out, index)
        args.opening = team_opening.profile_for(args.out, index)
        if index >= 3 and (index != start or latest.is_file()):
            preceding = json.loads((args.out/f"{index-1:04}_result.json").read_bytes())
            if preceding.get("layout_plan") != args.layout_plan:
                old = preceding.get("layout_plan")
                if (not args.layout_plan or args.layout_plan["first_index"] != index
                        or (old and not (old.get("version")==1 and args.layout_plan.get("version")==2))):
                    raise ValueError("Unexpected team layout profile change")
            if preceding.get("opening") != args.opening:
                if not team_opening.transition_allowed(preceding.get("opening"), args.opening, index):
                    raise ValueError("Unexpected team opening profile change")
        if args.opening:
            print("TEAM_OPENING_PLAN", index, team_opening.preflight(args.opening), flush=True)
        if index >= 3 and (index-3) % 8 and (index != start or latest.is_file()):
            # A restart may resume mid-block. Never mix calibration settings
            # across the PPO and deterministic rows of one experiment.
            preceding = json.loads((args.out/f"{index-1:04}_result.json").read_bytes())
            from frc_rebuilt.rl import team_push
            team_push.require_same_block(team_push.profile_for(args.out, index), preceding, index,
                                         isolated=getattr(args, "rollout_only", False))
            from frc_rebuilt.rl import hub_stall
            if (not getattr(args, "rollout_only", False) and
                    hub_stall.enabled(args.out, index) != (preceding.get("hub_release_trial")==1)):
                raise ValueError("HUB recovery changed inside a training block")
            from frc_rebuilt.rl.far_lip_guard import rapid_trial
            if (not getattr(args, "rollout_only", False) and
                    rapid_trial(args.out, index) != bool(preceding.get("rapid_lip_trial"))):
                raise ValueError("TRENCH recovery changed inside a training block")
            if preceding.get("tempo") != (args.tempo.record() if args.tempo else None):
                raise ValueError("Team transit profile changed inside a training block")
            if bool(preceding.get("throat_retry")) != bool(args.opening and throat_retry(args.out,index)):
                raise ValueError("Throat retry changed inside a training block")
            if bool(preceding.get("short_volley")) != short_volley(args.out,index,args.opening):
                raise ValueError("Teleop release timer changed inside a training block")
            if bool(preceding.get("launch_clock")) != bool(short_volley(args.out,index,args.opening)
                    and _scheduled_control(args.out,index,"launch_clock")):
                raise ValueError("Launch clock changed inside a training block")
            if bool(preceding.get("ramp_yield")) != bool(args.tempo and args.tempo.keep_crossing
                    and _scheduled_control(args.out,index,"ramp_yield")):
                raise ValueError("Ramp right of way changed inside a training block")
            if bool(preceding.get("queue_switch")) != _scheduled_control(args.out,index,"queue_switch"):
                raise ValueError("Queue switch changed inside a training block")
            if (not getattr(args, "rollout_only", False) and
                    bool(preceding.get("exit_crest_trial")) != bool(
                        preceding.get("ramp_yield") and crest_trial(args.out,index))):
                raise ValueError("Ramp exit trial changed inside a training block")
            if (not getattr(args, "rollout_only", False) and
                    bool(preceding.get("loaded_turn_trial")) != bool(
                        preceding.get("ramp_yield") and loaded_turn_trial(args.out,index))):
                raise ValueError("Loaded turn trial changed inside a training block")
            from frc_rebuilt.rl.ramp_departure import intervention_plan
            if (not getattr(args,"rollout_only",False)
                    and preceding.get("drive_intervention") != intervention_plan(args.out,index)):
                raise ValueError("Driving interventions changed within a training block")
            if bool(preceding.get("corner_brake")) != corner_brake(args.out, index, args.tempo):
                raise ValueError("Trench corner brake changed inside a training block")
        args.continuation = continuation_for(args.out, index, previous.get("result", {}))
        args.checkpoint_choice = None
        if args.continuation:
            # A controlled continuation is never an opportunity to run the
            # old variant ladder or silently replace the policy at a boundary.
            args.night_trial = None
            if not getattr(args, "rollout_only", False):
                for group in opt.param_groups:
                    group["lr"] = args.continuation["lr"]
        elif not getattr(args, "rollout_only", False):
            from frc_rebuilt.rl import team_push
            from frc_rebuilt.rl import night_ladder
            args.night_trial = night_ladder.begin(args,index,team,opt)
            team_push.schedule_stage(args.out, index)
            if index >= 11 and (index-3) % 8 == 0 and latest.is_file():
                from scripts.rl import team_fallback
                team, opt, args.checkpoint_choice = team_fallback.select(args.out, index, team, opt, args.contract)
                if args.checkpoint_choice:
                    print("TEAM_CHECKPOINT_CHOICE", json.dumps(args.checkpoint_choice), flush=True)
        # The optimizer carries the units of the critic moments on restart.
        # Preserve these even when evaluating from an isolated checkpoint copy.
        args.value_fit = configure_value_fit(args, index, team, opt)
        for slot in env.slots:
            slot.controller.keyboard_translation_scale = KEYBOARD_TRANSLATION_SCALE
        status, rows = rollout(args, env, index, team, solo, frozen, collector, navigator, progress)
        if getattr(args, "rollout_only", False):
            print("FROZEN_MATCH", json.dumps(save_frozen_match(args.out, status)), flush=True)
            return
        if rows:
            # Capture the actual actor and its samples before PPO changes any
            # parameter. This is optional and never a training input.
            if (args.out.with_name(args.out.name+"-audit")/"policy_samples").is_dir():
                from scripts.rl import team_policy_trace
                try:
                    team_policy_trace.save(args.out, index, status["seed"], team, rows, overnight.GAMMA)
                except (OSError, RuntimeError) as error:
                    print("TEAM_POLICY_TRACE_UNAVAILABLE", repr(error), flush=True)
            initial = {k: v.clone() for k, v in team.named_parameters()}
            if args.joint:
                status["ppo"] = team_joint.synchronize(args.joint, args.out, team, opt, rows,
                                                       index, status["seed"], overnight.GAMMA)
            else:
                status["ppo"] = update(team, opt, rows, gamma=overnight.GAMMA)
            status["actor_delta"] = sum((p-initial[k]).abs().sum().item()
                                         for k,p in team.named_parameters()
                                         if k.startswith(("steer.", "actor.", "peer.", "options.")))
            if not status["actor_delta"] or not status["ppo"]["samples"]:
                raise RuntimeError("Team actor did not learn")
        payload = dict(contract=args.contract, policy=team.state_dict(), optimizer=opt.state_dict(),
                       next=index+1, result=status)
        overnight.write_json(args.out/f"{index:04}_result.json", status)
        archive = args.out/f"{index:04}_team.pt"
        overnight.atomic(archive, lambda p: torch.save(payload, p))
        overnight.atomic(latest, lambda p: shutil.copyfile(archive, p))
        previous = payload
        print("TEAM_COMPLETE", json.dumps(status), flush=True)
    overnight.write_json(args.out/"complete.json", dict(episodes=args.episodes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--robots", default=3, type=int, choices=(2,3))
    p.add_argument("--episodes", default=19, type=int)
    p.add_argument("--seed", default=9901, type=int)
    p.add_argument("--evaluation-seed", type=int,
                   help="Freeze exploration and use this matched seed in an isolated official trial")
    p.add_argument("--rollout-only", action="store_true",
                   help="Run one scheduled full match on a private checkpoint copy, without PPO or checkpoint writes")
    p.add_argument("--finish-at",type=float,help="Local supervisor deadline in Unix seconds, checked between matches")
    p.add_argument("--receive-v2",action="store_true",help="Use camera-confirmed teammate passes and recycled credit")
    p.add_argument("--init-from",type=Path,help="Prior team checkpoint to seed a separate receive-v2 run")
    p.add_argument("--check-recovery", action="store_true",
                   help="Verify physical escape and scoring on a separate fixture before PPO")
    args = p.parse_args()
    if args.evaluation_seed is not None and (not args.rollout_only or args.evaluation_seed < 0):
        p.error("--evaluation-seed is only for nonnegative, isolated --rollout-only comparisons")
    args.source, args.out = args.source.resolve(), args.out.resolve()
    if args.rollout_only and (not (args.out/"latest_team.pt").is_file()
                              or any((args.out/name).exists() for name in
                                     ("progress.json", "rollout_done.json", "complete.json", "STOP"))):
        p.error("Use an isolated checkpoint copy without prior progress for --rollout-only")
    src = args.source.parent
    if src == args.out or (args.out/"config.json").exists():
        p.error("Give team training its own directory")
    args.out.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((src/"config.json").read_text())
    args.collector, args.navigator = Path(cfg["collector"]), Path(cfg["navigator"])
    args.num_envs = args.robots
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    args.contract = dict(robots=args.robots, seed=args.seed, source=str(args.source),
                         weights=[digest(f) for f in (args.source, args.collector, args.navigator)],
                         width=play.WIDTH)
    info = args.out/"team_config.json"
    if args.receive_v2:
        args.contract["receive_v2"]=True
    if args.init_from:
        if not args.receive_v2 or args.init_from.resolve().parent == args.out:
            p.error("Initialize receive-v2 in a new, separate team directory")
        args.contract["parent_sha256"]=digest(args.init_from)
    if info.exists() and json.loads(info.read_text()) != args.contract:
        p.error("Incompatible team experiment. Use a new output directory")
    args.hopper = stage_hopper(src, args.out, args.episodes)
    args.sender = stage_sender(args.out, args.episodes)
    for name in ("cycle_plan.json", "USE_PHYSX_DISPATCHER"):
        if (src/name).exists():
            shutil.copyfile(src/name, args.out/name)
    overnight.write_json(info, args.contract)
    check_commit(starting=True, assessment_fields=args.robots)
    with match_guards.team_session():
        overnight.simulate(args, run, shared_field=True)


if __name__ == "__main__":
    main()
