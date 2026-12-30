"""Opt-in TELEOP motion curriculum. Only alters the prior, before the PPO action."""
from __future__ import annotations
import json
import math
import numpy as np
from .volley_release import ReleaseClock


class LaunchClock(ReleaseClock):
    """Use a measured launch to start the six-second AUTO volley budget."""

    def update(self, tick, load, shots, active):
        launched = self.shots is not None and shots > self.shots
        return super().update(tick, load, shots, active and launched)


def profile_for(out, index):
    if index < 3:
        return None
    first = index - (index - 3) % 8
    path = out / f"team_push_{first:04}.json"
    if not path.exists():
        return None
    plan = json.loads(path.read_bytes())
    if (not isinstance(plan, dict) or set(plan) != {"version", "first_index", "stage"}
            or type(plan["stage"]) is not int or plan["stage"] not in (0, 1, 2)
            or type(plan["first_index"]) is not int or plan["first_index"] != first
            or type(plan["version"]) is not int or plan["version"] != 1):
        raise ValueError("Invalid motion stage")
    return plan


def require_same_block(plan, preceding, index, *, isolated=False):
    if not isolated and (index-3)%8 and preceding.get("motion_plan") != plan:
        raise ValueError("Motion stage changed inside a training block")


def _stats(out, first):
    """Use only complete official matches. Six PPO scores and two evaluations stay separate."""
    from statistics import mean, median
    rows = [json.loads((out / f"{i:04}_result.json").read_bytes()) for i in range(first, first+8)]
    plan = rows[0].get("motion_plan")
    for n, row in enumerate(rows):
        if not (row["index"] == first+n and row["explore"] is (n < 6)
                and row["layout"] == "official" and row["physical_s"] == 162.9
                and row["cameras"] == 12 and row["robots"] == 3 and row["fuel"] == 504
                and row["pause_ticks"] == 30 and row["elapsed_s"] == 159.9
                and row["sensor"] == row["team_score"] == sum(row["verified"])
                == row["auto_score"] + row["teleop_score"]
                and len(row["verified"]) == len(row["recovery_ticks"]) == 3
                and not row.get("rollout_only") and row.get("motion_plan") == plan
                and (row["ppo_ticks"] > 0 and row["actor_delta"] > 0 if n < 6 else row["ppo_ticks"] == 0)):
            raise ValueError(f"Unverified match {first+n}")
        if plan and (plan["first_index"] != first or plan["stage"] != row["motion_stage"]["stage"]):
            raise ValueError("Inconsistent motion settings")
    tele = [r["teleop_score"] for r in rows]
    metrics = dict(train=mean(tele[:6]), typical=median(tele[:6]), evaluation=mean(tele[6:]),
                   score=mean(r["team_score"] for r in rows),
                   recovery=mean(sum(r["recovery_ticks"])/10 for r in rows),
                   blocked=mean(r["tempo_metrics"]["close_slow_robot_s"] for r in rows),
                   loaded=max(r.get("motion_stage", {}).get("loaded_exit_robot_s", 0) for r in rows))
    if not all(math.isfinite(v) and v >= 0 for v in metrics.values()):
        raise ValueError("Invalid match metrics")
    return dict(first=first, stage=plan["stage"] if plan else 0,
                **{k: round(v, 2) for k, v in metrics.items()})


def next_stage(current, baseline):
    """Select a drive setting. Do not change policy weights or any game rewards."""
    stage = current["stage"]
    gain = current["train"] - baseline["train"]
    evaluation = current["evaluation"] - baseline["evaluation"]
    score = current["score"] - baseline["score"]
    recovery = current["recovery"] - baseline["recovery"]
    blocked = current["blocked"] - baseline["blocked"]
    if (gain < -20 or evaluation < -35 or score < -20 or recovery > 10
            or blocked > 5 or current["loaded"] > 15):
        return (0 if stage == 2 and baseline.get("stage") == 0 else max(0, stage-1)), "regression"
    if stage == 0:
        # Require a healthy block at the original pace before attempting another increase.
        if min(gain, evaluation, score) >= -5 and recovery <= 4 and blocked <= 2:
            return 1, "recovered"
    if (stage == 1 and gain >= 8 and evaluation >= 0 and score >= 0
            and current["typical"] >= baseline["typical"]-5 and recovery <= 4 and blocked <= 2):
        return 2, "improved"
    return stage, "hold"


def _write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def schedule_stage(out, index):
    """One writer per training directory. Freeze the decision across restarts."""
    if index < 11 or (index-3) % 8:
        return
    schedule = out / "motion_schedule.json"
    path = out / f"team_push_{index:04}.json"
    if path.exists() or not schedule.is_file():
        return
    config = json.loads(schedule.read_bytes())
    start = config["first_index"]
    initial = config.get("initial_stage", 1)
    if (config["version"] != 1 or type(initial) is not int or initial not in (1, 2)
            or type(start) is not int or start < 11
            or (start-3) % 8 or config["role"] not in ("control", "trial")):
        raise ValueError("Invalid motion schedule")
    if index < start:
        return
    detail = {}
    if config["role"] == "control":
        stage, reason = 0, "control"
    elif index == start:
        stage, reason = initial, "probe selection" if initial == 2 else "initial"
    else:
        # Use this learner's last original-speed block as the fixed reference.
        # If stage two was earned in training, use the qualifying stage one block.
        # If selected in preflight, compare directly against the original pace.
        try:
            current = _stats(out, index-8)
            ref = start-8
            if current["stage"] == 2:
                for i in range(index-16, start-1, -8):
                    plan = profile_for(out, i)
                    if plan is not None and plan["stage"] == 1:
                        ref = i
                        break
            baseline = _stats(out, ref)
            if (not 0 <= current["stage"] <= 2 or baseline["stage"] != int(ref != start-8)
                    or (current["stage"] == 2 and ref == start-8 and initial != 2)
                    or "motion_plan" not in json.loads((out / f"{index-1:04}_result.json").read_bytes())):
                raise ValueError("Missing reference stage")
            detail.update(current=current, baseline=baseline)
            stage, reason = next_stage(current, baseline)
        except (OSError, KeyError, TypeError, ValueError) as error:
            stage, reason = 0, "incomplete"
            detail["error"] = str(error)
    plan = dict(version=1, first_index=index, stage=stage)
    decision = dict(**plan, reason=reason, **detail)
    _write_json(out / f"motion_decision_{index:04}.json", decision)
    _write_json(path, plan)
    print("TEAM_MOTION", json.dumps(decision), flush=True)


class Push:
    """Only verified clear paths get higher drive demand. No direct wheel writes."""

    def __init__(self, stage):
        self.stage = stage
        self.peak = (.85, .94, 1.)[stage]
        self.raised = self.bends = self.runups = self.evasive = 0
        self.loaded_exit = 0
        self.total_delta = 0.

    def approach(self, i, p, image, driver, tick, traffic, a, pickup):
        # Stage two picks one visible target. Respect any recent side/patch command.
        if (self.stage != 2 or tick < 300 or pickup is None or pickup.last[i] == tick
                or len(driver.loads) < 6 or len(set(driver.loads[-6:])) != 1):
            return False
        from .team_pickup import recent_pickup, best_patch, _discount
        x, y = traffic.xy[i]
        vx, vy = traffic.velocity[i]
        sn, cs = map(float, p[2:4])
        if vx*cs+vy*sn < -.1 or abs(vy*cs-vx*sn) > .85:
            return False
        _, history = recent_pickup(driver, p, tick)
        peers = [(*xy, *traffic.velocity[j]) for j, xy in enumerate(traffic.xy) if j != i]
        t = best_patch(p, image, peers, history=history, side_pickup=True)
        if (t is None or t.mass < 5 or _discount(t, history) >= .26
                or not .8 < t.distance < 2.85 or abs(t.turn) > 1.15):
            return False
        # A tangent for a straight pass, a limited-curvature arc otherwise.
        k = 2.*math.sin(t.turn)/t.distance
        if abs(k) > 1.65 or (abs(a[2]) > .4 and k*a[2] < 0):
            return False
        speed = min(2.24, math.sqrt(2.55/max(.01, abs(k))))
        omega = speed*k
        heading = math.atan2(sn, cs)
        for dt in (.25, .5, .8):
            sweep = .5*omega*dt
            dist = speed*dt*(math.sin(sweep)/sweep if sweep else 1.)
            u = x + dist*math.cos(heading+sweep)
            v = y + dist*math.sin(heading+sweep)
            if abs(u) > 3.22 or abs(v) > 2.04:
                return False
            for j, xy in enumerate(traffic.xy):
                if i != j and math.dist((u,v), xy+dt*traffic.velocity[j]) < 1.65:
                    return False
        h = heading + .24*omega
        desired = np.array([speed*math.cos(h)/2.25, speed*math.sin(h)/2.25,
                            np.clip(omega/2.91-.12*(p[6]*6-omega), -.78, .78)])
        a[:3] += np.clip(.7*(desired-a[:3]), -.42, .42)
        self.bends += int(abs(t.turn) >= .26)
        self.runups += int(abs(t.turn) < .26)
        return True

    def apply(self, slots, drivers, obs, cmd, tick, traffic, blocked, before, pickup):
        from .team_recovery import _tilt_deg
        for i, (slot, driver) in enumerate(zip(slots, drivers, strict=True)):
            a = cmd[i]
            c = slot.controller
            phase = driver.phase
            self.loaded_exit += int(phase == "exit" and len(c.magazine) >= 24)
            if (not self.stage or blocked[i] or phase not in ("collect","return","exit")
                    or driver.retry or driver.clearance_start is not None or driver.escape_until > tick
                    or slot.dumping or c._feed or max(a[5:]) > .25
                    or traffic.nearest[i] < 2.25 or traffic.closest[i] < 1.85
                    or _tilt_deg(c) > 6.):
                continue
            x,y = traffic.xy[i]
            vx,vy = traffic.velocity[i]
            collect = phase == "collect"
            if collect:
                if (a[3] <= .25 or a[4] <= .25 or driver.shift.blocked or driver.shift.target
                        or abs(y) > 2.05 or abs(x) > 3.2):
                    continue
                guided = self.approach(i, obs["proprio"][i], obs["surround"][i],
                                       driver, tick, traffic, a, pickup)
                # Keep the total steering bias within the learned residual's range.
                a[:3] = before[i] + np.clip(a[:3]-before[i], -.43, .43)
                if guided:
                    continue
            elif (a[3] > .25 or y <= -4.3 or abs(x) > 3.05 or
                  (phase == "exit" and a[1] < .32) or (phase == "return" and a[1] > -.32)):
                continue
            mag = math.hypot(a[0], a[1])
            # Do not turn a decision to stop, reverse or turn tightly into acceleration.
            if (not .34 < mag < .95 or abs(a[2]) > .32 or
                    vx*a[0] + vy*a[1] < -.08):
                continue
            delta = min((.16 if self.stage == 1 else .24), .95-mag)
            proposed = a.copy()
            proposed[:2] *= (mag+delta)/mag
            if traffic.translation(i, phase, proposed, False, self.peak, agile=True) < .78:
                self.evasive += 1
                continue
            if collect:
                if (proposed[0]*obs["proprio"][i,3] + proposed[1]*obs["proprio"][i,2] < .30
                        or abs(x+vx*(.1+abs(vx)/8.)) > 3.19
                        or abs(y+vy*(.1+abs(vy)/8.)) > 2.04):
                    continue
                proposed[:2] = before[i,:2]+np.clip(proposed[:2]-before[i,:2],-.43,.43)
                if math.hypot(*proposed[:2]) <= mag:
                    continue
            self.total_delta += math.hypot(*proposed[:2])-mag
            self.raised += 1
            a[:2] = proposed[:2]

    def report(self):
        return dict(stage=self.stage, peak=self.peak, cruise_robot_s=self.raised/10,
                    mean_extra_request=round(self.total_delta/max(1,self.raised),3),
                    bend_robot_s=self.bends/10, aligned_robot_s=self.runups/10,
                    cruise_veto_robot_s=self.evasive/10, loaded_exit_robot_s=self.loaded_exit/10)
