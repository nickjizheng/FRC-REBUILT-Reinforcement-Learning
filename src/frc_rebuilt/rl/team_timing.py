"""10 Hz active match clock and continuous physical recording time."""
from __future__ import annotations

import math

from frc_rebuilt.rl import stage_d
from frc_rebuilt.rules import AUTO_DURATION_S, MATCH_DURATION_S, SCORING_ASSESSMENT_GRACE_S


HZ = 10
AUTO_TICKS = int(AUTO_DURATION_S * HZ)
PAUSE_TICKS = int(SCORING_ASSESSMENT_GRACE_S * HZ)
MATCH_FRAMES = int(MATCH_DURATION_S * HZ)


def frame_count(pause_ticks):
    # The existing training horizon is 1,599 actions + one terminal sample.
    if type(pause_ticks) is not int or pause_ticks not in (0, PAUSE_TICKS):
        raise ValueError("Expected zero or 30 disabled ticks")
    return MATCH_FRAMES + pause_ticks


def active_tick(frame, pause_ticks):
    return frame - min(pause_ticks, max(0, frame - AUTO_TICKS))


def resume_clock(env, obs):
    """After live disabled physics, return to the 20 s match-clock boundary.

    This is a one-time timebase conversion. Keep positions, velocities, the
    HUB and custody ledgers, controller state and all remaining delays intact.
    The alliance has a single shared router, so rebase its queue only once.
    """
    first = env.slots[0]
    router = first.router
    grace_end = stage_d.AUTO_RESULT_DECISION_S
    if any(not math.isclose(s.clock_s, grace_end, abs_tol=1e-6) or
           s.router is not router or s.stage_d_first_inactive != first.stage_d_first_inactive
           for s in env.slots):
        raise RuntimeError("AUTO grace end requires synchronized physical clocks and HUB state")
    parity = first.stage_d_first_inactive
    # A 30 Hz floating-point clock can land just short of the decision.
    if parity is None:
        parity = stage_d.decide_first_inactive(
            env.cfg.stage_d_first_inactive, blue_auto_fuel=int(router.scored["blue"]),
            episode_seed=first.stage_d_episode_seed,
            synthetic_red_auto=env.cfg.stage_d_synthetic_red_auto)
    if parity not in ("blue", "red") or router.match_first_inactive not in (None, parity):
        raise RuntimeError("Conflicting HUB shift at AUTO handoff")
    delay = float(SCORING_ASSESSMENT_GRACE_S)
    router.match_first_inactive = parity
    router.pending = {ball: (due-delay, side, chute, seconds)
                      for ball, (due, side, chute, seconds) in router.pending.items()}
    router.exit_free_at = {key: due-delay for key, due in router.exit_free_at.items()}
    for slot in env.slots:
        slot.stage_d_first_inactive = parity
        slot.clock_s = float(AUTO_DURATION_S)
        c = slot.controller
        c.last_shot_time -= delay
        c.state_machine.last_feed_time -= delay
        c.state_machine.feed_times[:] = [t-delay for t in c.state_machine.feed_times]
        c._ferry_release_until -= delay
        if c._single_started_s is not None:
            c._single_started_s -= delay
    # Patch only the clock-derived observation channels. No second camera
    # pass or pose noise sample at this boundary.
    fraction = AUTO_DURATION_S / float(env.cfg.episode_len_s)
    obs["proprio"][:, 7] = fraction
    obs["proprio"][:, 12] = stage_d.blue_hub_obs(AUTO_DURATION_S, parity)
    obs["proprio"][:, -1] = 1. - fraction
    if obs.get("privileged") is not None:
        obs["privileged"][:, -1] = fraction
