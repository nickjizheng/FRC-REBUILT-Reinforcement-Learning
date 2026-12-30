"""Soft clock and refill estimates for the three-robot option policy.

The pre-action log odds are stored in each PPO sample. These estimates
do not select an action, change a mask, supply a route or award FUEL.
"""
from __future__ import annotations

from math import exp, log1p

from .shift_timing import CHANNELS, prep_ticks, visible_parity, window
from .stage_d import MATCH_DURATION_S, SCORE_ARRIVAL_MARGIN_S

REVIEW = 12


def _clip(x, low=0., high=1.):
    return min(high,max(low,float(x)))


def _mix(base, value, strength):
    return base + _clip(strength)*(value-base)


def sweep_adjustment(kind, features, tick, parity, after_pause):
    """Extra log odds for an empty robot choosing a home sweep over an exit.

    A neutral trip can use a closed interval for travel and pickup. Only a
    local sweep must fit inside the current opening. The policy retains the
    choice, including when a teammate broadcasts a pass.
    """
    if kind not in ("home", "seek") or visible_parity(tick, parity, after_pause=after_pause) is None:
        return 0.
    f = dict(zip(CHANNELS, map(float, features), strict=True))
    if not f["announced"] or f["load"] > 0:
        return 0.
    wait, span = window(tick, parity, after_pause=after_pause)
    if wait or not span:
        return 0.
    # A sector's visible mass is a camera estimate. A seek may look at a
    # different place from the visible alternative, so never boost a blind look.
    mass = 12 * f["patch"]
    distance = 4 * f["distance"]
    cost = 1.7 + 3.14159 * abs(f["turn"]) / 2.5 + distance / 1.3
    slack = span - cost
    if slack <= 0:
        return 0.
    left = MATCH_DURATION_S - SCORE_ARRIVAL_MARGIN_S - tick / 10
    # Observed side departure ~4.8 s, return to first arrival ~9.5 s.
    # Allow time to actually collect. The ramp is smooth on either side
    # of twenty remaining seconds and does not impose a trip cutoff.
    away = _clip((left - 19.) / 10.)
    sparse = _clip((5. - mass) / 3.)
    if kind == "seek":
        return -.8 * away * sparse
    local = _clip((20. - left) / 6.) * _clip(slack / 2.) * _clip(mass / 2.)
    return 2. * local - 2.4 * away * sparse


def closing_risk(span, ready, load, tick, blocked):
    """Discount marginal partial returns only if another scoring window follows."""
    if (blocked or span <= 0 or load <= 0
            or tick/10+span >= MATCH_DURATION_S-SCORE_ARRIVAL_MARGIN_S-.1):
        return 0.
    # A robot missing the end of a shift can sit with a small load for
    # most of the blackout. Leave time for the drive, aim and volley.
    # Taper off for larger loads, a safe full volley or a pending pass.
    slack = span - ready - load/12.
    return (2.2 * _clip((2.-slack)/2.5) * _clip((49.-load)/12.)
            * _clip((span-1.6)/2.5))


def _return_ready(state, i, eta, traffic_budget):
    """Seconds until feed, counting overlapping approach delays only once."""
    traffic = any(j != i and p[15] > .5 and p[0]*state[i, 0] > 0 and p[1]*8 > -4.6
                  for j, p in enumerate(state))
    far = _clip((state[i, 1]*8-1.)/1.5)
    eta = _clip(eta, 2., 12.)
    if traffic_budget:
        # Late loaded departures measured +4.6 s with another return
        # and +3.1 s near a busy home lane.
        busy = any(j != i and p[0]*state[i, 0] > 0 and -6. < p[1]*8 < -2.
                   and max(p[13], p[15], p[16]) > .5 for j, p in enumerate(state))
        return eta + 1.25 + max(4.5*traffic, 3.*busy, 1.3*far)
    # In 177 recorded returns median ETA error rose from -0.1 s to +2.1 s
    # with another returner on this side.
    return eta + max(2.1*traffic, 1.3*far) + 1.25


def trip_miss_probability(seconds):
    """Probability of no new launch following an exit with this feed budget.

    Fit by scripts/rl/fit_team_timing.py on 1,368 physical exits from 216
    exploratory matches in training-state-1230.zip. Muzzle events exclude
    the previous volley, whose airborne shots can still reach the sensor.
    """
    return 1. / (1. + exp(-11.991435733 + 3.929241942 * log1p(max(0., seconds))))


def trip_adjustment(kind, state, i, features, tick, parity, after_pause):
    """Soft cost of relying on a second trip in the last continuous opening."""
    if kind not in ("home", "leave"):
        return 0.
    first = visible_parity(tick, parity, after_pause=after_pause)
    if first is None:
        return 0.
    wait, span = window(tick, first, after_pause=after_pause)
    left = MATCH_DURATION_S - SCORE_ARRIVAL_MARGIN_S - tick/10
    if wait or not span or span < left-.1:
        return 0.
    f = dict(zip(CHANNELS, map(float, features), strict=True))
    if not f["announced"] or f["blocked"]:
        return 0.
    feed = 64*f["load"]/12.
    if kind == "home":
        # The exit alternative starts now. Only encourage a visible, affordable
        # patch, using the sweep's own settling, travel and launch estimate.
        return (1.5 * trip_miss_probability(span) * _clip(12*f["patch"]/3.)
                * _clip(5*f["sweep_slack"]/2.))

    # Leaving the patch now would buy only the time *after* our own return,
    # aim and volley for a new trip. Never weaken the final return's urgency.
    ready = _return_ready(state, i, 10*f["return"], True)
    spare = span - ready - feed
    productive = max(_clip((max(state[i, 19:35])-.3)/.35), _clip(16*f["gain"]/2.))
    return -1.5 * trip_miss_probability(spare) * productive * _clip((spare-4.5)/5.)


def cycle_prior(base,kind,state,i,features,tick,parity,after_pause,*,traffic_budget=False):
    """Adjust the existing log odds without ruling out either team action.

    Only the visible clock, local pickup evidence and pre-action team poses
    are available. The team residual still runs last, including in evaluation.
    """
    first = visible_parity(tick,parity,after_pause=after_pause)
    if first is None or kind not in ("leave","home","seek"):
        return base
    f = dict(zip(CHANNELS,map(float,features),strict=True))
    if not f["announced"]:
        return base
    wait,span = window(tick,first,after_pause=after_pause)
    left = MATCH_DURATION_S - SCORE_ARRIVAL_MARGIN_S - tick/10
    load = 64*f["load"]
    if kind in ("home","seek"):
        if wait or not span:
            return base  # Closed-window topups have a separate budget.
        mass = 12*f["patch"]
        cost = 1.7 + 3.14159*abs(f["turn"])/2.5 + 4*f["distance"]/1.3
        # The final approach and scoring time also matter on chained sweeps.
        slack = span - cost - load/12.
        if slack <= 0:
            return base
        if left < 20.:
            if kind=="seek" or not load:
                return base  # sweep_adjustment already handles empty hoppers.
            return base + 1.6*_clip((20.-left)/5.)*_clip(mass/3.)*_clip(slack/2.)
        # A small floor patch can cost the whole next neutral trip. Prefer
        # quick dense pickups and taper the penalty as the last trip closes.
        away = _clip((left-20.)/10.)
        if kind=="seek":
            return base - .85*away
        marginal = _clip((2.6-mass/cost)/1.6)
        return base - away*marginal*(1.65 + .9*_clip(load/3.))

    if load<=0:
        return base
    final_open = not wait and span and span>=left-.1
    ready = _return_ready(state, i, 10*f["return"], traffic_budget and final_open)
    if final_open:
        # Reserve the travel, aim and volley before the last safe feed.
        # A useful partial load must not be stranded by a productive intake.
        spare = span - ready - load/12.
        urgency = _clip((4.5-spare)/3.)*_clip((load-2.)/9.)
        return _mix(base,max(base,2.5),urgency)
    if f["blocked"] or load>=55:
        return base
    # Sometimes leaving now buys no earlier shot. Check the window at
    # arrival, including a shift ending during transit. Never encourage a
    # delay when there is still time for a useful partial volley.
    if not wait and (not span or span>ready):
        return base
    spare,_ = window(tick+round(10*ready),first,after_pause=after_pause)
    if spare<=3.:
        return base
    # The 16 camera sector strengths are mass/(mass+5), not FUEL counts.
    visible = _clip((max(state[i,19:35])-.3)/.35)
    productive = max(visible,_clip(16*f["gain"]/2.))
    room = _clip((55.-load)/16.)
    return base - _clip((spare-3.)/4.)*room*(.65+1.6*productive)


def option_prior(base, kind, state, i, features, tick, parity, after_pause, *, close_margin=False):
    """Use only pre-action telemetry, visible FMS timing and hopper observations."""
    first = visible_parity(tick,parity,after_pause=after_pause)
    if first is None or kind not in ("leave","home","seek","ferry"):
        return base
    f = dict(zip(CHANNELS,map(float,features),strict=True))
    if not f["announced"]:
        return base
    wait, span = window(tick,first,after_pause=after_pause)
    eta = _clip(10*f["return"],2.,12.)
    load = max(0.,64*f["load"])
    # The return estimate already adapts to this driver's recent completed
    # trips. Add braking/aim time and a little headway for a busy approach.
    same_side = sum(1 for j,p in enumerate(state) if j!=i and p[15]>.5
                    and p[0]*state[i,0]>0 and p[1]*8 > -4.6)
    ready = eta + 1.25 + .65*same_side

    if kind in ("home","seek"):
        # Use the real camera patch size and motion cost. A short look
        # toward a teammate's announcement is not a confirmed pile.
        cost = 1.7 + 3.14159*abs(f["turn"])/2.5 + 4*f["distance"]/1.3
        mass = 12*f["patch"]
        if wait:
            if kind=="seek":
                return base
            # The sweep itself also checks a 3 s settling reserve.
            return base + _clip((mass-2)/3,-.6,1.2)*_clip((wait-cost-3)/2)
        spare = span-cost-load/12.
        if spare < 0:
            return base - _clip(-spare+1.,0.,3.)
        if kind=="seek":
            return base-.55*_clip((span-16)/6)
        # Avoid chaining long, sparse looks when there is time to run a
        # productive full cycle. Short dense sweeps remain worthwhile.
        return base + _clip((mass-3.)/3.,-.9,1.35) - 1.2*_clip((span-18)/6)*_clip((4-mass)/3)

    if kind=="ferry":
        # At the first offer the feeder may still have to wait through
        # scoring grace. A burst review already has a warm, aligned shooter.
        sent = f["sent"]*64
        delay = 0 if sent else prep_ticks(tick,first,eta,after_pause=after_pause)
        if delay < 0:
            return base
        budget, _ = window(tick+delay,first,after_pause=after_pause)
        burst = min(REVIEW,load)
        # The old feature assumed 6 FUEL/s after a pass. The observed median
        # over 82 refills was 1.3/s. Account for the whole volley so far.
        slack = budget-ready-(0. if sent else 1.6)-burst/14.-(sent+burst)/1.3
        return base + _clip(.32*slack,-3.8,1.15) - 2.*_clip((30-load)/20.)

    # "Leave" ends a pickup and can lead to either a return or a ferry.
    # Briefly soften a saturated solo refusal near an actual deadline.
    # A driver still chooses via its team logits and its own camera state.
    work = load/12.
    urgency = 0.
    risk = 0.
    if wait:
        slack = wait-ready
        if slack > 3.:
            # Stay out with a partial load when the HUB is inactive and
            # there is time to collect. A full hopper can open a pass offer.
            keep = _clip((slack-3)/4)*_clip((48-load)/22)
            offer = _clip((slack-9)/4)*_clip((load-40)/14)
            return _mix(base-2.2*keep, max(base,.45), offer)
        urgency = _clip((3.-slack)/3.)
    else:
        # A just-opened window favors returning with a useful load.
        old_wait,_ = window(max(0,tick-70),first,after_pause=after_pause)
        if 0 < old_wait <= 7.:
            urgency = _clip(old_wait/3)
        available = span-ready-work
        if tick/10+span >= 158.:
            # A last partial load can still beat arriving after time expires.
            rush = _clip((3.-available)/3)
            if rush:
                return _mix(base,max(base,2.5),rush)
        elif 0 < span <= ready:
            # Too late to carry back and score in this opening. Avoid
            # spending several productive seconds waiting at the ferry
            # interlock with a partial load. Preserve time for pre-aim.
            prep = prep_ticks(tick,first,eta,after_pause=after_pause)
            if prep > 16:
                return base - 3.*_clip((prep-16)/24.)*_clip((54.-load)/22.)
        if close_margin and span > ready:
            risk = closing_risk(span,ready,load,tick,f["blocked"])
        if span > ready and available < 2.:
            urgency = max(urgency,_clip((2.-available)/2))
    target = _clip((load-20)/12.,-1.8,1.6)
    gain = _clip(f["gain"]*16/5)
    # While FUEL is flowing, allow another half-second look unless very late.
    weight = urgency * (1.-.25*gain) * _clip((load-4)/18)
    return _mix(base,max(base,target),weight) - risk
