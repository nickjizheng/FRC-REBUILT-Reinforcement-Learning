"""Policy interfaces for a single blue alliance. No field object enters the actor."""
import numpy as np

from .pile_observation import pile_observation
from .shift_timing import CHANNELS, window

PHASES = ("exit", "collect", "return", "shoot", "ferry", "home")
OPTIONS = {"ferry": 1, "leave": 2, "home": 3, "seek": 3}
WIDTH = 13 + len(PHASES) + 16 + 2 + 4 + 4 + len(CHANNELS)
PASS_FIELDS = [45 + CHANNELS.index(k) for k in ("sent", "age")]


def left_view(obs):
    """Canonicalize the negative-X collector and its entire recurrent history."""
    p, frames = obs["proprio"].copy(), obs["surround"].copy()
    p[1, [0, 3, 4, 6, 15, 17]] *= -1
    frames[1] = obs["surround"][1, ..., ::-1]
    return dict(proprio=p, surround=frames)


def unmirror(cmd):
    result = cmd.copy()
    result[[0, 2]] *= -1
    return result


def observations(obs, drivers, tick, parity, *, radio=None):
    state = np.zeros((len(drivers), WIDTH), np.float32)
    p = obs["proprio"]
    state[:, :13] = p[:, :13]
    state[:, 8] /= 8  # measured hopper count / 64
    for i, d in enumerate(drivers):
        resumed = getattr(getattr(d, "shift", None), "after_pause", False)
        wait, span = window(tick, parity, after_pause=resumed)
        state[i, 13 + PHASES.index(d.phase)] = 1.
        shape = pile_observation(obs["surround"][i])[:, 0]
        state[i, 19:35] = shape / (shape + 5.)
        state[i, 35:37] = min(wait/25, 1.), min(span/30, 1.)
        if radio is not None:
            state[i, PASS_FIELDS] = radio.recent(i, tick)
        # Short radio message. Position is already pooled inside TeamPolicy.
        peers = [j for j in range(len(drivers)) if i != j]
        state[i, 37:41] = (max(p[j, 8]/8 for j in peers),
                            sum(p[j, 1]*8 < -4.24 for j in peers)/2,
                            sum(drivers[j].phase == "return" for j in peers)/2,
                            sum(drivers[j].phase == "ferry" for j in peers)/2)
    return state


def refresh_phases(state, drivers):
    """Refresh drive inputs only, after all options saw the same original state."""
    state[:,13:13+len(PHASES)] = 0.
    for i, d in enumerate(drivers):
        state[i,13+PHASES.index(d.phase)] = 1.
    for col, name in [(39,"return"),(40,"ferry")]:
        flags = state[:,13+PHASES.index(name)]
        state[:,col] = (flags.sum() - flags)/2.


def announce_passes(drivers, tick):
    """Broadcast muzzle count and commanded aim once, after all actions.

    Never share a measured landing or an omniscient target. An announcement
    is only a cue for the receiver's existing camera-based sweep decision.
    """
    broadcasts = [(i, d.shift.bank) for i, d in enumerate(drivers)
                  if d.shift.bank and d.shift.bank[2] == tick]
    for i, d in enumerate(drivers):
        if any(j == i for j, _ in broadcasts):
            continue
        if broadcasts:
            d.shift.bank = max((bank for _, bank in broadcasts), key=lambda x: x[1])


class Coordination:
    """One policy for all robots, operating on the same pre-action snapshot."""

    def __init__(self, team, solo, size, explore, *, radio=None):
        self.team, self.solo, self.size, self.explore = team, solo, size, explore
        self.radio = radio
        self.window_clock = None
        self.cycle_budget = False
        self.close_margin = False
        self.adaptive_cycle = False
        self.return_traffic = False
        self.timing_enabled = False
        self.blocked_motion = None
        self.rows = []
        self.decisions = {}

    def choose_exit(self, i, prior, benefit, busy):
        """Use the shared binary option head in a distinct exit context.

        Existing home and seek choices use a single context bit each. Both
        bits together identify this new offer without resizing the checkpoint.
        The logged prior and mask enter the normal long-horizon PPO update.
        """
        return self._route_option("trench", i, prior, 43, (benefit/2.,float(busy)))

    def choose_return(self, i, side, cost):
        """Offer a short lane change. A long lateral move lowers its prior."""
        return self._route_option("return_side", i, 1.65-.55*cost, 42, (side,cost/2.))

    def _route_option(self, name, i, prior, first, features):
        state = self.state.copy()
        state[i,first:first+2] = 1.
        state[i,45:47] = features
        logits = np.zeros((self.size,3),np.float32)
        logits[i,2] = prior
        mask = np.zeros((self.size,4),bool)
        mask[i,3] = True
        sample = self.team.act(state,mask=mask,prior_logits=logits,explore=self.explore)
        chosen = bool(sample.receive[i])
        greedy = bool(sample.option_logits[i,2] > 0)
        counts = self.decisions.setdefault(name,dict(offered=0,prior_yes=0,team_yes=0,
            changed=0,executed_yes=0,sampled_change=0))
        counts["offered"] += 1
        counts["prior_yes"] += int(prior>0)
        counts["team_yes"] += int(greedy)
        counts["changed"] += int(greedy != (prior>0))
        counts["executed_yes"] += int(chosen)
        counts["sampled_change"] += int(chosen != greedy)
        if self.explore:
            self.rows.append((sample,np.zeros(self.size,np.float32),0))
        return chosen

    def wrap(self, frozen, i):
        def actor(x, kind, *, surround=None):
            action, sample = frozen(x, kind, surround=surround)
            if kind not in OPTIONS:
                return action, sample
            head = OPTIONS[kind]
            mask = np.zeros((self.size, 4), bool)
            mask[i, head] = True
            logits = np.zeros((self.size, 3), np.float32)
            dist, _ = self.solo.distribution(sample.state, kind)
            # Preserve the solo greedy choice, but permit both actions during
            # rollout even when the solo pass or sweep prior was saturated.
            bound = 6. if kind == "leave" else 1.5
            logits[i, head-1] = np.clip(dist.logits.item(), -bound, bound)
            solo_yes = bool(logits[i,head-1] > 0)
            adjustment = 0.
            timing_delta = 0.
            cycle_tag = None
            if self.window_clock is not None:
                from .team_windows import option_prior
                raw = float(logits[i,head-1])
                logits[i,head-1] = option_prior(raw,kind,self.state,i,x[96:],*self.window_clock)
                if self.cycle_budget:
                    from .team_windows import sweep_adjustment
                    adjustment = sweep_adjustment(kind, x[96:], *self.window_clock)
                    logits[i,head-1] += adjustment
                if self.close_margin and kind == "leave":
                    before = float(logits[i,head-1])
                    logits[i,head-1] = option_prior(raw,kind,self.state,i,x[96:],*self.window_clock,
                                                    close_margin=True)
                    adjustment = float(logits[i,head-1])-before
                if self.adaptive_cycle:
                    from .team_windows import cycle_prior
                    before = float(logits[i,head-1])
                    logits[i,head-1] = cycle_prior(before,kind,self.state,i,x[96:],*self.window_clock,
                                                   traffic_budget=self.return_traffic)
                    after = float(logits[i,head-1])
                    if after != before:
                        if kind=="leave":
                            cycle_tag = "earlier" if after>before else "extend"
                        else:
                            cycle_tag = "local" if after>before else "away"
                if self.timing_enabled:
                    from .team_windows import trip_adjustment
                    timing_delta = trip_adjustment(kind, self.state, i, x[96:], *self.window_clock)
                    logits[i, head-1] += timing_delta
            relay_delta = 0.
            if self.window_clock is not None and getattr(self.radio, "strategic", False):
                relay_delta = self.radio.adjustment(kind,self.state,i,x[96:],*self.window_clock)
                logits[i,head-1] += relay_delta
            state = self.state.copy()
            state[i, 41+tuple(OPTIONS).index(kind)] = 1.
            state[i, 45:] = x[96:]
            if self.blocked_motion is not None and kind == "leave":
                # Extend the blocked indicator for this decision only. The
                # intake signal and the original solo prior are preserved.
                blocked = 45 + CHANNELS.index("blocked")
                state[i, blocked] = max(state[i, blocked], self.blocked_motion[i])
            if self.radio is not None and kind == "leave":
                # Only the team residual takes the peer report. Preserve
                # the solo prior and the sender's own ferry volley features.
                state[i, PASS_FIELDS] = self.state[i, PASS_FIELDS]
            choice = self.team.act(state, mask=mask, prior_logits=logits, explore=self.explore)
            # Compare the two greedy actions on exactly the same observation.
            # Logging the existing logits consumes no RNG or extra policy calls.
            selected = int((choice.ferry, choice.leave, choice.receive)[head-1][i])
            greedy = bool(choice.option_logits[i, head-1] > 0)
            prior = bool(logits[i, head-1] > 0)
            counts = self.decisions.setdefault(kind,dict(offered=0,prior_yes=0,team_yes=0,
                                                        changed=0,executed_yes=0,sampled_change=0))
            counts["offered"] += 1
            counts["prior_yes"] += int(prior)
            counts["team_yes"] += int(greedy)
            counts["changed"] += int(greedy != prior)
            counts["executed_yes"] += selected
            counts["sampled_change"] += int(selected != greedy)
            if timing_delta:
                counts["timing_offers"] = counts.get("timing_offers", 0) + 1
                counts["timing_yes"] = counts.get("timing_yes", 0) + selected
                counts["timing_logit_sum"] = counts.get("timing_logit_sum", 0.) + float(timing_delta)
            if relay_delta:
                tag = "matched" if relay_delta>0 else "discounted"
                counts[tag+"_offers"] = counts.get(tag+"_offers",0)+1
                counts[tag+"_yes"] = counts.get(tag+"_yes",0)+selected
            if adjustment:
                tag = "closing" if kind == "leave" else ("sparse" if adjustment < 0 else "late")
                counts[tag+"_offers"] = counts.get(tag+"_offers", 0) + 1
                counts[tag+"_taken"] = counts.get(tag+"_taken", 0) + selected
            if self.window_clock is not None:
                counts["clock_changes"] = counts.get("clock_changes",0)+int(prior != solo_yes)
                counts["net_vs_solo"] = counts.get("net_vs_solo",0)+int(greedy != solo_yes)
            if cycle_tag:
                counts[cycle_tag+"_offers"] = counts.get(cycle_tag+"_offers",0)+1
                counts[cycle_tag+"_yes"] = counts.get(cycle_tag+"_yes",0)+selected
            if self.explore:
                self.rows.append((choice, np.zeros(self.size, np.float32), 0))
            # Only the new on-policy sample above is used in a gradient.
            return selected, sample
        actor.__dict__.update(vars(frozen))
        if not actor.strategy or not actor.piles:
            raise ValueError("Expected the V5 collector with shift options")
        return actor

    def drive(self, cmd, drivers, *, overridden=None, traffic=None):
        mask = np.zeros((self.size, 4), bool)
        xy = self.state[:, :2] * 8
        for i, d in enumerate(drivers):
            close = any(np.linalg.norm(xy[i]-xy[j]) < 2.2 for j in range(self.size) if j != i)
            if traffic is not None:
                close = close or traffic.closest[i] < 1.55
            # Preserve existing feed, aiming, parking and mechanical interlocks.
            mask[i, 0] = (d.phase in ("exit", "collect") or
                          (d.phase == "return" and close and np.linalg.norm(cmd[i,:2]) > .05))
        if overridden is not None:
            # Physical recovery is outside the policy. Never let exploration
            # undo a clearance maneuver or treat it as a learned drive action.
            mask[overridden, 0] = False
        drive_state = self.state if traffic is None else traffic.drive_state(self.state)
        choice = self.team.act(drive_state, cmd[:, :3], mask=mask, explore=self.explore)
        cmd[:, :3] = choice.drive
        return choice
