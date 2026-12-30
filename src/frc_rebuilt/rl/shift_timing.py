"""Causal, blue-side observations for a single-robot REBUILT match."""
from functools import lru_cache
from statistics import median

import numpy as np

from . import stage_d

STRATEGY = ("leave", "ferry", "refill", "seek", "home")
# Always appended after the unmodified 32 control and 64 camera channels.
CHANNELS = ("announced", "return", "wait", "arrival_wait", "open", "arrival_open",
            "too_late", "load", "gain", "blocked", "patch", "distance", "turn",
            "remaining", "discounted_time", "sweep_slack", "sent", "age")


@lru_cache(maxsize=3)
def _windows(first):
    """Time to the next safe launch and duration available there, at 10 Hz."""
    end = int(stage_d.MATCH_DURATION_S * 10)
    table = [(0, 0)] * (end + 1)
    for tick in range(end - 1, -1, -1):
        wait, length = table[tick + 1]
        if stage_d.blue_score_window_open(tick / 10, first):
            table[tick] = (0, 1 + (length if wait == 0 else 0))
        elif length:
            table[tick] = (wait + 1, length)
    return table


def visible_parity(tick, first, *, after_pause=False):
    """Reveal the AUTO result only after the physical scoring grace has elapsed.

    A driver that sat through the disabled interval resumes at 20 s of active
    time. Continuous-clock drivers still have to wait until 23 s.
    """
    decision = stage_d.AUTO_DURATION_S if after_pause else stage_d.AUTO_RESULT_DECISION_S
    return first if tick >= decision * 10 else None


def window(tick, first, *, after_pause=False):
    table = _windows(visible_parity(tick, first, after_pause=after_pause))
    wait, length = table[min(max(tick, 0), len(table) - 1)]
    return wait / 10, length / 10


def prep_ticks(tick, first, eta, *, after_pause=False):
    """Ticks to legal ferry feed when carrying would miss this scoring window.

    Negative means no opportunity. Never anticipate an unannounced shift.
    A loaded return still needs time to settle, align and start a volley.
    Use the full assessment grace for the pass interlock, not the earlier
    cutoff for a new HUB shot. The caller rechecks the physical clock.
    """
    if visible_parity(tick, first, after_pause=after_pause) is None:
        return -1
    if not stage_d.blue_hub_eligible(tick/10, first):
        return 0
    lead = min(80, round(10*(eta + 1.6)))
    if not window(tick + lead, first, after_pause=after_pause)[0]:
        return -1
    # Feed can close before ferry permission begins. Include the flight
    # reserve when finding that second boundary, even on the grace edge.
    margin = round(10*stage_d.SCORE_ARRIVAL_MARGIN_S)
    return next((i for i in range(1, lead+margin+1)
                 if not stage_d.blue_hub_eligible((tick+i)/10, first)), -1)


class Timing:
    def __init__(self):
        self.errors = []

    @staticmethod
    def nominal(y):
        # 59 completed, non-stalled returns (<=10 s) in batches 81..88.
        return 6.05 + .38 * y

    def completed(self, y, seconds):
        self.errors.append(float(np.clip(seconds - self.nominal(y), -2., 3.)))

    def estimate(self, y):
        correction = median([0., *self.errors[-4:]])
        return float(np.clip(self.nominal(y) + correction, 2., 12.))

    def observe(self, tick, first, y, load, gain, blocked, target=None, sent=0, age=0,
                *, after_pause=False):
        parity = visible_parity(tick, first, after_pause=after_pause)
        announced = parity is not None
        eta = round(10 * self.estimate(y))
        wait, length = window(tick, parity, after_pause=after_pause)
        later, available = window(tick + eta, parity, after_pause=after_pause)
        left = max(0., stage_d.MATCH_DURATION_S - tick / 10)
        # Allow for a turn, ground approach, braking and feeding what is
        # already on board. The controller may still sample either decision.
        cost = (2.1 + abs(target.turn)/2.5 + target.distance/1.3 + load/14) if target else 0.
        return np.array([
            announced, eta/100, wait/25, later/20,
            min(1., length/12) if not wait else 0.,
            min(1., available/12) if not later else 0.,
            announced and not available, min(1.5, load/64), np.clip(gain/16, -1., 1.),
            bool(blocked), min(1., target.mass/12) if target else 0.,
            target.distance/4 if target else 0., abs(target.turn)/np.pi if target else 0.,
            min(1., left/20), 1.-.9985**(10*left),
            np.clip((length-cost)/5., -1., 1.) if target and not wait else 0.,
            min(1., sent/64), min(1., age/500),
        ], dtype=np.float32)
