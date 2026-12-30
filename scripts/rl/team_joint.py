"""Opt-in multi-field three-robot study. No behavior changes to single-field training."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def plan_for(out, start, latest, previous, episodes, rollout_only=False):
    marker = Path(out)/'team_joint.json'
    if not marker.exists():
        if 'joint' in previous:
            raise ValueError('Missing joint training profile')
        return None
    plan = json.loads(marker.read_bytes())
    if (rollout_only or not isinstance(plan, dict) or set(plan) != {
            'version','rank','fields','first','stop','seed_offset','parent','variant'}
            or any(type(plan[k]) is not int for k in ('version','rank','fields','first','stop','seed_offset'))
            or plan['version'] != 1 or plan['variant'] not in ('shared','progress')
            or not 2 <= plan['fields'] <= 6 or not 0 <= plan['rank'] < plan['fields']
            or not 0 < plan['seed_offset'] < 10000000
            or not 3 <= plan['first'] <= start < episodes <= plan['stop']
            or plan['stop']-plan['first'] > 100 or previous.get('index') != start-1
            or Path(out).name != 'field'+str(plan['rank'])):
        raise ValueError('Invalid joint training profile')
    if start == plan['first']:
        if 'joint' in previous or hashlib.sha256(latest.read_bytes()).hexdigest() != plan['parent']:
            raise ValueError('Joint training parent mismatch')
    elif previous.get('joint') != plan:
        raise ValueError('Cannot change joint study settings')
    return plan


def field_seed(plan, seed):
    return seed + plan['seed_offset'] + 1000*plan['rank']


def synchronize(plan, out, team, opt, rows, index, seed, gamma):
    from scripts.rl.team_field_exchange import shared_update
    return shared_update(team, opt, rows, directory=Path(out).parent/'exchange',
                         index=index, rank=plan['rank'], size=plan['fields'],
                         seed=seed, gamma=gamma, timeout=900)


class Progress:
    """Measure sustained lack of progress from odometry and the measured hopper only.

    The 2 s window spans 21 consecutive samples. The observation is available
    before taking an action. A small training cost accrues after the action
    only when the drive was under the actor's control and did not gain FUEL.
    """
    def __init__(self, n):
        self.history = [deque(maxlen=21) for _ in range(n)]
        self.tick = None
        self.severity = np.zeros(n, np.float32)
        self.cargo = np.zeros(n, np.float32)
        self.stalled = np.zeros(n, int)
        self.charged = np.zeros(n, np.float64)
        self.pre = []

    def observe(self, tick, state, phases):
        self.severity.fill(0.)
        self.pre = list(phases)
        for i, phase in enumerate(self.pre):
            h = self.history[i]
            x,y = (float(p)*8 for p in state[i,:2])
            held = int(round(float(state[i,8])*64))
            self.cargo[i] = held
            if self.tick != tick-1 or (h and (h[-1][0] != phase or h[-1][3] != held)):
                h.clear()
            if phase not in ('return','collect'):
                h.clear()
                continue
            h.append((phase,x,y,held))
            if len(h) == h.maxlen:
                radius = max(math.hypot(x-a,y-b) for _,a,b,_ in h)
                self.severity[i] = min(1.,max(0.,(.45-radius)/.25))
                self.stalled[i] += int(radius <= .30)
        self.tick = tick
        return self.severity.copy()

    def cost(self, active, phases, held):
        c = np.zeros(len(self.history),np.float32)
        for i,phase in enumerate(phases):
            if active[i] and phase == self.pre[i] and self.cargo[i] == held[i]:
                # One second at full strength is worth 0.25 of a goal.
                c[i] = .025*self.severity[i]
        self.charged += c
        return c

    def report(self):
        return dict(slow_robot_s=(self.stalled/10).tolist(),cost=self.charged.tolist())
