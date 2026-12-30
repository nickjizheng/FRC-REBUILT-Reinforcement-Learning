"""Visual reconstruction for 10 Hz Stage D logs. Never used by the environment.

The trace records count changes, not ball IDs, poses or the shooter lane.
Preserve those measured event times. Infer paths and identities for display only.
"""

import numpy as np


_R = .075
_HUB = np.array([0., -3.6449])
_SENSOR = 1.4336
_LANES = np.array([-.234, -.078, .078, .234])
_CHUTES = np.array([-.40132, -.13373, .13373, .40132])


def _match_shots(release, goal):
    """Monotone minimum flight-time error pairing, skipping uncredited shots."""
    n, m = len(release), len(goal)
    if m > n:
        raise ValueError("More goals than releases")
    cost = np.full((n + 1, m + 1), np.inf)
    cost[:, 0] = 0.
    for i, start in enumerate(release):
        duration = goal - start
        penalty = np.where(duration > 0, (duration - 11.5) ** 2, np.inf)
        cost[i + 1, 1:] = np.minimum(cost[i, 1:], cost[i, :-1] + penalty)
    if not np.isfinite(cost[n, m]):
        raise ValueError("Unable to match goal timestamps to earlier shots")
    paired = np.full(n, -1, dtype=int)
    for i in reversed(range(n)):
        if m and cost[i + 1, m] < cost[i, m]:
            m -= 1
            paired[i] = goal[m]
    return paired


def _shot(start, goal, source, lane, chutes, rng):
    """Ballistic flight to the throat, then route through the neutral-side exits."""
    hit = goal >= 0
    steps = goal - start if hit else 12
    # Slight sub-tick jitter separates coincident launches in the same lane.
    offset = rng.uniform(0., .45)
    u = (np.arange(steps + 1) + offset) / (steps + offset)
    target = np.array([*_HUB, _SENSOR - .01])
    if hit:
        target[:2] += [_LANES[lane] * .62, rng.uniform(-.09, .09)]
    else:
        target[0] = np.copysign(.83, source[0])
    path = source + u[:, None] * (target - source)
    path[:, 2] += 4.905 * ((steps + offset) / 10) ** 2 * u * (1 - u)
    if hit:
        # Chute spacing and outlet velocities follow the hub router in isaac_scene.
        ready = goal + round(10 * rng.triangular(0., .96, 3.))
        exit_tick = max(ready, int(chutes[lane]), goal + 4)
        chutes[lane] = exit_tick + rng.integers(2, 5)
        outlet = np.array([_CHUTES[lane], -2.953, .87])
        # The ball falls into the opaque plenum before the router queues it.
        plenum = np.array([outlet[0], -3.46, .72])
        routing = np.vstack((np.linspace(target, plenum, 3)[1:],
                             np.linspace(plenum, outlet, exit_tick - goal - 1)[1:]))
        path = np.vstack((path, routing))
        v = rng.uniform([-.16, .84, -.14], [.16, 1.16, -.035])
    else:
        v = (path[-1] - path[-2]) * 10
        v[0] = np.copysign(.6, source[0])
    # Resolve the first floor contact and a small decaying bounce analytically.
    for restitution in (.31, .0):
        p = path[-1]
        duration = (v[2] + np.sqrt(v[2] ** 2 + 19.62 * (p[2] - _R))) / 9.81
        t = np.arange(1, max(1, round(duration * 10)) + 1)[:, None] * .1
        drop = p + t * v
        drop[:, 2] -= 4.905 * t[:, 0] ** 2
        drop[-1, 2] = _R
        path = np.vstack((path, drop))
        v[2] = restitution * (9.81 * duration - v[2])
        v[:2] *= .92
    return path, v[:2]


def _loose(pos, vel, ids, center, rotation):
    """Lightweight floor motion. Resolve moving contacts and oriented bumpers."""
    p, v = pos[ids, :2].copy(), vel[ids].copy()
    p += .1 * v
    v *= .964
    moving = np.flatnonzero(np.sum(v * v, axis=1) > .0009)
    if moving.size:
        dx = p[moving, None, 0] - p[:, 0]
        dy = p[moving, None, 1] - p[:, 1]
        d2 = dx * dx + dy * dy
        a, b = np.nonzero((d2 < (2 * _R) ** 2) & (d2 > 1.e-10))
        i = moving[a]
        if len(i):
            # Each pair should exchange momentum once.
            keep = (i < b) | ~np.isin(b, moving)
            i, b = i[keep], b[keep]
            d = np.sqrt(d2[a[keep], b])[:, None]
            normal = (p[i] - p[b]) / d
            separation = .5 * (2 * _R - d) * normal
            impulse = -.56 * np.minimum(0., np.sum((v[i] - v[b]) * normal, axis=1))[:, None] * normal
            np.add.at(p, i, separation)
            np.add.at(p, b, -separation)
            np.add.at(v, i, impulse)
            np.add.at(v, b, -impulse)
    # Include deployed rollers on the +X side and rear bumper at -.572.
    local = (p - center) @ rotation.T
    local[:, 0] += .06
    extent = np.array([.515, .43]) + _R
    overlap = extent - np.abs(local)
    inside = np.flatnonzero(np.min(overlap, axis=1) > 0)
    if len(inside):
        axis = overlap[inside].argmin(axis=1)
        normal = rotation[axis] * np.sign(local[inside, axis, None])
        distance = overlap[inside, axis, None]
        p[inside] += distance * normal
        along = np.sum(v[inside] * normal, axis=1, keepdims=True)
        v[inside] += np.maximum(0., np.minimum(2., 6 * distance) - along) * normal
    bounds = np.array([3.95, 8.16])
    v[np.abs(p) > bounds] *= -.45
    # Keep ground FUEL out of the two hubs and on top of the 15° bumps.
    near = (np.abs(p[:, 0]) < .67) & (np.abs(np.abs(p[:, 1]) - 3.6449) < .69)
    if near.any():
        side = np.sign(p[near, 1])
        p[near, 1] = side * (3.6449 + np.copysign(.69, np.abs(p[near, 1]) - 3.6449))
        v[near, 1] *= -.45
    pos[ids, :2] = np.clip(p, -bounds, bounds)
    bump = .16543 - .26795 * np.abs(np.abs(p[:, 1]) - 3.6449)
    pos[ids, 2] = _R + np.where((np.abs(p[:, 0]) >= .60) & (np.abs(p[:, 0]) <= 2.45),
                                 np.maximum(bump, 0.), 0.)
    vel[ids] = v


def reset_layout(home, trace, slot):
    """Reproduce the overnight worker's alternating trench resets up to slot."""
    if trace["episodes"][slot]["layout"] == "official":
        return home
    from frc_rebuilt.rl.fuel_layout import collection_layout
    from frc_rebuilt.rl.vec_env import _neutral_floor_ids
    positions = np.array(home, copy=True)
    ids = _neutral_floor_ids(positions)
    ids = ids[(ids < 408) | (ids >= 416)]
    if len(home) != 504 or len(ids) != 400:
        raise ValueError("Randomized replay requires the full trench template")
    rng = np.random.default_rng([trace["summary"]["seed"], 2])
    for i in range(slot+1):
        if trace["episodes"][i]["layout"] != ("random" if i % 2 else "official"):
            raise ValueError("Expected alternating overnight fields")
        if i % 2:
            x, y = trace["paths"][i][0][2:4]
            positions[ids] = collection_layout(len(ids), x, y, rng)
        rng.integers(0, 2**31 - 1)  # Each preceding field draws a router seed.
    return positions


def fuel_poses(rows, robot, home):
    """Return (ticks, FUEL, xyz) in world metres, aligned to the input samples."""
    robot = np.asarray(robot, dtype=float)
    pos = np.array(home, dtype=float, copy=True)
    count = len(rows)
    rng = np.random.default_rng(39)
    load, shots, goals = np.array([r[4:7] for r in rows], dtype=int).T
    launched = np.diff(shots, prepend=0)
    picked = np.diff(load, prepend=load[0]) + launched
    ticks = np.arange(count)
    paired = _match_shots(np.repeat(ticks, launched), np.repeat(ticks, np.diff(goals, prepend=0)))
    # Some FUEL first enters the counted volume as the robot unloads while
    # parked. Place it at the intake on the preceding return, outside storage.
    reserve = np.zeros(count, dtype=int)
    parked = np.array([row[1] == 'shoot' for row in rows])
    for t in np.flatnonzero(parked & (picked > 0)):
        prior = np.flatnonzero(~parked[:t] & (picked[:t] > 0))
        if prior.size:
            reserve[prior[-1]] += picked[t]
    # Chassis-local axes in world coordinates. Positive pitch raises the nose.
    c, s = np.cos(robot[:, 3]), np.sin(robot[:, 3])
    cp, sp = np.cos(robot[:, 4]), np.sin(robot[:, 4])
    basis = np.array([[c*cp, s*cp, sp], [-s, c, 0*s], [-c*sp, -s*sp, cp]]).transpose(2, 0, 1)
    flat = np.array([[c, s], [-s, c]]).transpose(2, 0, 1)
    mouths = robot[:, :3] + np.array([.53, 0., _R]) @ basis
    # Stage D preload occupies neutral FUEL slots 408..415. First two rows use
    # competition_robot.FEEDER_READY_LOCAL. The remaining rows follow the bed.
    held = list(range(408, 408 + load[0]))
    pending = []
    entered = np.full(len(pos), -5, dtype=int)
    ranks = np.arange(max(load.max(), 1))
    layer, column = np.divmod(np.maximum(ranks // 4 - 1, 0), 4)
    x = np.where(ranks < 4, -.2623, -.080 + .152 * column)
    z = np.where(ranks < 4, .2266, .270 + .030 * column + .150 * layer)
    vel = np.zeros((len(pos), 2))
    available = np.zeros(len(pos), dtype=int)
    available[pos[:, 2] > .2] = count  # FUEL stored in the human player stations
    available[held] = count
    out = np.broadcast_to(pos, (count, *pos.shape)).astype(np.float32)
    chutes = np.zeros(4, dtype=int)
    serial = 0
    for t in ticks:
        center = robot[t, :3]
        ids = np.flatnonzero(available <= t)
        if t:
            _loose(pos, vel, ids, center[:2], flat[t])
        out[t, ids] = pos[ids]
        for _ in range(launched[t]):
            ball = held.pop(0)
            lane = serial % 4
            source = center + np.array([-.33647, _LANES[lane], .55051]) @ basis[t]
            path, vel[ball] = _shot(t, paired[serial], source, lane, chutes, rng)
            available[ball] = t + len(path)
            out[t:available[ball], ball] = path[:count - t]
            pos[ball] = path[-1]
            serial += 1
        from_roller = min(len(pending), picked[t])
        if from_roller:
            entered[pending[:from_roller]] = t
            held.extend(pending[:from_roller])
            del pending[:from_roller]
        new = picked[t] - from_roller
        if new + reserve[t]:
            distance = np.linalg.norm(pos[ids] - mouths[t], axis=1)
            for number, j in enumerate(np.argsort(distance)[:new + reserve[t]]):
                ball = ids[j]
                # Smooth an inferred loose ball's approach to the intake.
                first = max(int(available[ball]), t - min(18, 2 + round(4 * distance[j])))
                u = np.linspace(0., 1., t - first + 1)[:-1, None]
                lane = (serial + len(held) + len(pending)) % 4
                target = mouths[t] + _LANES[lane] * basis[t, 1]
                out[first:t, ball] += u * (target - out[first:t, ball])
                if number < new:
                    entered[ball] = t
                    held.append(ball)
                else:
                    pending.append(ball)
                available[ball] = count
        for k, ball in enumerate(pending):
            lane = (serial + len(held) + k) % 4
            out[t, ball] = center + np.array([.525, _LANES[lane], .23]) @ basis[t]
        if len(held) != load[t]:
            raise ValueError(f"Unsupported storage count transition at tick {t}")
        if held:
            n = len(held)
            slots = np.column_stack((x[:n], _LANES[(ranks[:n] + serial) % 4], z[:n]))
            # Over several samples, lift each pickup from the intake into its row.
            blend = np.clip((t - entered[held] + 1) / 4., 0., 1.)
            slots[:, 0] = .525 + blend * (slots[:, 0] - .525)
            slots[:, 2] = .17 + blend * (slots[:, 2] - .17)
            # Lower the upper rows under the compressed net in trench mode.
            slots[:, 2] = np.minimum(slots[:, 2], .485 + .245 * robot[t, 5])
            out[t, held] = center + slots @ basis[t]
    return out
