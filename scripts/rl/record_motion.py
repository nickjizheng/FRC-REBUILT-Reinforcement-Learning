"""Approximate missing poses in the 10 Hz match log for visual playback only."""

import numpy as np


def _angle(delta):
    """Shortest signed turn, without wrapping the accumulated chassis yaw."""
    return np.arctan2(np.sin(delta), np.cos(delta))


def _headings(phase, x, y, shots, drive):
    north = np.pi / 2
    yaw = np.empty(len(x))
    heading, omega = north, 0.0
    # Controls are held for three 30 Hz controller steps. Shooting overrides
    # the logged drive action, so the zero turn command there isn't a yaw hold.
    max_rate = 2 * np.pi * .75 * .95 * .65
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    bounds = np.r_[0, changes, len(x)]
    for start, stop in zip(bounds, bounds[1:]):
        mode = phase[start]
        if mode == "shoot":
            # The launcher is at the rear. Ease onto the hub before the first
            # release, including periods spent parked waiting for an active hub.
            aim = np.arctan2(y[start:stop] + 3.6449, x[start:stop])
            released = np.flatnonzero(shots[start:stop] > shots[start])
            duration = max(1, min(15, released[0] - 2)) if released.size else 15
            t = np.minimum(np.arange(stop - start) / duration, 1.)
            yaw[start:stop] = heading + _angle(aim - heading) * t**2 * (3 - 2*t)
            heading, omega = yaw[stop - 1], 0.0
            continue

        for i in range(start, stop):
            yaw[i] = heading
            vx, vy, turn = drive[i]
            for _ in range(3):
                omega += np.clip(max_rate * turn - omega, -5 / 30, 5 / 30)
                heading += omega / 30
            # Wheel slip and contacts aren't in this log. Use the direction
            # of the intake sweep as a weak reference only during collection.
            # The swerve drive backs over the bump on return, facing north.
            if mode == "collect" and np.hypot(vx, vy) > .2:
                heading += .12 * _angle(np.arctan2(vy, vx) - heading)
            elif ((mode == "return" and i - start >= 12) or
                  (mode == "exit" and start > 0 and vy > .5)):
                heading += .2 * _angle(north - heading)
    return yaw


def _bump_pose(x, y, yaw):
    # Average left/right wheel contact heights on the mirrored 15 degree
    # ramps. Positive pitch lifts the local +X end of the robot.
    half = .276225
    c, s = np.cos(yaw), np.sin(yaw)

    def contact(front, left):
        wx = np.abs(x + half * (front*c - left*s))
        wy = np.abs(y + half * (front*s + left*c))
        h = .16543 - np.tan(np.deg2rad(15.)) * np.abs(wy - 3.6449)
        return np.where((wx >= .60) & (wx <= 2.45), np.maximum(h, 0.), 0.)

    front = .5 * (contact(1, 1) + contact(1, -1))
    back = .5 * (contact(-1, 1) + contact(-1, -1))
    return .5 * (front + back), np.arctan2(front - back, 2 * half)


def robot_poses(rows, motion=None):
    """Return [x, y, floor-relative z, CCW yaw, nose-up pitch, container fraction].

    Distances are metres and angles are continuous radians. New runs also log
    sin and cos of yaw. Only older recordings need a heading estimate.
    """
    if not len(rows):
        return np.empty((0, 6))
    phase = np.asarray([row[1] for row in rows])
    data = np.asarray([row[2:12] for row in rows], dtype=float)
    x, y = data[:, 0], data[:, 1]
    if motion is None:
        yaw = _headings(phase, x, y, data[:, 3], data[:, 5:8])
    else:
        measured = np.asarray(motion, dtype=float)
        if (measured.shape != (len(rows), 5) or not np.isfinite(measured).all()
                or not np.allclose(np.linalg.norm(measured[:, :2], axis=1), 1., atol=.002)):
            raise ValueError("Invalid recorded heading")
        yaw = np.unwrap(np.arctan2(measured[:, 0], measured[:, 1]))
    z, pitch = _bump_pose(x, y, yaw)
    under_roof = ((np.abs(y) >= 2.45) & (np.abs(y) <= 4.84) &
                  (np.abs(x) >= 2.4189) & (np.abs(x) <= 4.2975))
    deploy = (data[:, 9] > 0) & ~under_roof
    extension = np.zeros(len(rows))
    for i in range(1, len(rows)):
        extension[i] = np.clip(extension[i-1] + (.3 if deploy[i-1] else -.3), 0., 1.)
    return np.column_stack((x, y, z, yaw, pitch, extension))
