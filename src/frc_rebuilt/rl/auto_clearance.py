"""Conservative planar robot clearance for three-robot AUTO trajectories."""

import numpy as np


def clearance(poses, samples=5):
    """Return minimum signed separating-axis gaps on a 10 Hz trajectory.

    Each row holds three (x metres, y metres, yaw degrees) poses. Divide
    every interval into `samples` equal parts, including the final pose once.
    A negative gap means overlap of the fixed envelope, which includes the
    deployed intake even when folded. This is a sampled proxy for clearance.
    """
    p = np.asarray(poses, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (3, 3) or not len(p) or not np.isfinite(p).all():
        raise ValueError("Expected finite poses with shape (T, 3, 3) and T >= 1")
    if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("samples must be a positive integer")
    samples = int(samples)
    if len(p) > 1 and samples > 1:
        delta = np.diff(p, axis=0)
        delta[..., 2] = (delta[..., 2] + 180.) % 360. - 180.
        u = np.arange(samples, dtype=float) / samples
        ticks = p[:-1, None] + u[None, :, None, None] * delta[:, None]
        p = np.concatenate((ticks.reshape(-1, 3, 3), p[-1:]))

    # Bounds in chassis coordinates are [-.58, .59] by [-.43, .43].
    angle = np.deg2rad(p[..., 2])
    forward = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    left = np.stack((-forward[..., 1], forward[..., 0]), axis=-1)
    centers = p[..., :2] + .005 * forward
    i, j = np.triu_indices(3, k=1)
    d = centers[:, j] - centers[:, i]
    c = np.abs(np.sum(forward[:, i] * forward[:, j], axis=-1))
    s = np.abs(np.sum(forward[:, i] * left[:, j], axis=-1))
    # The projected half-extent sum is the same on either forward axis,
    # and similarly on either lateral axis. Test all four axes.
    def projected(axis):
        a = np.abs(np.sum(d * axis[:, i], axis=-1))
        b = np.abs(np.sum(d * axis[:, j], axis=-1))
        return np.maximum(a, b)

    gaps = np.maximum(projected(forward) - (.585 * (1 + c) + .43 * s),
                      projected(left) - (.43 * (1 + c) + .585 * s))
    pairs = {}
    for k, tick in enumerate(gaps.argmin(axis=0)):
        pair = [int(i[k]), int(j[k])]
        pairs[f"{pair[0]}-{pair[1]}"] = dict(
            gap_m=float(gaps[tick, k]), time_s=int(tick) / (10 * samples), pair=pair)
    return dict(min(pairs.values(), key=lambda item: (item["gap_m"], item["time_s"])), pairs=pairs)
