"""Training-only collection targets computed from the fused camera observations."""

import numpy as np

from frc_rebuilt.rl.surround_policy import SURROUND_SHAPE


# Birdseye puts local +X (intake) up and +Y (left) left. Exclude the
# bumper, intake and onboard inventory before looking for loose fuel.
_XY = (79.5 - np.arange(160)) * .05
_OUTSIDE = (np.abs(_XY[:, None]) > .58) | (np.abs(_XY) > .46)
_AXIS = (19.5 - np.arange(40)) * .20


def _box_sum(grid, radius):
    """Sum over a square patch, with zero support beyond the map edges."""
    pad = (radius + 1, radius)
    prefix = np.pad(grid, (pad, pad)).cumsum(0).cumsum(1)
    k = 2 * radius + 1
    return prefix[k:, k:] - prefix[:-k, k:] - prefix[k:, :-k] + prefix[:-k, :-k]


def _pool(mask):
    return mask.reshape(40, 4, 40, 4).sum(axis=(1, 3), dtype=np.float32)


def _screen_evidence(evidence, wall):
    """Remove patches blocked by a high surface between chassis and pickup."""
    if not wall.any():
        return evidence
    row, col = np.nonzero(evidence)
    distance = np.hypot(_AXIS[row], _AXIS[col])
    # Trace to the chassis position at pickup, stopping 0.5 m short
    # of the ball. Allow 0.4 m on either side for the robot body.
    blocked = _box_sum(wall, 2) > 0
    # Rounding the exact centre, 19.5, always picks the right-hand
    # cell. Begin one sample along the ray so mirrored walls agree.
    fraction = np.maximum(0., 1 - .5 / distance[:, None]) * np.linspace(1/32, 1, 32)
    rr = np.rint(19.5 + (row[:, None] - 19.5) * fraction).astype(np.intp)
    cc = np.rint(19.5 + (col[:, None] - 19.5) * fraction).astype(np.intp)
    evidence = evidence.copy()
    evidence[row, col] *= (distance <= .5) | ~blocked[rr, cc].any(axis=1)
    return evidence


def _approach(evidence, wall, sine, cosine):
    """Choose an accessible patch, slowing translation while turning the intake."""
    row, col = np.nonzero(evidence)
    if not len(row):
        return (0., 0., 0.), 0.
    x, y = _AXIS[row], _AXIS[col]
    distance = np.hypot(x, y)
    evidence = _screen_evidence(evidence, wall)

    # Prefer clusters over isolated samples. Penalize travel and turns.
    mass = _box_sum(evidence, 2)[row, col]
    score = mass * (.60 + .40 * x / distance) / (1 + .45 * distance)
    score[evidence[row, col] == 0] = 0
    best = score.argmax()
    if score[best] <= 0:
        return (0., 0., 0.), 0.
    # Average only within the chosen patch. Interpolating across separated
    # piles would aim at the empty gap. Abstain on a tie between piles.
    separation = np.hypot(x - x[best], y - y[best])
    alternative = score[separation > 1.0].max(initial=0.)
    margin = 1 - alternative / score[best]
    confidence = min(1., mass[best] / 2) * min(1., 3 * margin)
    weights = score * (separation <= .5)
    dx, dy = np.average([x, y], axis=1, weights=weights)
    norm = np.hypot(dx, dy)
    yaw_norm = np.hypot(sine, cosine)
    if confidence <= 0 or norm < .1 or yaw_norm < .1:
        return (0., 0., 0.), 0.
    speed = min(.80, .60 * norm) * (.35 + .65 * max(0., dx / norm))
    scale = speed / (norm * yaw_norm)
    return (
        scale * (dx * cosine - dy * sine),
        scale * (dx * sine + dy * cosine),
        np.clip(np.arctan2(dy, dx), -.85, .85),
    ), confidence


def collection_targets(frames: np.ndarray, proprio: np.ndarray):
    """Derive weak labels from packed RGB, height, visibility and yaw.

    Returns float32 density and visible masks (B,1,40,40), field-centric
    [forward, strafe, turn] actions (B,3) and imitation weights (B,).
    Density measures yellow surface support, not individual ball counts.
    Only use the drive targets in COLLECT during training. The caller
    controls the phase mask and imitation schedule.
    """
    if frames.ndim != 4 or frames.shape[1:] != SURROUND_SHAPE or frames.dtype != np.uint8:
        raise ValueError("Expected packed surround frames")
    n = len(frames)
    if proprio.ndim != 2 or proprio.shape[0] != n or proprio.shape[1] < 4:
        raise ValueError("Need a matching batch of poses")
    if not np.isfinite(proprio[:, 2:4]).all():
        raise ValueError("Invalid yaw")
    density = np.empty((n, 1, 40, 40), np.float32)
    known = np.empty_like(density)
    drive = np.empty((n, 3), np.float32)
    confidence = np.empty(n, np.float32)
    for i, (red, green, blue, height, seen) in enumerate(frames):
        visible = (seen != 0) & _OUTSIDE
        # Heights are centimetres offset by 32. Reject tape, high
        # surfaces and isolated colour noise. Widen blue before adding.
        low = visible & (height >= 29) & (height <= 51)
        b = blue.astype(np.int16)
        yellow = (red > 70) & (green > 60) & (red > b + 35) & (green > b + 30)
        candidate = low & (height >= 35) & yellow
        supported = candidate & (_box_sum(candidate, 1) >= 2)
        # Only saturate the pixelwise auxiliary target. Count all surface
        # samples for patch ranking so a ball split across tiles gains no mass.
        evidence = _pool(supported) / 4.
        density[i, 0] = np.minimum(1., evidence)
        known[i, 0] = _pool(low) > 0
        wall = _pool(visible & (height >= 56) & ~yellow) > 0
        drive[i], confidence[i] = _approach(evidence, wall, *proprio[i, 2:4])
    return density, known, drive, confidence
