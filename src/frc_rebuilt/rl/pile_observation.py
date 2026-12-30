"""Visible FUEL patch features from a single fused surround camera frame."""

import numpy as np

from .spatial_targets import _AXIS, _OUTSIDE, _box_sum, _pool, _screen_evidence
from .surround_policy import SURROUND_SHAPE


# 20 cm tiles, in chassis coordinates. Assign exact diagonal boundaries
# consistently on both sides of the robot, including behind the intake.
_FORWARD, _LEFT = np.meshgrid(_AXIS, _AXIS, indexing="ij")
_DISTANCE = np.hypot(_FORWARD, _LEFT)
_HALF = np.floor(np.arctan2(abs(_LEFT), _FORWARD) * (8 / np.pi)).astype(np.intp)
_SECTOR = np.where(_LEFT > 0, _HALF, 15 - _HALF)


def pile_observation(image: np.ndarray) -> np.ndarray:
    """Return [local mass, forward unit, left unit, range in metres] per sector.

    Sectors run counterclockwise from the intake. Sector 0 is immediately
    left of forward and 15 immediately right. Mass estimates visible ball
    equivalents from yellow surface area in a 1 m square around a peak.
    Neighbouring sectors may see the same patch. Empty rows are all zero.
    """
    if (image.shape != SURROUND_SHAPE or image.dtype.kind != "f"
            or not np.isfinite(image).all()):
        raise ValueError("Expected a finite floating-point surround frame (5,160,160)")
    red, green, blue, height, seen = image
    visible = (seen > 0) & _OUTSIDE
    yellow = (red > .28) & (green > .24) & (red > blue + .14) & (green > blue + .12)
    candidate = visible & yellow & (height >= .03) & (height <= .19)
    out = np.zeros((16, 4), dtype=np.float32)
    if not candidate.any():
        return out

    supported = candidate & (_box_sum(candidate, 1) >= 2)
    wall = _pool(visible & (height >= .24) & ~yellow) > 0
    evidence = _screen_evidence(_pool(supported), wall)
    row, col = np.nonzero(evidence)
    if not len(row):
        return out

    # Anchor windows to observed FUEL. This keeps separate patches in
    # one sector from generating a fictitious peak in the gap between them.
    mass = _box_sum(evidence, 2)[row, col] / 8.
    sector = _SECTOR[row, col]
    distance = _DISTANCE[row, col]
    # Within a flat maximum prefer the best-supported tile, then the
    # closest. Row breaks any remaining tie without a left/right bias.
    order = np.lexsort((row, distance, -evidence[row, col], -mass, sector))
    peaks = order[np.r_[True, np.diff(sector[order]) != 0]]
    indices = sector[peaks]
    out[indices, 0] = mass[peaks]
    out[indices, 1] = _AXIS[row[peaks]] / distance[peaks]
    out[indices, 2] = _AXIS[col[peaks]] / distance[peaks]
    out[indices, 3] = distance[peaks]
    return out
