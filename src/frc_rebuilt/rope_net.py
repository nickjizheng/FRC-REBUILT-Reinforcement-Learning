"""Visual strands for the four-corner hopper net, in chassis coordinates.

The corner poses set the span and inclination. The six moving roof panels
and two side curtains drive the weave. Optional FUEL positions account for
local compression of the skin. Only render points are generated here.
"""

from __future__ import annotations

import numpy as np

from .rules import FUEL_RADIUS_M

NET_SAG_M = 0.045
NET_THICKNESS_M = 0.030
ROPE_DIAMETER_M = 0.0055
PANEL_TOP_M = 0.530

# Approximately square 62 x 58 mm openings when deployed. Four line
# segments per opening keep both ends of each crossover well resolved.
_LENGTH_CELLS, _WIDTH_CELLS = 6, 12
_SAMPLES_PER_CELL = 4
_ALONG = _LENGTH_CELLS * _SAMPLES_PER_CELL + 1
_ACROSS = _WIDTH_CELLS * _SAMPLES_PER_CELL + 1
_ROOF_COUNTS = (_ALONG,) * (_WIDTH_CELLS + 1) + (_ACROSS,) * (_LENGTH_CELLS + 1)
_LACE_COUNT = 2 * _LENGTH_CELLS + 1
CURVE_COUNTS = _ROOF_COUNTS + (_LACE_COUNT, _LACE_COUNT)
_EDGE_POINTS = np.array([[0], [_WIDTH_CELLS * _ALONG]]) + np.arange(0, _ALONG, 2)


def _smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _pattern():
    """Precompute strand geometry and joint influence at every sample."""
    u = np.r_[
        np.tile(np.linspace(0, 1, _ALONG), _WIDTH_CELLS + 1),
        np.repeat(np.linspace(0, 1, _LENGTH_CELLS + 1), _ACROSS),
    ]
    v = np.r_[
        np.repeat(np.linspace(0, 1, _WIDTH_CELLS + 1), _ALONG),
        np.tile(np.linspace(0, 1, _ACROSS), _LENGTH_CELLS + 1),
    ]
    weights = np.column_stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v))
    # Match the profile sampled by the 6 x 6 physical net tiles, including
    # the partial sag along the four unsupported edges.
    su, sv = np.sin(np.pi * u), np.sin(np.pi * v)
    sag = NET_SAG_M * (su * sv + 0.42 * (su * (2 * v - 1) ** 4 + sv * (2 * u - 1) ** 4))

    # Both families meet at the four tie points. Restore full flexibility
    # over one opening so a loaded net does not pull its knots off the posts.
    du = _LENGTH_CELLS * np.minimum(u, 1 - u)
    dv = _WIDTH_CELLS * np.minimum(v, 1 - v)
    free = _smoothstep(np.hypot(du, dv))
    sag[free == 0] = 0
    weave = np.cos(np.pi * _LENGTH_CELLS * u) * np.cos(np.pi * _WIDTH_CELLS * v)
    weave[(_WIDTH_CELLS + 1) * _ALONG :] *= -1
    weave *= free * (0.5 * ROPE_DIAMETER_M)
    # The first and last tile rows stay fixed. Blend smoothly up to the
    # moving row centers at u = 1/3, 2/3. Across the width, each outer panel
    # supports its whole edge, with centers at v = 1/6, 1/2 and 5/6.
    mid = _smoothstep(3 * u - 1)
    rows = np.column_stack((_smoothstep(6 * u - 1) - mid, mid - _smoothstep(6 * u - 4)))
    left = _smoothstep(3 * v - 0.5)
    right = _smoothstep(3 * v - 1.5)
    cols = np.column_stack((1 - left, left - right, right))
    roof = (rows[:, :, None] * cols[:, None, :]).reshape(len(u), 6)

    # Laces share the roof's outer threads. Taper their lateral motion to
    # zero at the posts and at the first column of roof panel centers.
    sides = np.column_stack((_smoothstep(1 - 6 * v), _smoothstep(6 * v - 5)))
    sides *= _smoothstep(du)[:, None]
    return tuple(a.astype(np.float32) for a in (weights, sag, free, weave, roof, sides))


_WEIGHTS, _SAG, _FREE, _WEAVE, _ROOF_WEIGHTS, _SIDE_WEIGHTS = _pattern()


def _lift(surface, normal, balls):
    """Spread local pressure along adjacent ropes with a smooth falloff."""
    # Each physical tile extends vertically by half the skin thickness.
    reach = FUEL_RADIUS_M + 0.5 * NET_THICKNESS_M * normal[2]
    # Exclude the field and lower hopper before allocating pairwise arrays.
    candidates = balls[
        ((balls >= surface.min(axis=0) - reach) & (balls <= surface.max(axis=0) + reach)).all(
            axis=1
        )
    ]
    if not len(candidates):
        return 0.0

    # One signed contact per ball, independent of how many cords it touches.
    # A ball flying over the robot must not pull the net up from above.
    delta = surface[:, None, :] - candidates[None, :, :]
    dist2 = np.einsum("ijk,ijk->ij", delta, delta)
    nearest = dist2.argmin(axis=0)
    ids = np.arange(len(candidates))
    depth2 = dist2[nearest, ids]
    pressed = (depth2 < reach * reach) & ((delta[nearest, ids] @ normal) > 0)
    if not pressed.any():
        return 0.0

    # The envelope, rather than the sum, supports the net between adjacent
    # balls. Limit apparent stretch during a deeply compressed contact.
    pressure = np.minimum(reach - np.sqrt(depth2[pressed]), NET_THICKNESS_M)
    radial2 = dist2[:, pressed] - depth2[pressed]
    spread = 1.6 * FUEL_RADIUS_M
    shoulder = np.maximum(0.0, 1.0 - radial2 / (spread * spread))
    return _FREE * (pressure * shoulder**2).max(axis=1)


def rope_points(
    corners: np.ndarray,
    fuel_local: np.ndarray | None = None,
    *,
    roof_dz: np.ndarray | None = None,
    side_dy: np.ndarray | None = None,
    sag_m: float = NET_SAG_M,
) -> np.ndarray:
    """Return packed float32 points for linear, nonperiodic BasisCurves.

    Supply four chassis-local attachment points in rear-left, rear-right,
    front-left, front-right order and optional (N, 3) FUEL centers in metres.
    roof_dz holds (2, 3) signed local Z offsets from the sagged profile,
    ordered rear to front, then left to right. side_dy holds the two signed
    local Y offsets, left then right. All offsets are measured in metres.
    Use CURVE_COUNTS for curveVertexCounts and ROPE_DIAMETER_M for width.
    """
    anchors = np.asarray(corners, dtype=np.float32)
    if anchors.shape != (4, 3) or not np.isfinite(anchors).all():
        raise ValueError("Expected four finite (x, y, z) net anchors")
    along = anchors[2] - anchors[0]
    across = anchors[1] - anchors[0]
    normal = np.cross(along, across)
    length = np.linalg.norm(normal)
    if length < 1e-8:
        raise ValueError("Net anchors must span a surface")
    normal /= length
    if normal[2] < 0:
        normal *= -1

    points = np.empty((sum(CURVE_COUNTS), 3), dtype=np.float32)
    surface = points[: sum(_ROOF_COUNTS)]
    np.matmul(_WEIGHTS, anchors, out=surface)
    surface[:, 2] -= _SAG if sag_m == NET_SAG_M else _SAG * (sag_m / NET_SAG_M)
    if roof_dz is not None:
        dz = np.asarray(roof_dz, dtype=np.float32)
        if dz.shape != (2, 3) or not np.isfinite(dz).all():
            raise ValueError("Expected finite roof_dz of shape (2, 3)")
        surface[:, 2] += _ROOF_WEIGHTS @ dz.ravel()
    if side_dy is not None:
        dy = np.asarray(side_dy, dtype=np.float32)
        if dy.shape != (2,) or not np.isfinite(dy).all():
            raise ValueError("Expected finite side_dy of shape (2,)")
        surface[:, 1] += _SIDE_WEIGHTS @ dy

    # Measure residual compression against the already displaced surface.
    offset = _WEAVE
    if fuel_local is not None:
        balls = np.asarray(fuel_local, dtype=np.float32)
        if balls.ndim != 2 or balls.shape[1] != 3:
            raise ValueError("Expected FUEL centers of shape (N, 3)")
        if len(balls):
            offset = offset + _lift(surface, normal, balls)
    surface += offset[:, None] * normal

    # Each zigzag ties into the edge at every crossing. The intermediate
    # loops run down to the side panel, folding flat as the roof retracts.
    laces = points[len(surface) :].reshape(2, _LACE_COUNT, 3)
    laces[:] = surface[_EDGE_POINTS]
    lower = laces[:, 1::2]
    lower[:, :, 2] = np.minimum(PANEL_TOP_M, lower[:, :, 2])
    return points
