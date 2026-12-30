"""Reset-only neutral FUEL layouts for the spatial collection drill."""

from __future__ import annotations

import numpy as np

from frc_rebuilt.rules import FUEL_RADIUS_M


def _neutral_sites():
    # Extend the official six-inch spacing and centre seam over clear carpet.
    # Leave at least 0.30 m to the side walls and stop before the BUMPs.
    half = .1016 + .1524 * np.arange(25)
    x, y = np.meshgrid(np.r_[-half[::-1], half], .1524 * (np.arange(32) - 15.5))
    return np.column_stack((x.ravel(), y.ravel()))


_SITES = _neutral_sites()


def collection_layout(count: int, x: float, y: float, rng: np.random.Generator,
                      layout: str = "random", *, distractors: bool = False) -> np.ndarray:
    """Sample disjoint patches. 'left'/'right' mirror a held-out, north-facing drill.

    Coordinates are field metres. Only the environment reset calls this function.
    No sensor, reward or policy gets the chosen patch location.
    """
    if layout not in ("random", "left", "right"):
        raise ValueError("Unknown spatial_layout")
    paired = layout != "random"
    if paired and (x != 0 or y != -1.55):
        raise ValueError("Mirrored layouts require the paired spawn")

    dx, dy = (_SITES - (x, y)).T
    radius = np.hypot(dx, dy)
    # A circle covers the entire deployed footprint and a FUEL radius for
    # every heading. Sampling without replacement prevents initial overlaps.
    available = radius >= .9
    if not 0 < count <= available.sum():
        raise ValueError(f"Cannot stage {count} neutral FUEL at this spawn")

    # Multiple patch centres, widths and holes, with some loose singles.
    n = int(rng.integers(3, 8))
    centers = rng.uniform([-3.2, -2.], [3.2, 2.], size=(n, 2))
    radii = rng.uniform(.45, 1.1, size=(n, 2))
    offsets = (_SITES[:, None] - centers) / radii
    rank = np.min(np.sum(offsets**2, axis=2), axis=1) + rng.exponential(.4, len(_SITES))

    # Mix open-ended searches with asymmetric local choices. The paired
    # benchmark has a clear near-side preference at the same pose and clock.
    if paired or rng.random() < .65:
        sign = -1. if paired or rng.random() < .5 else 1.
        tx, ty = sign * rng.uniform(.72, 1.15), rng.uniform(.95, 1.35)
        close = (radius <= 2.) & (dy > 0)
        patch = close & (sign * dx > .3)
        score = (dx - tx)**2 + (dy - ty)**2 + rng.exponential(.05, len(rank))
        wanted = min(count, int(rng.integers(28, 54)))
        order = np.flatnonzero(patch & available)
        chosen = order[np.argsort(score[order])[:wanted]]
        rank[close] += 100.
        rank[chosen] = -1.
        if paired and distractors:
            # Retain a smaller alternative at a comparable distance. Sample
            # without replacement from the other side of the same grid.
            other = np.flatnonzero(close & available & (dx > .3))
            cost = (dx[other] + tx)**2 + (dy[other] - ty)**2
            small = min(len(chosen) // 4, count - len(chosen))
            rank[other[np.argsort(cost)[:small]]] = -1.

    rank[~available] = np.inf
    sites = np.argsort(rank)[:count]
    rng.shuffle(sites)
    result = np.empty((count, 3), dtype=np.float32)
    result[:, :2] = _SITES[sites]
    if layout == "right":
        result[:, 0] *= -1
    result[:, 2] = FUEL_RADIUS_M + .002
    return result
