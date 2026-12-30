"""Short blue-side pickup sweeps from the measured pose and fused RGB-D map.

The strategy chooses whether to start a sweep. Latch its observed field
target for that sweep so it survives occlusion under the approaching intake.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from frc_rebuilt.official_field import HUB_CENTER_Y_M
from frc_rebuilt.rules import FIELD_LENGTH_M, FIELD_WIDTH_M, HUB_FOOTPRINT_M
from .pile_observation import pile_observation
from .spatial_targets import _OUTSIDE, _XY


# The off-centre rear bumper corner sweeps hypot(.572, .43) m. Keep the
# chassis origin on the home side of the entire HUB/bump/trench line.
_CLEAR = .74
_SIDE = FIELD_WIDTH_M / 2 - _CLEAR
_BACK = -FIELD_LENGTH_M / 2 + _CLEAR
_FRONT = -HUB_CENTER_Y_M - HUB_FOOTPRINT_M / 2 - _CLEAR
# Blue tower uprights from the welded field, padded for a turn in place.
_LEFT, _RIGHT, _FACE = -.16 - _CLEAR, .74 + _CLEAR, -7.16 + _CLEAR
# The deployed pickup roller axle is at local X=.493, Z=.161 m.
# At .50 m the centre of a resting FUEL is inside the roller's contact arc.
_LIP = .50


@dataclass(frozen=True)
class HomeTarget:
    x: float
    y: float
    mass: float  # visible FUEL equivalents, not an inventory count
    distance: float  # metres at selection
    turn: float  # signed intake heading error in radians at selection


def _clear_path(x, y, tx, ty):
    """The entire segment must clear the tower, even if both ends do."""
    if not (max(abs(x), abs(tx)) <= _SIDE and _BACK <= min(y, ty)
            and max(y, ty) <= _FRONT):
        return False
    if y > ty:
        x, y, tx, ty = tx, ty, x, y
    if y > _FACE:
        return True
    if ty > _FACE:
        tx = x + (tx - x) * (_FACE - y) / (ty - y)
    return max(x, tx) < _LEFT or min(x, tx) > _RIGHT


def _at_wall(x, y):
    return abs(x) > _SIDE or y < _BACK


def wall_stance(target: HomeTarget) -> tuple[float, float] | None:
    """Centre for a square HOME pickup. Screen this segment against peers too."""
    x, y = target.x, target.y
    if abs(x) > _SIDE:
        x -= math.copysign(_LIP, x)
    elif y < _BACK:
        y += _LIP
    else:
        return None
    # Full turning circle, plus a small braking margin. A wall-pinned
    # ball or a diagonal corner beyond the roller is not a valid target.
    if abs(x) <= _SIDE-.04 and y >= _BACK+.04 and _clear_path(x, y, x, y):
        return x, y
    return None


def _clear_stance_scan(image, dx, dy, sine, cosine):
    """Also check the offset segment, since the pile filter tests the direct ray."""
    row, col = np.nonzero(_OUTSIDE & (image[4] > 0) & (image[3] >= .24))
    fx, fy = cosine*dx + sine*dy, cosine*dy - sine*dx
    x, y = _XY[row], _XY[col]
    along = np.clip((fx*x+fy*y)/max(1e-9, fx*fx+fy*fy), 0., 1.)
    return not np.any((x-along*fx)**2 + (y-along*fy)**2 < _CLEAR**2)


def _approach(x, y, tx, ty, neutral=False, *, wall_reach=False):
    """Aim through the patch where possible. Reach wall-side FUEL with the lip."""
    distance = math.hypot(tx - x, ty - y)
    if not math.isfinite(distance):
        return None
    for stop in (.32, .52):  # intake centre is 0.53 m ahead of the origin
        if distance <= stop:
            return None
        fraction = 1 - stop / distance
        end_x, end_y = x + fraction * (tx - x), y + fraction * (ty - y)
        if neutral:
            # Neutral approaches need additional room to brake before
            # the opposing BUMP. Ignore targets perched on the slope.
            if (max(abs(x), abs(end_x)) <= _SIDE and abs(y) <= 2.65
                    and abs(ty) <= 2.25 and abs(end_y) <= 2.05):
                return distance, stop
        elif _clear_path(x, y, end_x, end_y):
            return distance, stop
    # A yellow patch can be closer to the wall than the chassis can turn.
    # Keep its true position for aiming. The drive command below stops the
    # outward component early while retaining travel along the wall.
    if (neutral and wall_reach and abs(x)<=_SIDE and abs(y)<=2.05 and abs(ty)<=2.05
            and _SIDE<abs(tx)<FIELD_WIDTH_M/2 and distance>.52):
        return distance, .52
    return None


def _pose(s):
    x, y, sine, cosine = map(float, s[:4])
    if not all(map(math.isfinite, (x, y, sine, cosine, s[6]))):
        return None
    length = math.hypot(sine, cosine)
    if length < .1:
        return None
    return x * 8, y * 8, sine / length, cosine / length


def visible_targets(s: np.ndarray, image: np.ndarray, *, neutral=False, wall_reach=False):
    """Yield reachable patches and their camera-only mass per approach time."""
    pose = _pose(s)
    if pose is None:
        return
    x, y, sine, cosine = pose
    for row in pile_observation(image):
        mass, forward, left, distance = map(float, row)
        if not mass:
            continue
        tx = x + distance * (cosine * forward - sine * left)
        ty = y + distance * (sine * forward + cosine * left)
        turn = math.atan2(left, forward)
        if wall_reach and not neutral and _at_wall(tx, ty):
            stance = wall_stance(HomeTarget(tx, ty, mass, distance, turn))
            if stance is None or not _clear_path(x, y, *stance):
                continue
            ex, ey = stance
            if not _clear_stance_scan(image, ex-x, ey-y, sine, cosine):
                continue
            turn = math.atan2(cosine*(ty-ey)-sine*(tx-ex), cosine*(tx-ex)+sine*(ty-ey))
        elif _approach(x, y, tx, ty, neutral, wall_reach=wall_reach) is None:
            continue
        score = mass / (.45 + distance / 2 + abs(turn) / 3.5)
        yield HomeTarget(tx, ty, mass, distance, turn), score


def home_target(s: np.ndarray, image: np.ndarray, *, neutral=False) -> HomeTarget | None:
    """Choose a reachable camera patch by visible mass per approach time."""
    return max(visible_targets(s,image,neutral=neutral),key=lambda p:p[1],default=(None,0.))[0]


def pass_view(s, aim, nearby):
    """A safe place to *look* for a previous volley, based on the commanded lane.

    No assumed delivery. Retain the visible alternative mass for comparison.
    Once there, use new camera evidence for every actual pickup target.
    """
    pose = _pose(s)
    if pose is None:
        return None
    x, y, sine, cosine = pose
    tx, ty = aim
    # Look from the open strip alongside the HUB. Keep the approach on
    # the clear side of the tower even if passes roll to the driver wall.
    ty = max(_FACE + .2, ty - .6)
    dx, dy = tx - x, ty - y
    distance = math.hypot(dx, dy)
    if distance < .9 or _approach(x, y, tx, ty) is None:
        return None
    turn = math.atan2(cosine * dy - sine * dx, cosine * dx + sine * dy)
    return HomeTarget(tx, ty, nearby.mass if nearby else 0., distance, turn)


def home_drive(s: np.ndarray, target: HomeTarget | None, *, neutral=False,
               wall_reach=False) -> tuple[float, float, float] | None:
    """Return normalized field X, Y, turn. Brake on None or the caller's deadline."""
    pose = _pose(s)
    if pose is None or target is None:
        return None
    x, y, sine, cosine = pose
    if wall_reach and not neutral and _at_wall(target.x, target.y):
        stance = wall_stance(target)
        if stance is None or not _clear_path(x, y, *stance):
            return None
        ex, ey = stance
        # Swerve can slide along the wall while keeping the roller square.
        dx, dy = ex-x, ey-y
        ux, uy = (target.x-ex)/_LIP, (target.y-ey)/_LIP
        error = math.atan2(cosine*uy-sine*ux, cosine*ux+sine*uy)
        distance = math.hypot(dx, dy)
        if distance < .025 and abs(error) < .12:
            return None
        limit = min(.8, .63 * math.sqrt(abs(error)))
        turn = max(-limit, min(limit, error-.25*float(s[6])))
        vx, vy = float(s[4])*4, float(s[5])*4
        if not math.isfinite(vx+vy):
            return None
        # Reserve one 10 Hz sample, braking at 3 m/s² (driver limit 4).
        # Commands are normalized by 4.59 m/s times the .70 drive rate.
        coast = .1 + math.hypot(vx, vy)/6
        if (distance < .025 or (vx*dx+vy*dy)*coast >= distance**2
                or not _clear_path(x, y, x+vx*coast, y+vy*coast)):
            return 0., 0., turn
        speed = min(.55, .9*distance, (math.sqrt(.09+6*distance)-.3)/3.22)
        speed *= max(0., math.cos(error))
        return speed*dx/distance, speed*dy/distance, turn
    approach = _approach(x, y, target.x, target.y, neutral, wall_reach=wall_reach)
    if approach is None:
        return None
    distance, stop = approach
    dx, dy = (target.x - x) / distance, (target.y - y) / distance
    alignment = cosine * dx + sine * dy
    error = math.atan2(cosine * dy - sine * dx, alignment)
    # The swerve controller can only brake at 5 rad/s². Leave margin
    # for the 10 Hz update by limiting turn to sqrt(2 * 4 * angle) / 4.48.
    limit = min(.8, .63 * math.sqrt(abs(error)))
    turn = max(-limit, min(limit, error - .25 * float(s[6])))
    # Start translating during a long approach. At short range make sure
    # the intake faces the patch before driving, then taper to a crawl.
    facing = alignment + .15 if distance > 1.3 else 2 * alignment - 1
    speed = min(.60, .8 * (distance - stop) + .08) * max(0., min(1., facing))
    vx = speed * dx
    if neutral and wall_reach and abs(target.x) > _SIDE:
        side = math.copysign(1., target.x)
        margin = _SIDE - side*x - .02 - .25*max(0., side*float(s[4])*4.)
        vx = side * min(side*vx, max(0., .8*margin))
    return vx, speed * dy, turn
