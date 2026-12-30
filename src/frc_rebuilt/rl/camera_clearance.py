"""Confirm an empty outward shooter view against the welded field, on retry only."""
from __future__ import annotations

import math
import numpy as np


def misses_field(points, faces, origin, rotation, a, b):
    """Prove the whole pinhole frustum misses every static triangle.

    Each half-space contains the cone from the lens through all four corners.
    A triangle is excluded only if all three vertices are outside the SAME
    plane by at least 25 mm. Ambiguous triangles count as potential hits.
    """
    if (origin.shape != (3,) or not np.isfinite(origin).all()
            or rotation.shape != (3,3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation)<.999 or len(faces)==0):
        return False
    right, up, forward = rotation[:,0], rotation[:,1], -rotation[:,2]
    side = math.copysign(1.,origin[0])
    if side*forward[0]<=0:
        return False
    rays = np.array([forward+x*right+y*up for x in (-a,a) for y in (-b,b)])
    down = rays[rays[:,2]<0]
    if len(down)==0 or np.any(side*down[:,0]<=0):
        return False
    # A sloping supporting plane can separate the outside carpet edge even
    # when the bounding planes of the sensor individually straddle the floor.
    slope = np.max(-down[:,2]/(side*down[:,0]))+.001
    support = np.array([side*slope,0.,1.])
    if not np.all(rays @ support >= 0.):
        return False
    remaining = faces
    for normal in (right+a*forward,-right+a*forward,up+b*forward,-up+b*forward,support):
        n = normal / np.linalg.norm(normal)
        outside = points @ n.astype(np.float32) < float(origin @ n)-.025
        remaining = remaining[~outside[remaining].all(axis=1)]
        if not len(remaining):
            return True
    return False


def outside_shooter_view(template_digest, origin, rotation, image):
    """Only a verified single-field team scene and a bright, empty background."""
    from frc_rebuilt.competition_robot import CAMERA_RESOLUTION, CAMERA_RIG
    from frc_rebuilt.official_field import OfficialField, active_cache
    from .match_contacts import GUARDED_TEMPLATE
    from .auxiliary_memory import available_commit_mib

    w,h = CAMERA_RESOLUTION
    # Both observed sky frames were close to RGB 223, with subtle variation
    # down to 180 at the edges. Reject flat buffers and visible colored objects.
    if (template_digest != GUARDED_TEMPLATE[1] or image.shape!=(h,w,3) or image.dtype!=np.uint8
            or not 2.85<abs(origin[0])<4.15 or not .70<origin[2]<1.55
            or not 220.<image.mean()<226. or not 0.<image.std()<2.
            or image.min()<175 or image.max()>235):
        return False
    path = active_cache()
    free = available_commit_mib()
    if path is None or (free is not None and free<2304):
        return False
    field = OfficialField.load(path)
    a = math.tan(math.radians(CAMERA_RIG["shooter"]["hfov_deg"])/2)
    return misses_field(field.points,field.faces,origin,rotation,a,a*h/w)
