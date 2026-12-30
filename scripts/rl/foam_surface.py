"""Draw contact patches from a measured pile in the original, deployed CAD.

This display mesh has no collision or mass. Compliant PhysX spheres retain
their full radius in free space. At a contact we intersect each surface with
the shared tangent plane halfway between equal balls, or with the board.
Never move a center, hide a spill or turn an intake observation into custody.
"""
from __future__ import annotations
import numpy as np
from frc_rebuilt.rules import FUEL_RADIUS_M as R
from frc_rebuilt.competition_robot import NET_EXTENDED_CORNERS, NET_THICKNESS_M


def sphere(longitudes=32, latitudes=16):
    a = np.arange(longitudes)*2*np.pi/longitudes
    rings = np.arange(1,latitudes)*np.pi/latitudes
    points = [[0,0,1]] + [[np.cos(t)*np.sin(p),np.sin(t)*np.sin(p),np.cos(p)]
                         for p in rings for t in a] + [[0,0,-1]]
    faces = []
    for j in range(longitudes):
        u,v = 1+j, 1+(j+1)%longitudes
        faces.append([0,u,v])
        for k in range(latitudes-2):
            faces.extend(([u,u+longitudes,v],[v,u+longitudes,v+longitudes]))
            u,v = u+longitudes,v+longitudes
        faces.append([u,len(points)-1,v])
    return np.array(points,np.float32), np.array(faces,np.int32)


UNIT, FACES = sphere()


def patches(local):
    """Return the indices and local offsets of only the compressed surfaces."""
    x,y,z = local.T
    ids = np.flatnonzero((x >= -.44) & (x < .53) & (abs(y)<.334) & (z>.13) & (z<.73))
    centers = local[ids]
    x,y,z = centers.T
    delta = centers[None,:,:] - centers[:,None,:]
    d2 = np.einsum('ijk,ijk->ij',delta,delta)
    i,j = np.where((d2 < (2*R)**2) & (d2 > 1e-9))
    # Along each radial ray r, a shared contact occurs at
    # distance |delta|² / (2 * dot(r, delta)).
    lengths = np.full((len(ids),len(UNIT)), R, np.float32)
    if len(i):
        t = .5*d2[i,j,None]/np.maximum(delta[i,j]@UNIT.T,1e-8)
        np.minimum.at(lengths,i,t)
    # Use the inner face of each original sheet. The recording has no
    # individual net joint samples, so use the unloaded side plane.
    def plane(dist, direction, mask):
        use = np.flatnonzero(mask & (dist >= 0.) & (dist < R))
        if len(use):
            t = dist[use,None]/np.maximum(UNIT@np.asarray(direction,np.float32),1e-8)
            lengths[use] = np.minimum(lengths[use],t)
    for sign in (-1,1):
        plane(.334-sign*y,(0,sign,0),(x<.50)&(z>=.145))
    plane(.489-x,(1,0,0),(z>.30)&(z<.54))
    # The visible front skin extends below the rigid contact panel into
    # the compliant roller region. Keep compressed tops behind that skin.
    plane(.4987-x,(1,0,0),(z>.16)&(z<=.30)&(x>.32))
    plane(x+.117,(-1,0,0),(z>.335)&(z<.509))
    plane(x+.15158,(-1,0,0),(z>.55)&(x>-.155))
    plane(.717-z,(0,0,1),(x>=-.14)&(x<=.1892))
    back,_,nose,_ = NET_EXTENDED_CORNERS
    slope = (back[2]-nose[2])/(nose[0]-back[0])
    # Use the loaded chord and the net's half thickness. Keep the same
    # stored ball center and clip only the side pressing into the lace.
    scale = np.hypot(1.,slope)
    gap = (back[2]-z-slope*(x-back[0]))/scale
    plane(np.maximum(.001,gap-.5*NET_THICKNESS_M), (slope/scale,0,1/scale),
          (x>=back[0]-.01)&(x<nose[0])&(gap>0))
    active = np.flatnonzero(lengths.min(axis=1)<R-1.e-5)
    return ids[active], lengths[active,:,None]*UNIT[None,:,:]


class Display:
    """Use a reusable mesh pool, preserving the recorded rigid body transforms."""
    def __init__(self, stage):
        from pxr import UsdShade
        self.stage = stage
        self.spheres = [stage.GetPrimAtPath(f"/World/Fuel/Fuel_{i:03d}").GetAttribute("visibility")
                        for i in range(504)]
        self.material = UsdShade.Material.Get(stage,"/World/Looks/fuel")
        self.hide = set()
        self.pool = []

    def _allocate(self):
        from pxr import UsdGeom, UsdShade, Vt
        mesh = UsdGeom.Mesh.Define(self.stage, f"/World/Inspection/Ball_{len(self.pool):03d}")
        mesh.CreateFaceVertexCountsAttr([3]*len(FACES))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(FACES.ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self.material)
        mesh.SetNormalsInterpolation("vertex")
        self.pool.append((mesh.CreatePointsAttr(),mesh.CreateVisibilityAttr(),mesh.CreateExtentAttr(),
                          mesh.CreateNormalsAttr()))

    def place(self, local, world, rotation):
        from pxr import Vt, Sdf
        ids, offsets = patches(local)
        count = len(ids)
        while len(self.pool)<count:
            self._allocate()
        points = offsets@rotation + world[ids,None,:].astype(np.float32)
        hide = set(ids)
        normals = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(UNIT@rotation,np.float32))
        with Sdf.ChangeBlock():
            for i in self.hide-hide:
                self.spheres[i].Set("inherited")
            for i in hide-self.hide:
                self.spheres[i].Set("invisible")
            for j, (attr, visible, extent, shading) in enumerate(self.pool):
                if j >= count:
                    visible.Set("invisible")
                    continue
                visible.Set("inherited")
                pts = points[j]
                attr.Set(Vt.Vec3fArray.FromNumpy(pts))
                shading.Set(normals)
                extent.Set(Vt.Vec3fArray.FromNumpy(np.array([pts.min(0),pts.max(0)])))
        self.hide = hide
