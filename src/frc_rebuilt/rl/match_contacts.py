"""Per-run adjustments to the original CAD contact templates."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np

from frc_rebuilt.competition_robot import (
    INTAKE_EXTENSION_PER_S, CONTAINER_EXTENSION_PER_S,
    BLUE_TRENCH_NEUTRAL_EDGE_Y_M, BLUE_TRENCH_ALLIANCE_EDGE_Y_M,
    BLUE_TRENCH_CLEAR_X_MAX_M,
)
from frc_rebuilt.rules import FIELD_WIDTH_M, FIELD_LENGTH_M

V7_TEMPLATE = ("env_template_contact_v7.usd", "8b1385fd91b52a547b15ce32331569ca8aa82476f6e0fd9708996f44023b7269")
GUARDED_TEMPLATE = ("env_template_contact_v8.usd", "1d9673dfbc1b7e0198a5417c2fd352405c3a350bdfb4fa854556e92807794879")
_TRAY_HALF_M = 11.6


def folding_required(x, y, vx, vy):
    """Sweep the hopper to the end of its staged close at measured velocity.

    The inner support starts at |x|=2.4511 in FIRST's CAD. The outermost
    board corner is hypot(.525,.36) from the chassis origin. Use its swept
    radius in X and keep the existing 60 cm longitudinal clearance.
    """
    horizon = 1 / INTAKE_EXTENSION_PER_S + 1 / CONTAINER_EXTENSION_PER_S + .10
    # At one field end, the other cannot be reached during this stroke.
    if abs(y) < 2.4 and abs(y) + abs(vy)*horizon < 2.4:
        return False
    for side in (1, -1):
        for end in (1, -1):
            start, stop = 0., horizon
            for p, v, low, high in (
                (side*x, side*vx, 2.4511-.64, BLUE_TRENCH_CLEAR_X_MAX_M+.64),
                (end*y, end*vy, -BLUE_TRENCH_NEUTRAL_EDGE_Y_M-.60,
                 -BLUE_TRENCH_ALLIANCE_EDGE_Y_M+.60),
            ):
                if abs(v) < 1e-6:
                    if p < low or p > high:
                        break
                else:
                    a, b = (low-p)/v, (high-p)/v
                    start, stop = max(start, min(a,b)), min(stop, max(a,b))
                    if start > stop:
                        break
            else:
                return True
    return False


def tray_boxes(spacing):
    """A passive catch tray below the entire CAD, isolated from the HUB pen."""
    if spacing < 23.6:
        raise ValueError("Insufficient spacing between field trays")
    yield "floor", (0.,0.,-.53), (_TRAY_HALF_M,_TRAY_HALF_M,.13)
    for i, sign in enumerate((-1,1)):
        yield f"end{i}", (0.,11.5*sign,-.21), (11.6,.10,.19)
        yield f"side{i}", (11.5*sign,0.,-.21), (.10,11.4,.19)


def check_bounds(slot, positions, held_before=()):
    """Observe existing 30 Hz readback. Never reset, award or move lost FUEL."""
    for i in np.flatnonzero(positions[:,2] < -.12):
        # The sample precedes this tick's chute releases.
        if i in slot.router.pending or i in held_before:
            continue
        x, y, z = positions[i]
        seen = getattr(slot, "out_of_play", None)
        if seen is None:
            seen = slot.out_of_play = set()
        # A high pass can clear the entire catch tray. There is no floor
        # beyond its footprint, even on the first below-ground readback.
        beyond_tray = max(abs(x), abs(y)) > _TRAY_HALF_M
        if (not np.isfinite(positions[i]).all()
                or (z < -.8 and not beyond_tray)
                or (i not in seen and abs(x) < FIELD_WIDTH_M/2 and abs(y) < FIELD_LENGTH_M/2)):
            raise RuntimeError(f"FUEL floor breach: slot={slot.index} t={slot.clock_s} id={i} xyz={positions[i]}")
        if i not in seen:
            seen.add(i)
            print("FUEL_OUT_OF_PLAY", slot.index, round(slot.clock_s,3), int(i),
                  np.round(positions[i],4), flush=True)


def only_lost_fuel_falling_fast(slot, velocities, limit):
    """Check the rare overspeed case without writing poses or velocities.

    A lob that clears the entire tray falls until reset. Gravity alone
    takes it past 120 m/s after ~12 seconds. Only allow the extra downward
    speed explained by that fall, using the last 30 Hz bounds readback.
    """
    lost = getattr(slot, "out_of_play", None)
    if not lost:
        return False
    xyz = slot.router._previous_positions
    if xyz is None or xyz.shape != velocities.shape or xyz.shape[1:] != (3,):
        return False
    for i, axis in zip(*np.nonzero(np.abs(velocities) > limit)):
        if axis != 2 or i not in lost or i in slot.router.pending:
            return False
        if not np.isfinite(xyz[i]).all():
            return False
        x, y, z = map(float, xyz[i])
        vz = float(velocities[i, 2])
        if max(abs(x), abs(y)) <= _TRAY_HALF_M or z >= -.8 or vz >= 0:
            return False
        if vz*vz > limit*limit + 2*9.81*(-z):
            return False
    return True


def configure(directory, cfg):
    # Keep the original v6 contract on frozen networks separate from the
    # geometry of the environment in which those same weights now run.
    path = directory / "match_repairs.json"
    if not path.is_file():
        return None
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    templates = {
        "v15": GUARDED_TEMPLATE,
        "v14": GUARDED_TEMPLATE,
        "v13": GUARDED_TEMPLATE,
        "v12": GUARDED_TEMPLATE,
        "v11": GUARDED_TEMPLATE,
        "v10": GUARDED_TEMPLATE,
        "v9": GUARDED_TEMPLATE,  # v8 USD with the versioned overlay below
        "v8": GUARDED_TEMPLATE,
        "v6": ("env_template_contact.usd", "b809a84976c8716920c062e0aa63379aaa47b04ab017186bdd5566c043ac0204"),
        "v7": V7_TEMPLATE,
    }
    if set(spec) != {"version","template"} or spec["version"] != 1 or spec["template"] not in templates:
        raise ValueError("Unsupported match_repairs.json")
    name, digest = templates[spec["template"]]
    template = Path(cfg.template_usd).with_name(name)
    with template.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Contact template digest mismatch")
    cfg.template_usd = str(template)
    cfg.match_contacts = True
    cfg.large_hopper = spec["template"] == "v11"
    cfg.preserve_damping_ratio = spec["template"] == "v14"
    cfg.roller_contact = spec["template"] == "v15"
    cfg.fuel_core = cfg.roller_contact or spec["template"] in ("v13", "v14")
    cfg.press_foam = cfg.fuel_core or spec["template"] == "v12"
    cfg.pickup_clearance = cfg.press_foam or spec["template"] in ("v10", "v11")
    cfg.fuel_skirt = cfg.pickup_clearance or spec["template"] == "v9"
    if cfg.roller_contact:
        return {**spec, "sha256": digest, "overlay": "fuel_foam_roller_contact_v1",
                "foam_n_per_m": PRESS_STIFFNESS, "foam_damping": 140.,
                "core_radius_m": FUEL_CORE_RADIUS_M, "roller_groups": list(ROLLER_GROUPS),
                "roller_n_per_m": ROLLER_STIFFNESS, "roller_damping": ROLLER_DAMPING}
    if cfg.preserve_damping_ratio:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_clearance_foam_core_v2",
                "foam_n_per_m": FIRM_STIFFNESS, "foam_damping": FIRM_DAMPING,
                "core_radius_m": FUEL_CORE_RADIUS_M}
    if cfg.fuel_core:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_clearance_foam_core_v1",
                "foam_n_per_m": PRESS_STIFFNESS, "core_radius_m": FUEL_CORE_RADIUS_M}
    if cfg.press_foam:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_clearance_foam_v1",
                "foam_n_per_m": PRESS_STIFFNESS}
    if cfg.large_hopper:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_clearance_hopper_v1"}
    if cfg.pickup_clearance:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_clearance_v1"}
    if cfg.fuel_skirt:
        return {**spec, "sha256": digest, "overlay": "fuel_skirt_retry_v1"}
    return {**spec, "sha256": digest}


PRESS_STIFFNESS = 10000.0
# Sensitivity case at the upper end of the press measurements. Match the
# original c/sqrt(k) at fixed mass, rounded to the nearest N s/m. This
# preserves the model's damping ratio, not a measured ball rebound curve.
FIRM_STIFFNESS = 11500.0
FIRM_DAMPING = round(140. * (FIRM_STIFFNESS / 40000.)**.5)
FUEL_CORE_RADIUS_M = .040

# Effective rubber/FUEL pair calibration, not a measured rubber modulus.
# PhysX averages two compliant materials. Keep bulk FUEL at the plate-test
# value while matching the original 40 kN/m contact at the driven wheels.
ROLLER_STIFFNESS = 2 * 40000. - PRESS_STIFFNESS
ROLLER_DAMPING = 140.
ROLLER_GROUPS = ("intake", "transfer", "bed", "feed", "launch")


def roller_paths(robot):
    from frc_rebuilt.rollers import ROLLERS
    return [f"{robot}/{r.joint}_body/rubber" for r in ROLLERS if r.group in ROLLER_GROUPS]


def author_roller_contact(stage, root):
    """Keep the original roller geometry, friction, torque and drive commands."""
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    path = root + "/PhysicsMaterials/"
    grip = stage.GetPrimAtPath(path+"Grip")
    foam = stage.GetPrimAtPath(path+"FuelFoam")
    if (not grip or not foam or
            foam.GetAttribute("physxMaterial:compliantContactStiffness").Get() != PRESS_STIFFNESS or
            foam.GetAttribute("physxMaterial:compliantContactDamping").Get() != 140.):
        raise ValueError("Missing rubber or pressure-calibrated foam")
    material = UsdShade.Material.Define(stage, path+"RollingContact")
    original = UsdPhysics.MaterialAPI(grip)
    rubber = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    rubber.CreateStaticFrictionAttr(original.GetStaticFrictionAttr().Get())
    rubber.CreateDynamicFrictionAttr(original.GetDynamicFrictionAttr().Get())
    rubber.CreateRestitutionAttr(original.GetRestitutionAttr().Get())
    api = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    api.CreateCompliantContactStiffnessAttr(ROLLER_STIFFNESS)
    api.CreateCompliantContactDampingAttr(ROLLER_DAMPING)
    api.CreateRestitutionCombineModeAttr("average")
    api.CreateDampingCombineModeAttr("average")
    for name in roller_paths(root+"/Robot/CompetitionRobot"):
        shape = stage.GetPrimAtPath(name)
        if not shape or shape.GetRelationship("material:binding:physics").GetTargets() != [grip.GetPath()]:
            raise ValueError(f"Missing original roller contact at {name}")
        if not UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics"):
            raise RuntimeError(f"Failed to bind {name}")


def verify_roller_contact(stage, root, mates):
    """Check all copies after the alliance has been assembled, before physics starts."""
    target = stage.GetPrimAtPath(root+"/PhysicsMaterials/RollingContact")
    for key, expected in (("compliantContactStiffness", ROLLER_STIFFNESS),
                          ("compliantContactDamping", ROLLER_DAMPING),
                          ("restitutionCombineMode","average"), ("dampingCombineMode","average")):
        if not target or target.GetAttribute("physxMaterial:"+key).Get() != expected:
            raise RuntimeError(f"Unexpected roller contact {key}")
    for robot in [root+"/Robot/CompetitionRobot", *mates]:
        for name in roller_paths(robot):
            shape = stage.GetPrimAtPath(name)
            if not shape or shape.GetRelationship("material:binding:physics").GetTargets() != [target.GetPath()]:
                raise RuntimeError(f"Detached roller contact at {name}")


def author_press_foam(stage, root, preserve_damping_ratio=False):
    """Isolated v10 mechanical comparison at the measured half-inch press load.

    A 240 Hz plate test measured 57.3 N at 12.7 mm vs the reported 39–70 N
    range. A single quasi-static point does not establish a dynamic curve.
    """
    path = root + "/PhysicsMaterials/FuelFoam"
    prim = stage.GetPrimAtPath(path)
    ball = stage.GetPrimAtPath(root + "/Fuel/Fuel_000")
    stiffness = prim.GetAttribute("physxMaterial:compliantContactStiffness")
    if (stiffness.Get() != 40000. or ball.GetAttribute("radius").Get() != .075
            or prim.GetAttribute("physxMaterial:compliantContactDamping").Get() != 140.
            or ball.GetRelationship("material:binding:physics").GetTargets() != [prim.GetPath()]):
        raise ValueError("Unexpected foam material or FUEL geometry")
    target = FIRM_STIFFNESS if preserve_damping_ratio else PRESS_STIFFNESS
    if not stiffness.Set(target) or stiffness.Get() != target:
        raise RuntimeError("Failed to set foam stiffness")
    if preserve_damping_ratio:
        damper = prim.GetAttribute("physxMaterial:compliantContactDamping")
        if not damper.Set(float(FIRM_DAMPING)) or damper.Get() != FIRM_DAMPING:
            raise RuntimeError("Failed to set foam damping")


def author_fuel_cores(stage, root):
    """Approximate steep foam densification beyond 35 mm radial squeeze.

    A concentric hard contact on each existing rigid body limits penetration
    through a roller. The radius is experimental. Shallow contacts still use
    only the original compliant surface. Apply before cloning.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    from frc_rebuilt.rules import FUEL_MASS_NOMINAL_KG, FUEL_RADIUS_M

    foam = stage.GetPrimAtPath(root + "/PhysicsMaterials/FuelFoam")
    fuel = stage.GetPrimAtPath(root + "/Fuel")
    if (not foam or not fuel or len(fuel.GetChildren()) != 504
            or (foam.GetAttribute("physxMaterial:compliantContactStiffness").Get(),
                foam.GetAttribute("physxMaterial:compliantContactDamping").Get())
            not in ((PRESS_STIFFNESS,140.), (FIRM_STIFFNESS,FIRM_DAMPING))):
        raise ValueError("Expected the original 504-body field with calibrated foam")
    material = UsdShade.Material.Define(stage, root + "/PhysicsMaterials/FuelCore")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(foam.GetAttribute("physics:staticFriction").Get())
    api.CreateDynamicFrictionAttr(foam.GetAttribute("physics:dynamicFriction").Get())
    api.CreateRestitutionAttr(0.)
    for i in range(504):
        body = fuel.GetChild(f"Fuel_{i:03d}")
        if (not body or not body.IsA(UsdGeom.Sphere) or body.GetChildren()
                or not body.HasAPI(UsdPhysics.RigidBodyAPI) or not body.HasAPI(UsdPhysics.CollisionAPI)
                or not body.HasAPI(UsdPhysics.MassAPI)
                or body.GetAttribute("radius").Get() != FUEL_RADIUS_M
                or body.GetRelationship("material:binding:physics").GetTargets() != [foam.GetPath()]):
            raise ValueError(f"Unexpected FUEL geometry or binding at index {i}")
        mass = UsdPhysics.MassAPI(body)
        kg = mass.GetMassAttr().Get()
        if (kg != float(np.float32(FUEL_MASS_NOMINAL_KG))
                or mass.GetDiagonalInertiaAttr().HasAuthoredValueOpinion()):
            raise ValueError(f"Unexpected FUEL mass properties at index {i}")
        # Preserve the original solid sphere's analytic inertia. Otherwise
        # PhysX can recompute it from both overlapping shapes.
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.4 * kg * FUEL_RADIUS_M**2))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.))
        core = UsdGeom.Sphere.Define(stage, body.GetPath().AppendChild("Core"))
        core.CreateRadiusAttr(FUEL_CORE_RADIUS_M)
        core.MakeInvisible()
        prim = core.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=False).Set(
                body.GetAttribute(name).Get())
        if not UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics"):
            raise RuntimeError(f"Failed to bind core material at index {i}")


def check_chassis_height(height, slot, clock_s):
    """Reject solver launches before evaluating or updating from this rollout.

    The chassis origin is at carpet level. Normal BUMP crossings lift it
    about 0.15 m. This single-robot environment has no climbing mechanism.
    """
    if not np.isfinite(height) or height > .50:
        raise RuntimeError(f"Abnormal chassis height slot={slot} t={clock_s} z={height}")


def pan_contact(local):
    """Sphere overlap below the pan, including edges. This does not measure force."""
    from frc_rebuilt.competition_robot import BELLY_PAN_COLLIDER
    from frc_rebuilt.rules import FUEL_RADIUS_M
    half, center = BELLY_PAN_COLLIDER
    delta = local - center
    gap = np.maximum(np.abs(delta) - half, 0.)
    return (delta[..., 2] < -half[2]) & (np.sum(gap * gap, axis=-1) <= FUEL_RADIUS_M**2)


def record_mechanisms(log, controller, tick):
    """Sparse diagnostic from the existing sensor readback, outside the policy."""
    if controller._previous_local is None:
        return
    ids = np.flatnonzero(pan_contact(controller._previous_local)).tolist()
    phase = controller.intake_retry_phase
    previous = log[-1] if log else None
    if ids == (previous["pan_ids"] if previous else []) and phase == (
            previous["retry"] if previous else "idle"):
        return
    log.append(dict(t=tick, pan_ids=ids, retry=phase, load=len(controller.magazine),
                    queued=len(controller.intake_transit)))


def skirt_points(points):
    """Extend only the existing four compliant lips, keeping the intake clear."""
    pts = np.array(points, dtype=np.float32, copy=True)
    if (pts.ndim != 2 or pts.shape[1] != 3 or not len(pts)
            or not np.isfinite(pts).all()
            or not np.allclose([pts[:, 2].min(), pts[:, 2].max()], [.036, .065])):
        raise ValueError("Unexpected v8 lip geometry")
    pts[pts[:, 2] < .04, 2] = .004
    return pts


def author_fuel_skirt(stage, root):
    """Approximate a flexible sweep that bends over the rigid field surface.

    Only the four strips ignore the static CAD mesh. Wheel, bumper, pan,
    deployed intake and FUEL contacts with that mesh remain unchanged.
    Apply before cloning. No per-frame intervention or ball position edits.
    """
    from pxr import UsdPhysics, Vt
    field = stage.GetPrimAtPath(root + "/FieldCollision")
    if not field or not field.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError("Missing field collider for flexible skirt")
    for i in range(4):
        lip = stage.GetPrimAtPath(root + f"/Robot/CompetitionRobot/chassis/Underbody/Lip_{i}")
        if not lip or not lip.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError("Missing compliant lip collider")
        points = lip.GetAttribute("points")
        pts = skirt_points(points.Get())
        points.Set(Vt.Vec3fArray.FromNumpy(pts))
        pairs = UsdPhysics.FilteredPairsAPI.Apply(lip).CreateFilteredPairsRel()
        if not pairs.AddTarget(field.GetPath()):
            raise RuntimeError("Failed to author flexible skirt filter")


def lob_screens(spacing):
    """Catch high out-of-play passes beyond the CAD walls, above the tray rim."""
    if spacing < 23.6:
        raise ValueError("Insufficient spacing between field trays")
    for i, sign in enumerate((-1, 1)):
        yield f"high_end{i}", (0., 11.5*sign, 3.48), (11.6, .10, 3.5)
        yield f"high_side{i}", (11.5*sign, 0., 3.48), (.10, 11.4, 3.5)


def author_contacts(stage, root, spacing, *, lobs=False):
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, Gf
    field = stage.GetPrimAtPath(root + "/FieldCollision")
    # The single field-wide triangle mesh otherwise has an automatically
    # scaled envelope around fine CAD features, including the HUB fasteners.
    # Use the same contact shell as the separate TRENCH arm mesh.
    contact = PhysxSchema.PhysxCollisionAPI.Apply(field)
    contact.CreateContactOffsetAttr(.003)
    contact.CreateRestOffsetAttr(0.)
    boxes = list(tray_boxes(spacing))
    if lobs:
        boxes.extend(lob_screens(spacing))
    for name, center, half in boxes:
        cube = UsdGeom.Cube.Define(stage, root + "/CatchTray/" + name)
        cube.CreateSizeAttr(2.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*half))
        cube.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        contact = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        contact.CreateContactOffsetAttr(.003)
        contact.CreateRestOffsetAttr(0.)
