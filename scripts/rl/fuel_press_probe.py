"""Dead-weight diametral compression of isolated v8 FUEL in Isaac at 240 Hz.

Run with the local Isaac interpreter and --out <new-file>.json. The default
GPU solver follows benchmark_dynamics. Use --cpu for the training backend.
Each free ball and its vertical slider start tangent to both rigid platens.
After reset only gravity and contact act. The loads are independent trials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from frc_rebuilt.rollers import PHYSICS_HZ
from frc_rebuilt.rules import FUEL_DIAMETER_M, FUEL_MASS_NOMINAL_KG
from frc_rebuilt.rl.match_contacts import GUARDED_TEMPLATE

G, THICKNESS = 9.81, .030
TARGET_MM = 12.7
REFERENCE_N = (39.1, 69.8)


def reading(stiffness, damping, load, samples):
    """Average final samples. Check drift and measured reaction separately."""
    if not np.isfinite(samples).all():
        raise RuntimeError("Nonfinite compression readback")
    gap, center, reaction = samples.mean(axis=0)
    stroke = (FUEL_DIAMETER_M - gap) * 1000
    span = np.ptp(samples[:, 0]) * 1000
    return dict(stiffness=stiffness, damping=damping, applied_N=load,
                reaction_N=float(reaction), gap_mm=float(gap * 1000),
                compression_mm=float(stroke), span_mm=float(span),
                lower_overlap_mm=float(1000 * (FUEL_DIAMETER_M/2 - center)),
                upper_overlap_mm=float(1000 * (FUEL_DIAMETER_M/2 + center - gap)),
                settled=bool(0 < center < gap < FUEL_DIAMETER_M and span <= .25),
                load_verified=bool(abs(reaction - load) <= .02 * load))


def force_at_target(rows):
    """Interpolate only between verified, settled measurements."""
    pairs = sorted((r["reaction_N"], r["compression_mm"]) for r in rows
                   if r["settled"] and r["load_verified"])
    if len(pairs) < 2:
        return None
    force, mm = map(np.asarray, zip(*pairs))
    if not mm[0] <= TARGET_MM <= mm[-1] or np.any(np.diff(mm) <= 0):
        return None
    return float(np.interp(TARGET_MM, mm, force))


def cases(stiffness, damping):
    # Two contacts act in series. Use a linear estimate only to choose extra
    # weights that bracket the target, never to report measured compression.
    for k in stiffness:
        middle = (k * TARGET_MM/1000 - FUEL_MASS_NOMINAL_KG * G) / 2
        for load in sorted({*REFERENCE_N, sum(REFERENCE_N)/2, .80*middle, 1.20*middle}):
            yield k, damping, load


def build(stage, trials, template):
    from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

    src = Sdf.Layer.FindOrOpen(str(template))
    dst = stage.GetRootLayer()
    fuel, material = "/World/Fuel/Fuel_000", "/World/PhysicsMaterials/FuelFoam"

    def plate(path, x, z, size):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(x, 0., z))
        cube.AddScaleOp().Set(Gf.Vec3f(size, .32, THICKNESS))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateRestOffsetAttr(0.)
        collision.CreateContactOffsetAttr(.003)
        return prim

    # Binary-exact half-metre spacing and an independent lower plate for
    # each station keep every sphere far away from any edge or neighbor.
    for i, (k, damping, load) in enumerate(trials):
        x = (i - len(trials)//2) * .5
        plate(f"/World/Base_{i:03}", x, -THICKNESS/2, .32)
        top = plate(f"/World/Top_{i:03}", x, FUEL_DIAMETER_M + THICKNESS/2, .32)
        UsdPhysics.RigidBodyAPI.Apply(top)
        UsdPhysics.MassAPI.Apply(top).CreateMassAttr(load/G)
        guide = PhysxSchema.PhysxRigidBodyAPI.Apply(top)
        guide.CreateLockedPosAxisAttr(3)  # X, Y
        guide.CreateLockedRotAxisAttr(7)  # X, Y, Z
        guide.CreateSleepThresholdAttr(0.)
        PhysxSchema.PhysxContactReportAPI.Apply(top).CreateThresholdAttr(0.)

        path, mat = f"/World/Ball_{i:03}", f"/World/Foam_{i:03}"
        if not Sdf.CopySpec(src, fuel, dst, path) or not Sdf.CopySpec(src, material, dst, mat):
            raise RuntimeError("Could not copy the reference FUEL and foam material")
        ball = stage.GetPrimAtPath(path)
        binding = ball.GetRelationship("material:binding:physics")
        if (binding.GetTargets() != [Sdf.Path(material)]
                or not np.isclose(ball.GetAttribute("radius").Get(), FUEL_DIAMETER_M/2)
                or not np.isclose(ball.GetAttribute("physics:mass").Get(), FUEL_MASS_NOMINAL_KG)):
            raise RuntimeError("Unexpected v8 FUEL geometry, mass or binding")
        ball.RemoveProperty("material:binding")  # No visual look dependency.
        binding.SetTargets([Sdf.Path(mat)])
        ball.GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, 0., FUEL_DIAMETER_M/2))
        foam = PhysxSchema.PhysxMaterialAPI(stage.GetPrimAtPath(mat))
        spring = foam.GetCompliantContactStiffnessAttr()
        damper = foam.GetCompliantContactDampingAttr()
        if (spring.Get(), damper.Get()) != (40000., 140.) or foam.GetCompliantContactAccelerationSpringAttr().Get():
            raise RuntimeError("Unexpected v8 compliant material")
        spring.Set(k)
        damper.Set(damping)


def run(args, template):
    import omni.usd
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.prims import RigidPrim
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
    from frc_rebuilt.rl.vec_env import configure_gpu_solver
    from scripts.rl.benchmark_dynamics import runtime

    trials = list(cases(args.stiffness, args.damping))
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.Xform.Define(stage, "/World")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(G)
    api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateTimeStepsPerSecondAttr(PHYSICS_HZ)
    api.CreateEnableCCDAttr(True)
    build(stage, trials, template)
    sim = SimulationContext(physics_dt=1/PHYSICS_HZ, rendering_dt=1/60, stage_units_in_meters=1.)
    if not args.cpu:
        configure_gpu_solver(sim.get_physics_context())
    sim.reset()
    try:
        top = RigidPrim("/World/Top_.*", name="plates", track_contact_forces=True,
                        disable_stablization=False, reset_xform_properties=False)
        ball = RigidPrim("/World/Ball_.*", name="fuel", reset_xform_properties=False)
        top.initialize()
        ball.initialize()
        backend = runtime(SimpleNamespace(sim=sim, stage=stage))
        print("PRESS_SOLVER", backend, flush=True)
        if (backend["gpu"] != (not args.cpu) or backend["hz"] != 240 or not backend["readback"]
                or backend["solver"] != "TGS" or top.count != len(trials) or ball.count != len(trials)):
            raise RuntimeError("Unexpected press scene or backend")
        x = (np.arange(len(trials)) - len(trials)//2) * .5
        ti = np.argsort(top.get_world_poses()[0][:, 0])
        bi = np.argsort(ball.get_world_poses()[0][:, 0])
        steps = round(args.seconds * PHYSICS_HZ)
        tail = np.empty((PHYSICS_HZ//2, len(trials), 3))
        for tick in range(steps):
            sim.step(render=False)
            if tick >= steps - len(tail):
                p = top.get_world_poses()[0][ti]
                b = ball.get_world_poses()[0][bi]
                if max(np.hypot(pos[:, 0] - x, pos[:, 1]).max() for pos in (p, b)) > .005:
                    raise RuntimeError("Plate or FUEL moved off the compression axis")
                force = top.get_net_contact_forces(dt=1/PHYSICS_HZ)[ti, 2]
                tail[tick-steps] = np.stack((p[:, 2] - THICKNESS/2, b[:, 2], force), axis=1)
        rows = [reading(*trial, tail[:, i]) for i, trial in enumerate(trials)]
        estimates = {}
        for k in args.stiffness:
            group = [r for r in rows if r["stiffness"] == k]
            estimate = force_at_target(group)
            estimates[str(k)] = estimate
            print("PRESS", k, "N_at_12.7mm", estimate, "load_N/mm",
                  [(round(r["applied_N"], 2), round(r["compression_mm"], 3),
                    r["settled"] and r["load_verified"]) for r in group], flush=True)
        return dict(backend=backend, template_sha256=GUARDED_TEMPLATE[1], seconds=steps/PHYSICS_HZ,
                    average_last_s=.5, mass_kg=FUEL_MASS_NOMINAL_KG, diameter_m=FUEL_DIAMETER_M,
                    target_mm=TARGET_MM, reference_N=REFERENCE_N, force_at_target_N=estimates, rows=rows)
    finally:
        sim.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    # The original material needs a ~31 kg helper weight for the upper
    # bracket. That slider was still oscillating by ~5 mm after two seconds.
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--stiffness", nargs="+", type=float, default=[40000, 6000, 8000, 10000, 12000, 16000, 20000])
    parser.add_argument("--damping", type=float, default=140.)
    args = parser.parse_args()
    if (args.out.exists() or not 1 <= args.seconds <= 60 or not 0 <= args.damping <= 2000
            or not all(2000 <= k <= 100000 for k in args.stiffness)):
        parser.error("Provide a fresh output JSON path and valid test settings")
    args.out = args.out.resolve()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    template = ROOT / "assets/rl" / GUARDED_TEMPLATE[0]
    with template.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != GUARDED_TEMPLATE[1]:
            raise ValueError("Unexpected v8 reference template digest")
    sys.argv = sys.argv[:1]
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, disable_viewport_updates=True,
                             width=320, height=180, extra_args=["--/physics/physxDispatcher=true",
                             "--/persistent/physics/numThreads=4"]))
    try:
        report = run(args, template)
        with args.out.open("x") as out:
            json.dump(report, out, indent=2, allow_nan=False)
        print("PRESS_SAVED", args.out, flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
