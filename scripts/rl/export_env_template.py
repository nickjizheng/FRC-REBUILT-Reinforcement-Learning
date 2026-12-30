"""Milestone 1: export the procedurally-built scene as a reusable USD asset.

Isaac Lab clones env templates from USD; our scene is built procedurally by
SceneBuilder.  This bridges the two: build once, export to USD, and verify the
exported layer reloads with the robot articulation, FUEL, colliders, and camera
rig intact. The exported asset is the input for the vectorized DirectRLEnv.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Leave both archived contact templates intact.
OUT = PROJECT_ROOT / "assets" / "rl" / "env_template_contact_v8.usd"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-fuel", type=int, default=504)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp({"headless": True})
    report: dict[str, object] = {"out": str(args.out), "max_fuel": args.max_fuel}
    try:
        import omni.usd

        from frc_rebuilt.isaac_scene import SceneBuilder
        from frc_rebuilt.rollers import ROLLERS
        from frc_rebuilt.competition_robot import CAMERA_PRIM_PATHS, CHASSIS_COM_M, ROBOT_ROOT_PATH
        from frc_rebuilt.net_suspension import SUPPORTS

        ctx = omni.usd.get_context()
        ctx.new_stage()
        stage = ctx.get_stage()
        stats = SceneBuilder(stage, max_fuel=args.max_fuel, articulated_robot=True).build()
        report["build_stats"] = {
            k: stats[k]
            for k in ("fuel_bodies", "robot_visual_triangles", "robot_chassis_colliders", "physics_contract", "powered_rollers", "first_welded_field", "visible_triangles", "static_collision_triangles", "robot_camera_rig_revision")
            if k in stats
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        # Strip the singleton PhysicsScene + lighting so the template is pure
        # per-env content, and set /World as the default prim so it can be
        # referenced/cloned under each env root.  The vectorized benchmark
        # supplies one shared PhysicsScene + dome light for all clones.
        for _singleton in ("/World/PhysicsScene", "/World/Lights"):
            if stage.GetPrimAtPath(_singleton):
                stage.RemovePrim(_singleton)
        _world = stage.GetPrimAtPath("/World")
        if _world:
            stage.SetDefaultPrim(_world)
        stage.GetRootLayer().Export(str(args.out))
        report["export_bytes"] = args.out.stat().st_size
        print(f"EXPORT_OK {args.out} ({report['export_bytes']:,} bytes)", flush=True)

        # ---- verify: open the exported layer on a fresh stage and inventory it
        from pxr import Usd, UsdGeom, UsdPhysics

        vstage = Usd.Stage.Open(str(args.out))
        prims = list(vstage.Traverse())
        articulations = [
            p.GetPath().pathString
            for p in prims
            if p.HasAPI(UsdPhysics.ArticulationRootAPI)
        ]
        cameras = [
            p.GetPath().pathString for p in prims if p.IsA(UsdGeom.Camera)
        ]
        fuel = [
            p for p in prims
            if p.GetName().startswith("Fuel_") and p.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        joints = {p.GetName() for p in prims if p.IsA(UsdPhysics.RevoluteJoint)}
        missing_motors = sorted(({r.joint for r in ROLLERS} | {"hood_pitch", "bed_tilt"}) - joints)
        suspension = {p.GetName() for p in prims if p.IsA(UsdPhysics.PrismaticJoint)}
        if "throat_gate" not in suspension:
            missing_motors.append("throat_gate")
        missing_supports = sorted({s.name for s in SUPPORTS} - suspension)
        report["verify"] = {
            "missing_net_supports": missing_supports,
            "missing_actuators": missing_motors,
            "total_prims": len(prims),
            "articulation_roots": articulations,
            "camera_count": len(cameras),
            "camera_paths": cameras,
            "fuel_rigid_bodies": len(fuel),
        }
        chassis = vstage.GetPrimAtPath(ROBOT_ROOT_PATH + "/chassis")
        com = UsdPhysics.MassAPI(chassis).GetCenterOfMassAttr().Get()
        rails = [p for p in prims if p.GetName().startswith("Lip_")
                 and p.HasAPI(UsdPhysics.CollisionAPI) and p.GetParent().GetParent() == chassis]
        report["verify"].update(underbody_rails=len(rails), chassis_com=list(com))
        ok = (len(rails) == 4 and all(abs(a-b) < 1e-6 for a,b in zip(com, CHASSIS_COM_M))
              and len(articulations) == 1 and set(cameras) == set(CAMERA_PRIM_PATHS.values())
              and not missing_motors and not missing_supports
              and len(fuel) == stats["fuel_bodies"] == args.max_fuel)
        report["verify"]["reload_ok"] = ok
        print("VERIFY " + json.dumps(report["verify"], indent=2), flush=True)
        print("EXPORT_TEMPLATE_DONE " + ("OK" if ok else "INCOMPLETE"), flush=True)

        args.out.with_suffix(".report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        if not ok:
            raise RuntimeError(f"Template reload failed: {report['verify']}")
    except Exception as exc:
        print(f"EXPORT_TEMPLATE_FAILED {exc!r}", flush=True)
        import omni.kit.app
        omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
