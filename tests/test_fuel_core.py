"""Offline checks for the opt-in deep-compression limit."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from frc_rebuilt.rl import match_contacts as contacts


ASSETS = Path(__file__).resolve().parents[1] / "assets/rl"


def test_v15_separates_rolling_contacts_from_foam_press(tmp_path, contact_assets):
    cfg = SimpleNamespace(template_usd=str(contact_assets / "env_template_contact.usd"))
    marker = tmp_path/"match_repairs.json"
    marker.write_text(json.dumps(dict(version=1, template="v15")))
    contract = contacts.configure(tmp_path, cfg)
    assert cfg.roller_contact and cfg.fuel_core and cfg.press_foam and not cfg.large_hopper
    assert contract["foam_n_per_m"] == 10000
    assert contract["foam_damping"] == 140 and contract["core_radius_m"] == .04
    assert (contract["roller_n_per_m"]+contract["foam_n_per_m"])/2 == 40000
    assert contract["roller_damping"] == 140
    assert contract["roller_groups"] == ["intake","transfer","bed","feed","launch"]
    expected = contacts.roller_paths("/Robot")
    assert len(set(expected)) == 24
    assert "/Robot/roller_bridge_body/rubber" in expected
    assert "/Robot/roller_launch_rear_body/rubber" in expected
    for version in ("v13","v10"):
        marker.write_text(json.dumps(dict(version=1, template=version)))
        previous = contacts.configure(tmp_path, cfg)
        assert not cfg.roller_contact and "roller_groups" not in previous


def test_roller_material_only_rebinds_rubber_and_verifies_teammates():
    Usd = pytest.importorskip("pxr.Usd")
    pytest.importorskip("pxr.PhysxSchema")
    from pxr import UsdShade, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(str(ASSETS / contacts.GUARDED_TEMPLATE[0]))
    contacts.author_press_foam(stage, "/env")
    robot = "/env/Robot/CompetitionRobot"
    mates = ["/env/Mate1", "/env/Mate2"]
    grip = stage.GetPrimAtPath("/env/PhysicsMaterials/Grip")
    contacts.author_roller_contact(stage, "/env")
    for mate in mates:
        stage.DefinePrim(mate).GetReferences().AddInternalReference(robot)
    contacts.verify_roller_contact(stage, "/env", mates)
    target = stage.GetPrimAtPath("/env/PhysicsMaterials/RollingContact")
    foam = stage.GetPrimAtPath("/env/PhysicsMaterials/FuelFoam")
    for prim in (foam, target):
        for attr in ("restitutionCombineMode", "dampingCombineMode"):
            assert prim.GetAttribute("physxMaterial:"+attr).Get() == "average"
    assert foam.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 10000.
    assert not grip.GetAttribute("physxMaterial:compliantContactStiffness").HasAuthoredValueOpinion()
    for attr in ("staticFriction", "dynamicFriction", "restitution"):
        assert target.GetAttribute("physics:"+attr).Get() == grip.GetAttribute("physics:"+attr).Get()
    for path in (robot, *mates):
        for name in contacts.roller_paths(path):
            roller = stage.GetPrimAtPath(name)
            assert roller.HasAPI(UsdPhysics.CollisionAPI)
            binding = UsdShade.MaterialBindingAPI(roller).ComputeBoundMaterial("physics")
            assert binding[0].GetPrim() == target
    bad = stage.GetPrimAtPath(contacts.roller_paths(mates[-1])[0])
    bad.GetRelationship("material:binding:physics").SetTargets([grip.GetPath()])
    with pytest.raises(RuntimeError, match="Detached roller contact"):
        contacts.verify_roller_contact(stage, "/env", mates)


def test_v14_preserves_damping_ratio_for_soft_surface(tmp_path, contact_assets):
    cfg = SimpleNamespace(template_usd=str(contact_assets / "env_template_contact.usd"))
    (tmp_path / "match_repairs.json").write_text('{"version":1,"template":"v14"}')
    contract = contacts.configure(tmp_path, cfg)
    assert cfg.fuel_core and cfg.press_foam and not cfg.large_hopper
    assert contract["foam_n_per_m"] == 11500.
    assert contract["foam_damping"] == pytest.approx(140*(11500/40000)**.5, rel=.005)
    Usd = pytest.importorskip("pxr.Usd")
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(str(ASSETS / contacts.GUARDED_TEMPLATE[0]))
    contacts.author_press_foam(stage, "/env", cfg.preserve_damping_ratio)
    contacts.author_fuel_cores(stage, "/env")
    foam = stage.GetPrimAtPath("/env/PhysicsMaterials/FuelFoam")
    assert foam.GetAttribute("physxMaterial:compliantContactStiffness").Get() == contract["foam_n_per_m"]
    assert foam.GetAttribute("physxMaterial:compliantContactDamping").Get() == contract["foam_damping"]
    (tmp_path / "match_repairs.json").write_text('{"version":1,"template":"v13"}')
    contacts.configure(tmp_path, cfg)
    assert not cfg.preserve_damping_ratio


def test_deep_limit_is_isolated_to_v13(tmp_path, contact_assets):
    cfg = SimpleNamespace(template_usd=str(contact_assets / "env_template_contact.usd"))
    for version in ("v13", "v12", "v10"):
        (tmp_path / "match_repairs.json").write_text(
            json.dumps(dict(version=1, template=version)))
        contract = contacts.configure(tmp_path, cfg)
        assert cfg.fuel_skirt and cfg.pickup_clearance and not cfg.large_hopper
        assert cfg.press_foam == (version != "v10")
        assert cfg.fuel_core == (version == "v13")
        if version == "v13":
            assert contract["core_radius_m"] == .04
            assert contract["overlay"] == "fuel_skirt_retry_clearance_foam_core_v1"
        else:
            assert "core_radius_m" not in contract and "core" not in contract["overlay"]


def test_core_preserves_existing_504_bodies_and_shallow_contacts():
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdPhysics, UsdShade, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(str(ASSETS / contacts.GUARDED_TEMPLATE[0]))
    balls = stage.GetPrimAtPath("/env/Fuel").GetChildren()
    assert len(balls) == 504
    contacts.author_press_foam(stage, "/env")
    before = [(b.GetAttribute("xformOp:translate").Get(), b.GetAttribute("physics:mass").Get())
              for b in balls]
    assert not balls[0].GetChildren()
    contacts.author_fuel_cores(stage, "/env")
    if hasattr(UsdPhysics, "LoadUsdPhysicsFromRange"):
        # The Windows USD range parser intermittently faults when processing
        # the 1,008 shapes in parallel. Only serialize this offline inspection.
        from pxr import Work
        workers = Work.GetConcurrencyLimit()
        try:
            Work.SetConcurrencyLimit(1)
            parsed = UsdPhysics.LoadUsdPhysicsFromRange(stage, ["/env/Fuel"])
        finally:
            Work.SetConcurrencyLimit(workers)
        bodies = parsed[UsdPhysics.ObjectType.RigidBody][1]
        shapes = parsed[UsdPhysics.ObjectType.SphereShape][1]
        assert len(bodies) == 504 and len(shapes) == 1008
        for b in bodies:
            assert b.isValid and b.rigidBodyEnabled and not b.filteredCollisions
            assert set(b.collisions) == {b.primPath, b.primPath.AppendChild("Core")}
        assert all(s.isValid and s.collisionEnabled and not s.filteredCollisions for s in shapes)
    foam = stage.GetPrimAtPath("/env/PhysicsMaterials/FuelFoam")
    assert foam.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 10000.
    for ball, (where, mass) in zip(balls, before, strict=True):
        assert ball.GetAttribute("xformOp:translate").Get() == where
        assert ball.GetAttribute("physics:mass").Get() == mass
        assert ball.GetAttribute("radius").Get() == .075
        inertia = ball.GetAttribute("physics:diagonalInertia").Get()
        assert tuple(inertia) == pytest.approx((.4 * mass * .075**2,) * 3)
        assert tuple(ball.GetAttribute("physics:centerOfMass").Get()) == (0., 0., 0.)
        assert UsdShade.MaterialBindingAPI(ball).ComputeBoundMaterial("physics")[0].GetPrim() == foam
        core, = ball.GetChildren()
        assert core.HasAPI(UsdPhysics.CollisionAPI) and not core.HasAPI(UsdPhysics.RigidBodyAPI)
        assert not core.HasAPI(UsdPhysics.MassAPI)
        assert not core.HasAPI(UsdPhysics.FilteredPairsAPI)
        assert UsdGeom.Imageable(core).ComputeVisibility() == "invisible"
        assert not UsdGeom.Xformable(core).GetOrderedXformOps()
        radius = core.GetAttribute("radius").Get()
        assert radius == .04
        assert radius + core.GetAttribute("physxCollision:contactOffset").Get() < .075 - .0127
        material = UsdShade.MaterialBindingAPI(core).ComputeBoundMaterial("physics")[0].GetPrim()
        assert material != foam and material.GetAttribute("physics:restitution").Get() == 0.
        assert not material.GetAttribute("physxMaterial:compliantContactStiffness").HasAuthoredValueOpinion()


def test_core_requires_matching_field():
    Usd = pytest.importorskip("pxr.Usd")
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(str(ASSETS / contacts.GUARDED_TEMPLATE[0]))
    with pytest.raises(ValueError):
        contacts.author_fuel_cores(stage, "/env")
    contacts.author_press_foam(stage, "/env")
    stage.GetPrimAtPath("/env/Fuel/Fuel_503").SetActive(False)
    with pytest.raises(ValueError):
        contacts.author_fuel_cores(stage, "/env")
