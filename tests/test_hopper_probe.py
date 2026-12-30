"""The isolated benchmark counts measured balls and keeps intake transit separate."""
import numpy as np
import pytest
from scripts.rl import hopper_probe as hp


def test_bay_sets_approach_after_crossing_the_bump():
    near, far = hp.return_targets(1.52), hp.return_targets(2.98)
    assert near == [(1.52, -1.92), (1.52, -5.74)]
    assert far[:-1] == near and far[-1] == (2.98, -5.74)
    with pytest.raises(ValueError):
        hp.return_targets(5.5)


def test_press_calibration_applies_only_to_original_foam(tmp_path, contact_assets):
    from types import SimpleNamespace
    from frc_rebuilt.rl import match_contacts
    cfg = SimpleNamespace(template_usd=contact_assets/"base.usd")
    spec = tmp_path/"match_repairs.json"
    spec.write_text('{"version":1,"template":"v12"}')
    version = match_contacts.configure(tmp_path,cfg)
    assert not cfg.large_hopper and cfg.fuel_skirt and cfg.pickup_clearance
    assert cfg.press_foam and version["foam_n_per_m"] == 10000.
    spec.write_text('{"version":1,"template":"v10"}')
    match_contacts.configure(tmp_path,cfg)
    assert not cfg.press_foam


def test_original_geometry_and_radius_are_unchanged():
    Usd = pytest.importorskip("pxr.Usd")
    from frc_rebuilt.rl import match_contacts
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(
        str(hp.ROOT/"assets/rl"/match_contacts.GUARDED_TEMPLATE[0]))
    fuel = stage.GetPrimAtPath("/env/PhysicsMaterials/FuelFoam")
    match_contacts.author_press_foam(stage,"/env")
    assert fuel.GetAttribute("physxMaterial:compliantContactStiffness").Get() == 10000.
    assert fuel.GetAttribute("physxMaterial:compliantContactDamping").Get() == 140.
    assert stage.GetPrimAtPath("/env/Fuel/Fuel_012").GetAttribute("radius").Get() == .075
    top = stage.GetPrimAtPath("/env/Robot/CompetitionRobot/roller_transfer_body/rubber")
    assert top.GetAttribute("radius").Get() == pytest.approx(.033)


@pytest.mark.parametrize("passes", [1, 2])
def test_supply_is_separated_and_clear_of_the_reset_robot(passes):
    a = hp.carpet(360, .075, passes)
    gap = np.linalg.norm(a[:, None] - a[None, :], axis=2)
    np.fill_diagonal(gap, 99)
    assert gap.min() > .155
    assert np.min(np.hypot(a[:, 0]+3.18, a[:, 1]-.96)) > .85


def test_empty_and_loaded_probes_distinguish_late_entries_from_retention():
    def row(phase, ids):
        return dict(phase=phase, time_s=1., load=len(ids), magazine=ids, transit=[12, 13],
                    xyz=[1,2,3], enabled=True, retry="idle", roller_mps={"transfer":[2.,-1.]})
    for initial in ([], [33]):
        report = hp.summary([row("start", initial), row("fill1", initial+[1,2]),
                             row("settle", initial+[1,3])])
        assert report["retained"] == len(initial)+2
        assert report["new_retained"] == 2
        assert report["retained_from_peak"] == len(initial)+1
        assert report["unique_throat_ids"] == 2
        assert report["retained_ids"] == sorted(initial+[1,3])
