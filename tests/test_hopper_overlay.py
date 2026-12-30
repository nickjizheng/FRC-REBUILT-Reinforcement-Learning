"""Physical envelope, deployment, and backwards compatibility of the intake."""
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from frc_rebuilt.rl import match_contacts


def test_larger_hopper_requires_explicit_activation(tmp_path, contact_assets):
    cfg = SimpleNamespace(template_usd=str(contact_assets/"base.usd"))
    spec = tmp_path/"match_repairs.json"
    spec.write_text(json.dumps({"version": 1, "template": "v11"}))
    contract = match_contacts.configure(tmp_path, cfg)
    assert cfg.large_hopper and cfg.pickup_clearance and cfg.fuel_skirt
    assert "hopper" in contract["overlay"]
    spec.write_text(json.dumps({"version": 1, "template": "v10"}))
    assert match_contacts.configure(tmp_path, cfg)["template"] == "v10"
    assert not cfg.large_hopper


def test_hopper_folds_under_trench_and_expands_without_a_front_gap():
    from frc_rebuilt.rl.hopper import corners, panels, measured_corners
    np.testing.assert_allclose(measured_corners(-.145, -.208), corners(0))
    np.testing.assert_allclose(measured_corners(0., 0.), corners(1))
    np.testing.assert_allclose(corners(0), [
        [.1892, -.35, .519], [.1892, .35, .519],
        [.355, -.35, .528], [.355, .35, .528]], atol=1e-6)
    roof = np.concatenate(panels()[:36]).reshape(-1, 3)
    assert roof[:, 2].min() > .695
    assert roof[:, 2].max() < .762
    front = panels()[-1].reshape(-1, 3)
    assert front[:, 2].min() <= .53 and front[:, 2].max() >= .72
    assert np.ptp(front[:, 1]) > .68
    assert front[:, 0].min() <= roof[:, 0].max() <= .525


def test_lower_roller_slope_feeds_rear_and_clears_pan():
    from frc_rebuilt.rl.hopper import deck
    from frc_rebuilt.rollers import ROLLERS
    centers = deck()
    assert set(centers) == {"bridge", "bed_0", "bed_1", "bed_2"}
    rollers = [r for r in ROLLERS if r.name in centers]
    crowns = [centers[r.name] + r.radius for r in rollers]
    assert .175 < min(crowns) <= max(crowns) < .22
    assert all(centers[r.name] - r.radius > .145 for r in rollers)
    assert np.all(np.diff(crowns) <= 0)


def test_training_usd_keeps_feed_open_and_preserves_the_shooter():
    Usd = pytest.importorskip("pxr.Usd")
    from frc_rebuilt.rl.hopper import author_hopper
    root = Path(__file__).parents[1]/"assets/rl"/match_contacts.GUARDED_TEMPLATE[0]
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/env").GetReferences().AddReference(str(root))

    def attr(path, name="points"):
        return np.array(stage.GetPrimAtPath("/env/Robot/CompetitionRobot/"+path).GetAttribute(name).Get())

    muzzle = attr("roller_launch_rear_body", "xformOp:translate")
    short = attr("chassis/NetCollisionCompact/C35")
    author_hopper(stage, "/env")
    np.testing.assert_array_equal(attr("roller_launch_rear_body", "xformOp:translate"), muzzle)
    np.testing.assert_array_equal(attr("chassis/NetCollisionCompact/C35"), short)
    rear = attr("chassis/CADMechanisms/HopperBase/Colliders/Wall_1")
    assert rear[:, 2].min() == pytest.approx(.335)
    # 6 mm across a 712 mm width failed GPU convex cooking on the laptop.
    assert np.ptp(rear[:, 0]) >= .0079
    assert -.183 < rear[:, 0].min() < rear[:, 0].max() < -.16
    for axle in ("bridge", "bed_0", "bed_1", "bed_2"):
        world = attr("roller_"+axle+"_body", "xformOp:translate")
        anchor = attr("joints/roller_"+axle, "physics:localPos0")
        np.testing.assert_allclose(world, anchor + attr("bed_tilt_body", "xformOp:translate"), atol=1e-6)
    # Transfer is the second, 2 inch upper roller. The throat still has
    # positive grip on a 150 mm ball without squeezing it below 130 mm.
    radius = attr("roller_transfer_body/rubber", "radius")
    assert radius == pytest.approx(.0254)
    upper = attr("roller_transfer_body", "xformOp:translate")
    crest = attr("roller_crest_body", "xformOp:translate")
    assert .130 < np.linalg.norm(upper-crest) - radius - .028 < .15
    np.testing.assert_allclose(upper, attr("joints/roller_transfer", "physics:localPos0")
        + attr("CADMechanisms/Intake", "xformOp:translate"), atol=1e-6)
