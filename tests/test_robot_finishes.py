"""CPU checks against the checked-in, split CAD geometry. No Isaac or USD."""

from types import SimpleNamespace

import numpy as np
import pytest

from frc_rebuilt import robot_finishes as rf
from frc_rebuilt.competition_robot import CAD_INTAKE_PIVOT, CAMERA_RIG, SPLIT_CAD_ASSETS
from frc_rebuilt.rollers import BED_PIVOT


def _cad(group):
    with np.load(SPLIT_CAD_ASSETS[group], allow_pickle=False) as data:
        return data["vertices"], data["faces"]


def _area(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


def test_sheet_material_has_contrast_without_tinting_the_hardware():
    black, silver, rubber, smoke = rf.FINISHES
    assert min(silver.rgb) > 10 * max(black.rgb)
    assert silver.metallic > black.metallic > rubber.metallic == smoke.metallic == 0.0
    assert smoke.roughness < silver.roughness < black.roughness < rubber.roughness
    assert all(m.opacity == 1.0 for m in (black, silver, rubber))
    assert 0.65 < (1.0 - smoke.opacity) ** 2 < 0.85
    assert max(smoke.rgb) < 0.06


def test_horizontal_wrap_is_tinted_and_both_posts_are_opaque():
    v, f = _cad("hopper_horizontal")
    material = rf.face_finishes("hopper_horizontal", v, f)
    t = v[f]
    wrap = t[material == rf.SMOKE]
    assert _area(wrap) == pytest.approx(1.987, abs=0.003)
    assert wrap.min(axis=(0, 1)) == pytest.approx((-0.08155, -0.34493, 0.18724), abs=0.0001)
    assert wrap.max(axis=(0, 1)) == pytest.approx((0.50033, 0.35040, 0.53281), abs=0.0001)
    for side in (-1, 1):
        post = (
            (t[:, :, 0] > 0.473)
            & (t[:, :, 0] < 0.498)
            & (side * t[:, :, 1] > 0.317)
            & (side * t[:, :, 1] < 0.342)
        ).all(axis=1)
        assert post.sum() > 100
        assert (material[post] == rf.SILVER).all()


def test_vertical_screens_include_both_sides_even_where_welded_to_the_frame():
    v, f = _cad("hopper_vertical")
    material = rf.face_finishes("hopper_vertical", v, f)
    smoke = v[f[material == rf.SMOKE]]
    rear = (abs(smoke[:, :, 0] + 0.15308) < 0.0016).all(axis=1)
    assert _area(smoke[rear]) == pytest.approx(0.1065, abs=0.001)
    for sign in (-1, 1):
        side = (sign * smoke[:, :, 1] > 0.33).all(axis=1)
        assert _area(smoke[side]) == pytest.approx(0.0655, abs=0.001)
    assert _area(smoke) == pytest.approx(0.2375, abs=0.001)


def test_material_selection_is_independent_of_vertex_and_face_order():
    v, f = _cad("hopper_vertical")
    labels = rf.face_finishes("hopper_vertical", v, f)
    rng = np.random.default_rng(21)
    vertex_order = rng.permutation(len(v))
    face_order = rng.permutation(len(f))
    reordered = np.argsort(vertex_order)[f[face_order, ::-1]]
    actual = rf.face_finishes("hopper_vertical", v[vertex_order], reordered)
    np.testing.assert_array_equal(actual, labels[face_order])


def _builder(monkeypatch, mesh):
    monkeypatch.setattr(rf, "_material", lambda sb, finish: finish)
    return SimpleNamespace(
        stage=None,
        _mesh=mesh,
        UsdGeom=SimpleNamespace(Xform=SimpleNamespace(Define=lambda stage, path: None)),
        UsdShade=SimpleNamespace(MaterialBindingAPI=SimpleNamespace(Apply=lambda prim: prim)),
    )


@pytest.mark.parametrize("group", SPLIT_CAD_ASSETS)
def test_visual_batches_preserve_geometry_and_apply_the_intake_pivot_once(monkeypatch, group):
    v, f = _cad(group)
    labels = rf.face_finishes(group, v, f)
    if group not in ("hopper_horizontal", "hopper_vertical"):
        assert rf.SMOKE not in labels
        assert {rf.BLACK, rf.RUBBER, rf.SILVER} == set(np.unique(labels))
    pivot = CAD_INTAKE_PIVOT if group == "intake" else None
    local = v - pivot if pivot is not None else v.copy()
    batches = []

    def mesh(path, points, color, *, faces):
        # This signature also rejects any attempt to create a collision shape.
        name = path.split("/")[-1]
        index = next(i for i, finish in enumerate(rf.FINISHES) if finish.name == name)
        assert color[-1] == rf.FINISHES[index].opacity
        np.testing.assert_array_equal(points[faces], local[f[labels == index]])

        def bind(finish):
            assert finish.name == name
            batches.append(len(faces))

        return SimpleNamespace(Bind=bind)

    builder = _builder(monkeypatch, mesh)
    rf.build_cad_visual(builder, "/Robot/CAD", group, v, f, pivot=pivot)
    assert sum(batches) == len(f)


def test_tilt_carries_three_complete_tubes_and_belts_without_fixed_duplicates(monkeypatch):
    v, f = _cad("hopper_base")
    labels = rf.face_finishes("hopper_base", v, f)
    batches = {}

    def mesh(path, points, color, *, faces):
        link, name = path.rsplit("/", 1)
        assert (link, name) not in batches
        batches[link, name] = points[faces] + (np.asarray(BED_PIVOT) if link == "/Tilt/CAD" else 0)
        return SimpleNamespace(Bind=lambda finish: None)

    rf.build_hopper_visual(_builder(monkeypatch, mesh), "/Fixed/CAD", v, f, "/Tilt/CAD", BED_PIVOT)
    moving = batches["/Tilt/CAD", rf.FINISHES[rf.SILVER].name]
    # Three 17-piece tube assemblies (including end fasteners), plus the
    # three narrow drive belts up to the fixed pivot shaft on the current CAD.
    assert len(moving) == 6662 + 6654 + 6652 + 3 * 38
    for x, z in ((.163974, .233297), (.097305, .222738), (.030636, .212178)):
        near = np.hypot(moving[:, :, 0] - x, moving[:, :, 2] - z) < .019
        sleeve = moving[near.all(axis=1)]
        assert sleeve[:, :, 1].min() == pytest.approx(-.29570, abs=.0001)
        assert sleeve[:, :, 1].max() == pytest.approx(.30117, abs=.0001)

    def ordered(triangles):
        flat = triangles.astype(np.float32).reshape(-1, 9)
        return flat[np.lexsort(flat.T)]

    # Undo the hinge translation, then compare triangle multisets per finish.
    for i, finish in enumerate(rf.FINISHES):
        pieces = [t for (_, name), t in batches.items() if name == finish.name]
        if pieces:
            np.testing.assert_array_equal(ordered(np.concatenate(pieces)), ordered(v[f[labels == i]]))
        else:
            assert not np.any(labels == i)


@pytest.mark.parametrize("name", CAMERA_RIG)
def test_camera_hardware_stays_behind_eye_and_inside_existing_envelope(name):
    spec = CAMERA_RIG[name]
    eye = np.array(spec["position"])
    direction = np.asarray(spec["direction"])
    direction /= np.linalg.norm(direction)
    center = np.array(spec["housing_center"])
    extents = np.array(spec["housing_half_extents"])
    pieces = {}
    for part, finish, triangles in rf.camera_visual_parts(spec):
        points = triangles.reshape(-1, 3)
        assert np.isfinite(points).all()
        # Stronger than checking the near clipping plane or a few central rays.
        assert ((points - eye) @ direction).max() < -0.010
        if part != "ShooterFoot":
            assert np.all(np.abs(points - center) <= extents + 1.0e-7)
        else:
            assert name == "shooter"
            assert np.all(points[:, 1] > 0.323)
            assert np.all(points[:, 0] <= -0.4227)
        a, b, c = triangles.transpose(1, 0, 2)
        assert np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1.0e-10)
        pieces[part] = points
    assert {"Glass", "Reflection", "FocusRing", "Socket", "Bolts"} <= pieces.keys()
    if name == "intake":
        assert min(p[:, 0].min() for p in pieces.values()) == pytest.approx(0.50033)
    elif name == "shooter":
        assert pieces["ShooterFoot"][:, 0].max() == pytest.approx(-0.4227972)
    else:
        assert np.abs(pieces["Mount"][:, 1]).min() == pytest.approx(0.345)


@pytest.mark.parametrize("name", CAMERA_RIG)
def test_glass_center_and_plane_match_the_optical_axis(name):
    spec = CAMERA_RIG[name]
    eye = np.asarray(spec["position"])
    direction = np.asarray(spec["direction"])
    direction /= np.linalg.norm(direction)
    glass = next(t for _, finish, t in rf.camera_visual_parts(spec) if finish == rf.LENS)
    points = np.unique(glass.reshape(-1, 3), axis=0)
    depth = (eye - points) @ direction
    # The lens has a retaining ring behind it and a blue reflection above it.
    assert np.all(np.isclose(depth, 0.015) | np.isclose(depth, 0.0146))
    front = points[np.isclose(depth, 0.0146)]
    lens_center = eye - 0.0146 * direction
    np.testing.assert_allclose(front.mean(axis=0), lens_center, atol=2.0e-7)
    np.testing.assert_allclose(np.linalg.norm(front - lens_center, axis=1), 0.0091, atol=1.0e-7)
