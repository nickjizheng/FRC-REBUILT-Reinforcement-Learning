"""FE-2026 rev B dimensions from the actual collision triangles and tag planes."""
import numpy as np
import pytest

from frc_rebuilt import official_field as cad
from frc_rebuilt import field_map
from frc_rebuilt.field_map import OccupancyGrid


def test_raster_checks_whole_cell_against_circular_footprint(monkeypatch):
    # The center of [0.9, 1.0]² is clear but its corner is only sqrt(.2²+.2²)
    # from the mount. One cell farther along X the closest point is sqrt(.3²+.2²).
    monkeypatch.setattr(field_map, "_obstacle_rects", lambda: [(1.2, 1.3, 1.2, 1.3)])
    grid = OccupancyGrid(resolution=0.1, robot_radius=0.32, bounds=(0, 2, 0, 2))
    assert not grid.is_free(0.95, 0.95)
    assert grid.is_free(0.85, 0.95)
    assert not grid.is_free(0.85, 1.25)  # still blocked alongside the mount


def test_missing_cache_selects_only_requested_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(cad, "CACHE", tmp_path / "first.npz")
    monkeypatch.setenv("FRC_FIELD", "auto")
    with pytest.warns(RuntimeWarning, match="legacy"):
        assert cad.active_cache() is None
    monkeypatch.setenv("FRC_FIELD", "legacy")
    assert cad.active_cache() is None
    monkeypatch.setenv("FRC_FIELD", "official")
    with pytest.raises(FileNotFoundError, match="import_first_field"):
        cad.active_cache()
    monkeypatch.setenv("FRC_FIELD", "offical")
    with pytest.raises(ValueError, match="FRC_FIELD"):
        cad.active_cache()


def test_wrong_cad_revision_rejected(tmp_path):
    path = tmp_path / "field.npz"
    np.savez(path, version=cad.CACHE_VERSION, step_sha256="unknown")
    with pytest.raises(ValueError, match="Rebuild"):
        cad.OfficialField.load(path)
    with pytest.raises(ValueError, match="Rebuild"):
        cad.obstacle_rects(path)


@pytest.fixture(scope="module")
def field():
    if not cad.CACHE.exists():
        pytest.skip("Optional FIRST STEP cache missing")
    return cad.OfficialField.load(cad.CACHE)


@pytest.fixture(scope="module")
def ray(field):
    # Cast axis-aligned rays in the drawing's units. This catches a swapped
    # coordinate axis, incorrect instance transform or a filled-in HUB opening.
    triangles = field.points[field.contact_mesh()] / 0.0254
    lo, hi = triangles.min(1), triangles.max(1)

    def hits(x, y, axis=2):
        i, j = [k for k in range(3) if k != axis]
        mask = (lo[:, i] <= x) & (hi[:, i] >= x) & (lo[:, j] <= y) & (hi[:, j] >= y)
        a, b, c = triangles[mask].transpose(1, 0, 2)
        b, c = b - a, c - a
        det = b[:, i] * c[:, j] - b[:, j] * c[:, i]
        with np.errstate(all="ignore"):
            u = ((x - a[:, i]) * c[:, j] - (y - a[:, j]) * c[:, i]) / det
            v = (b[:, i] * (y - a[:, j]) - b[:, j] * (x - a[:, i])) / det
            inside = (u >= 0) & (v >= 0) & (u + v <= 1)
            return np.sort((a[:, axis] + u * b[:, axis] + v * c[:, axis])[inside])

    return hits


def test_welded_perimeter_and_both_open_hubs(ray):
    assert np.min(np.abs(ray(66.66, 13.53, axis=1))) * 2 == pytest.approx(651.22, abs=0.005)
    assert np.min(np.abs(ray(35.33, 11.55, axis=0))) * 2 == pytest.approx(317.688, abs=0.001)
    for side in (-1, 1):
        center_y = side * 143.5
        assert ray(0.1, center_y).max() < 40  # no solid cap over the funnel
        rim = ray(center_y, 71.99, axis=0)
        assert np.min(np.abs(rim)) * 2 == pytest.approx(41.73, abs=0.02)


def test_four_trenches_and_bumps(ray, monkeypatch):
    monkeypatch.setenv("FRC_FIELD", "official")
    grid = OccupancyGrid()
    for side in (-1, 1):
        for lane in (-1, 1):
            assert ray(123.25 * lane, 143.54 * side)[2] == pytest.approx(22.25, abs=0.001)
            low, high = [ray(53.36 * lane, y * side).max() for y in (132, 143.1)]
            assert (high - low) / 11.1 == pytest.approx(np.tan(np.deg2rad(15)), abs=0.001)
            assert grid.is_free(3.36 * lane, 3.645 * side)
            path = field_map.plan_path(
                grid, (3.36 * lane, 4.9 * side), (3.36 * lane, 2.5 * side)
            )
            assert path and all(lane * x > 3.0 for x, _ in path)
            assert not grid.is_free(2.6 * lane, 3.645 * side)  # solid trench support
            assert grid.is_free(1.5 * lane, 3.645 * side)      # drive over bump
            assert not grid.is_free(0.0, 3.645 * side)


def test_only_trench_beams_use_the_small_contact_margin(field):
    from unittest.mock import Mock
    from frc_rebuilt.isaac_scene import SceneBuilder

    scene = Mock(official_field=field, debug_colliders=False, stats={})
    floor, beams = Mock(), Mock()
    scene._mesh.side_effect = (floor, beams)
    SceneBuilder.build_field_collisions(scene)
    scene.PhysxSchema.PhysxCollisionAPI.Apply.assert_called_once_with(beams)
    api = scene.PhysxSchema.PhysxCollisionAPI.Apply.return_value
    api.CreateContactOffsetAttr.assert_called_once_with(.003)
    api.CreateRestOffsetAttr.assert_called_once_with(0.)

    ground, overhead = scene._mesh.call_args_list
    assert ground.kwargs["collision"] and overhead.kwargs["collision"]
    triangles = overhead.args[1][overhead.kwargs["faces"]]
    assert len(triangles) + len(ground.kwargs["faces"]) == field.collision_faces
    assert triangles[:, :, 2].min() == pytest.approx(.56515, abs=.0001)
    for side in (-1, 1):
        for lane in (-1, 1):
            beam = triangles[
                (triangles[:, 0, 0] * lane > 0) & (triangles[:, 0, 1] * side > 0)
            ]
            # Triangles at the underside span the whole 50.34 in opening.
            bottom = beam[np.isclose(beam[:, :, 2], .56515).all(axis=1)]
            assert (lane * bottom[:, :, 0]).min() <= 2.7189
            assert (lane * bottom[:, :, 0]).max() >= 3.9975


def test_mesh_indices_light_panels_and_tag_planes(field):
    for name, _, points, faces in field.meshes():
        assert faces.min() >= 0 and faces.max() < len(points), name
    for side in ("red", "blue"):
        assert sum(name.startswith(side + "_") for name in field.names) == 4
    assert "ink" in field.names
    with np.load(cad.CACHE) as data:
        poses = data["tag_poses"]
    assert poses.shape == (32, 6)
    # Sheet 11 uses the blue alliance wall / scoring table corner as origin.
    u = poses[:, 1] / 0.0254 + 325.61125
    v = 158.84375 - poses[:, 0] / 0.0254
    np.testing.assert_allclose(
        np.c_[u, v, poses[:, 2] / 0.0254][[0, 8, 16, 25, 31]],
        [[467.64, 292.31, 35], [492.88, 144.84, 44.25], [183.59, 25.37, 35],
         [158.34, 158.84, 44.25], [0.32, 164.47, 21.75]],
        atol=0.0051,
    )


def test_fuel_inventory_and_separation(field):
    balls = field.fuel
    assert len(balls) == 504
    assert np.all(np.abs(balls[:360, 1]) < 1)
    assert np.all(np.abs(balls[360:408, 1]) > 7)
    assert np.all(np.abs(balls[408:456, 1]) < 1)
    assert np.all(balls[456:, 2] > 0.7)
    distances = np.linalg.norm(balls[:, None] - balls[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert distances.min() >= 0.14999

def test_tag_ink_covers_each_border_and_is_excluded_from_contact(field):
    _, _, points, faces = next(m for m in field.meshes() if m[0] == "ink")
    _, _, start, end = field.groups[list(field.names).index("ink")]
    assert not field.collision_mask[start:end].any()
    centers = points[faces].mean(1)
    pitch = .0254 * 6.5 / 8
    total = 0
    patterns = set()
    for pose in field.tag_poses:
        center, normal = np.split(pose, 2)
        local = centers - center
        nearby = local[(np.linalg.norm(local, axis=1) < .12) & (abs(local @ normal) < .0002)]
        assert nearby @ normal == pytest.approx(.00015, abs=1.e-6)
        basis = np.column_stack((np.cross([0, 0, 1], normal), [0, 0, 1]))
        tiles = frozenset(map(tuple, np.floor(nearby @ basis / pitch).astype(int) + 4))
        border = {(x, y) for x in range(8) for y in range(8) if x in (0, 7) or y in (0, 7)}
        assert tiles.issuperset(border) and 2 * len(tiles) == len(nearby)
        patterns.add(tiles)
        total += len(nearby)
    assert len(patterns) == 32
    assert total == len(faces)
