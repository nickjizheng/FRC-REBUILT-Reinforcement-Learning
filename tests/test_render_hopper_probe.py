import numpy as np
import pytest


def test_camera_and_fuel_move_as_one_rigid_frame():
    from scripts.rl.render_hopper_probe import placement
    local = np.array([[.3,.18,.37],[.1,-.16,.45]])
    row = dict(xyz=[1,2,.01], yaw=np.pi/2, time_s=5)
    world, eye, aim = placement(row, local)
    np.testing.assert_allclose(world, [[.82,2.3,.38],[1.16,2.1,.46]], atol=1e-6)
    assert np.linalg.norm(world[1]-world[0]) == pytest.approx(np.linalg.norm(local[1]-local[0]))
    assert eye[0] > aim[0]
    assert np.linalg.norm(world.mean(0)-aim) < .28


def test_tilt_leaves_depot_fuel_on_floor():
    from scripts.rl.render_hopper_probe import placement
    a = np.zeros((504,3))
    q = np.arange(48)
    a[360:408] = np.column_stack([q%6, q//6, np.full_like(q,.05,dtype=float)])
    t = .1
    c,s = np.cos(t), np.sin(t)
    local = a @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
    world, _, _ = placement(dict(yaw=.1,xyz=[.2,.2,.025],time_s=4.), local)
    np.testing.assert_allclose(world[360:408,2], .075, atol=1.e-6)


def test_request_preserves_actual_time_and_chamber_count():
    from scripts.rl.render_hopper_probe import plan
    rows = [dict(time_s=i/30, phase='settle', shots=0, load=90, magazine=list(range(90)))
            for i in range(5)]
    assert [s["frame"] for s in plan(rows)] == list(range(5))
    assert plan(rows)[-1]["load"] == 90
    rows[1]["load"] = 91
    with pytest.raises(ValueError):
        plan(rows)


def test_contact_patches_flatten_only_touching_sides_without_moving_centers():
    from scripts.rl.foam_surface import patches
    centers = np.array([[.03, -.29, .39], [.17, -.29, .39], [.20,.40,.4], [.1,0,.56]])
    saved = centers.copy()
    ids, offsets = patches(centers)
    assert set(ids) == {0, 1}
    np.testing.assert_array_equal(saved, centers)
    a,b = offsets + centers[ids,None,:]
    assert a[:,0].max() == pytest.approx(.10,abs=1e-5)
    assert b[:,0].min() == pytest.approx(.10,abs=1e-5)
    assert a[:,1].min() >= -.334001
    assert a[:,1].max() == pytest.approx(-.215, abs=1e-5)
    # The actual overboard center above remains outside and visible, with
    # no trajectory correction or clipping to the storage envelope.
    assert saved[2,1] == .40


def test_net_contact_contains_the_measured_high_front_ball():
    from scripts.rl.foam_surface import patches
    c = np.array([[.36,-.291,.569],[.375,.056,.544]])
    ids, offsets = patches(c)
    assert ids.tolist() == [0,1]
    pts = offsets + c[ids,None,:]
    assert np.all(pts[:,:,2] < .727 - .199*(pts[:,:,0]-.1892)/.3108)
    # Pressure on the rope side should not shrink the opposite face.
    assert np.allclose(offsets[:,:,2].min(1), -.075)
