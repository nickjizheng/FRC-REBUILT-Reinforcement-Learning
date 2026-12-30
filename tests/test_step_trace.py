from types import SimpleNamespace

import numpy as np


def test_trace_is_opt_in_and_bounded_across_retries(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step
    out=tmp_path/"run"
    out.mkdir()
    pos=np.arange(9,dtype=np.float32).reshape(3,3)
    pos.flags.writeable=False
    slot=SimpleNamespace(router=SimpleNamespace(_previous_positions=pos,pending={1:None},released=4))
    env=SimpleNamespace(slots=[slot],fuel_per_env=3)
    driver=SimpleNamespace(phase="collect",points=SimpleNamespace(load=2,shots=7))
    x=np.zeros((1,30),np.float32)
    u=np.ones((1,7),np.float32)
    x.flags.writeable=False
    u.flags.writeable=False
    assert start_trace(out,env,17) is None
    root=tmp_path/"run-audit"/"step_traces"
    root.mkdir(parents=True)
    trace=start_trace(out,env,17)
    for t in range(42):
        record_step(trace,t,env.slots,[driver],x,u)
    disk=np.load(trace.filename,allow_pickle=False)
    assert len(disk)==40 and disk[1,0]["tick"]==41 and disk[2,0]["tick"]==2
    np.testing.assert_array_equal(disk[1,0]["fuel"],pos)
    assert disk[1,0]["released"]==4 and disk[1,0]["pending"]==1
    another=start_trace(out,env,17)
    assert trace.filename!=another.filename
    assert np.all(another["tick"]==-1)
    slot.router._previous_positions=None
    record_step(another,0,env.slots,[driver],x,u)
    assert np.isnan(another[0,0]["fuel"]).all()
    assert another[0,0]["tick"]==0
    assert x.sum()==0 and u.sum()==7
    assert np.all(trace[1,0]["fuel"]==pos)
    del trace,another


def test_trace_measures_actual_tilt_and_intake_joint_for_stuck_frames(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step
    (tmp_path/"run-audit"/"step_traces").mkdir(parents=True)
    c=SimpleNamespace(chassis_pose=lambda: ([.1, .2, .125], [.8, .6, 0., 0.]),
                      _mechanism_indices={"intake_fold":1},
                      articulation=SimpleNamespace(get_joint_positions=lambda: [0., .4]),
                      _np=np.asarray)
    slot=SimpleNamespace(router=SimpleNamespace(_previous_positions=None,pending={},released=0),
                         controller=c)
    env=SimpleNamespace(slots=[slot],fuel_per_env=3)
    driver=SimpleNamespace(phase="return",points=SimpleNamespace(load=59,shots=0))
    trace=start_trace(tmp_path/"run",env,1)
    for tick in (0,40):
        if tick:
            slot.controller=None
        record_step(trace,tick,[slot],[driver],np.zeros((1,7)),np.zeros((1,7)))
        row=trace[0,0]
        if not tick:
            np.testing.assert_allclose(row["chassis_wxyz"], [.8,.6,0.,0.])
            np.testing.assert_allclose([row["height_m"],row["intake_rad"]],[.125,.4])
        else:
            assert np.isnan(row["chassis_wxyz"]).all()
            assert np.isnan(row["height_m"]) and np.isnan(row["intake_rad"])
        assert row["tick"]==tick


def _physical_fields():
    slots, drivers = [], []
    for i in range(2):
        xyz = np.full((3, 3), i, dtype=np.float32)
        controller = SimpleNamespace(
            chassis_pose=lambda i=i: ([1+i, -2, .1], [.8, .6, 0., 0.]),
            _mechanism_indices=dict(intake_fold=3, horizontal_retract=0,
                                    vertical_lower=1, shooter_lower=2),
            articulation=SimpleNamespace(get_joint_positions=lambda: [.1, .2, .3, .4]),
            _np=np.asarray)
        slots.append(SimpleNamespace(
            controller=controller,
            router=SimpleNamespace(_previous_positions=xyz-10, pending={}, released=2),
            fuel=SimpleNamespace(get_world_poses=lambda xyz=xyz: (xyz, None))))
        drivers.append(SimpleNamespace(phase="shoot", points=SimpleNamespace(
            load=12, shots=93+i, goals=89+i)))
    return (SimpleNamespace(slots=slots, fuel_per_env=3), drivers,
            np.zeros((2, 30), np.float32),
            np.linspace(-1, 1, 14, dtype=np.float32).reshape(2, 7))


def test_shared_fuel_is_read_once_each_tick_for_all_robots(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step
    (tmp_path/"run-audit"/"full_physics").mkdir(parents=True)
    env, drivers, state, actions = _physical_fields()
    trace=start_trace(tmp_path/"run",env,11)
    calls=[]
    def poses():
        calls.append(1)
        return np.full((3,3),len(calls),dtype=np.float32),None
    env.slots[1].fuel=env.slots[0].fuel
    env.slots[0].fuel.get_world_poses=poses
    for t in range(2):
        record_step(trace,t,env.slots,drivers,state,actions)
        assert np.all(trace.frames[t]["fuel"]==t+1)
    assert len(calls)==2


def test_physical_archive_uses_live_positions_and_keeps_the_ring_independent(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step, finish_trace
    run, audit = tmp_path/"run", tmp_path/"run-audit"
    ring, archive = audit/"step_traces", audit/"full_physics"
    ring.mkdir(parents=True)
    archive.mkdir()
    env, drivers, state, actions = _physical_fields()
    state.flags.writeable = actions.flags.writeable = False
    trace = start_trace(run, env, 37)
    for tick in range(1599):
        env.slots[0].fuel.get_world_poses()[0][1, 2] = tick
        record_step(trace, tick, env.slots, drivers, state, actions)
    env.slots[0].fuel.get_world_poses()[0][1, 2] = 1599
    finish_trace(trace, 1599, env.slots, drivers, state)
    path, = archive.glob("seed_37_*.npy")
    frames = np.load(path, allow_pickle=False)
    assert frames.shape == (1600, 2)
    np.testing.assert_array_equal(frames["tick"], np.arange(1600)[:,None].repeat(2, axis=1))
    np.testing.assert_array_equal(frames["fuel"][:,0,1,2], np.arange(1600))
    assert (frames["fuel"][:,1] == 1).all()
    np.testing.assert_array_equal(frames["action"][123], actions)
    assert np.isnan(frames["action"][-1]).all()
    sample = frames[-1, 1]
    np.testing.assert_allclose(sample["chassis_xyz"], [2.,-2.,.1])
    np.testing.assert_allclose(sample["chassis_wxyz"], [.8,.6,0.,0.])
    np.testing.assert_allclose([sample[k] for k in ("intake_rad", "horizontal_retract",
                                                   "vertical_lower", "shooter_lower")], [.4,.1,.2,.3])
    assert sample["goals"] == 90 and sample["shots"] == 94 and sample["phase"] == "shoot"
    small = np.load(ring/path.name, allow_pickle=False)
    assert small.shape == (40, 2) and small["tick"].max() == 1598
    assert (small["fuel"][:,0] == -10).all() and "action" not in small.dtype.names
    del trace


def test_full_capture_without_ring_retries_and_failure_isolated(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step, finish_trace
    archive = tmp_path/"run-audit"/"full_physics"
    archive.mkdir(parents=True)
    env, drivers, state, actions = _physical_fields()
    trace = start_trace(tmp_path/"run", env, 9)
    record_step(trace, 0, env.slots, drivers, state, actions)
    first, = archive.glob("seed_9_*.npy")
    env.slots[1].fuel.get_world_poses = lambda: (np.full((3,3),np.nan), None)
    record_step(trace, 1, env.slots, drivers, state, actions)
    finish_trace(trace, 2, env.slots, drivers, state)
    rows = np.load(first, allow_pickle=False)
    assert (rows["tick"][0] == 0).all() and (rows["tick"][1:] == -1).all()
    trace = start_trace(tmp_path/"run", env, 9)
    assert len(list(archive.glob("seed_9_*.npy"))) == 2
    assert not (archive.parent/"step_traces").exists()
    del trace


def test_finish_noop_without_full_capture_and_archive_failure_keeps_ring(tmp_path, monkeypatch):
    from scripts.rl.step_trace import start_trace, record_step, finish_trace
    ring = tmp_path/"run-audit"/"step_traces"
    ring.mkdir(parents=True)
    run = tmp_path/"run"
    env, drivers, state, actions = _physical_fields()
    finish_trace(None, 1, env.slots, drivers, state)
    legacy = start_trace(run, env, 4)
    finish_trace(legacy, 1, env.slots, drivers, state)
    assert (legacy["tick"] == -1).all()
    archive = ring.parent/"full_physics"
    archive.mkdir()
    original = np.lib.format.open_memmap
    def fail_archive(path, *args, **kwargs):
        if str(archive) in str(path):
            raise OSError("disk full")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(np.lib.format, "open_memmap", fail_archive)
    trace = start_trace(run, env, 5)
    record_step(trace, 0, env.slots, drivers, state, actions)
    assert (trace["tick"][0] == 0).all()
    del legacy, trace


def test_capture_preserves_fuel_if_optional_extension_joint_is_absent(tmp_path):
    from scripts.rl.step_trace import start_trace, record_step
    archive = tmp_path/"run-audit"/"full_physics"
    archive.mkdir(parents=True)
    env, drivers, state, actions = _physical_fields()
    del env.slots[0].controller._mechanism_indices["horizontal_retract"]
    trace = start_trace(tmp_path/"run", env, 18)
    record_step(trace, 0, env.slots, drivers, state, actions)
    row = np.load(next(archive.glob("*.npy")), allow_pickle=False)[0]
    assert (row["tick"] == 0).all() and np.isfinite(row["fuel"]).all()
    assert np.isnan(row[0]["horizontal_retract"])
    assert np.isfinite(row[0]["intake_rad"]) and np.isfinite(row[1]["horizontal_retract"])
    del trace
