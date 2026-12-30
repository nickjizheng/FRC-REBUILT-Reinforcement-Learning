"""Sensor-only CPU fixtures. The fields deliberately use opposite wheel directions."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from frc_rebuilt.swerve import MODULE_ORDER, WHEEL_RADIUS_M
from scripts.rl.match_motion_audit import MatchMotionAudit, analyze


def setup_pair():
    positions = np.zeros((2, 9))
    rates = np.zeros_like(positions)
    rates[:, 4:8] = np.array([[20.], [-20.]])
    positions[1, :4] = np.pi
    goal = NS(joint_positions=positions.copy(), joint_velocities=rates.copy())
    links = np.zeros((2, 4, 7))
    links[..., 6] = 1.
    links[..., 2] = WHEEL_RADIUS_M
    links[0, :, 2] += .025
    links[1, :, 0] = 17.
    batch = NS(body_names=['wheel_'+k for k in MODULE_ORDER],
               get_applied_actions=lambda: goal, _physics_view=NS(get_link_transforms=lambda:links))
    slots = []
    for i in range(2):
        art = NS(_b=batch, _i=i, _origin=np.array([17.*i, 0., 0.]),
                 get_joint_positions=lambda i=i:positions[i], get_joint_velocities=lambda i=i:rates[i])
        ctrl = NS(chassis_pose=lambda: (np.array([0, 0, 0.]), [1., 0., 0., 0.]),
                  articulation=art, _drive_indices=dict(zip(MODULE_ORDER,range(4, 8))),
                  _steer_indices=dict(zip(MODULE_ORDER,range(4))), _mechanism_indices={"intake_fold":8},
                  storage_target=.02, storage_position=.2, intake_running=False, intake_on=False,
                  _driver_field_velocity=np.array([1.,0.]), _driver_omega=0.,
                  magazine=[0], _feed=False, shots_fired=0)
        # Ignore onboard IDs even if a cached coordinate still appears near the pan.
        fuel = np.array([[0.,0.,.06], [.10,0.,.065], [.20,0.,.4], [2.,3.,.06]])
        fuel.setflags(write=False)
        slots.append(NS(controller=ctrl, router=NS(_previous_positions=fuel),
                        dumping=False, dump_started_this_step=False))
    fields=[NS(phase="return", events=[dict(t=0,kind="escape")]) for _ in slots]
    state=np.zeros((2,30),np.float32)
    state[:,3]=1.
    state[:,8]=.125
    command=np.array([[1.,0.,0.,-1.,1.,-1.,-1.]]*2)
    return slots, fields, state, command


def test_fault_tail_keeps_only_completed_steps_and_does_not_publish(tmp_path):
    slots, fields, state, cmd=setup_pair()
    slots[0].controller._mechanism_indices['horizontal_retract']=8
    audit=MatchMotionAudit()
    target=tmp_path/'fault_tail.npz'
    assert audit.save_fault_tail(target)==0
    assert not target.exists()
    for tick in range(44):
        audit.before(tick,slots,fields,state,cmd)
        slots[0].controller.articulation.get_joint_positions()[8]=-tick*.001
        audit.after(tick,slots,state)
    audit.before(44,slots,fields,state,cmd)
    assert audit.save_fault_tail(target)==40
    with np.load(target,allow_pickle=False) as z:
        assert not z['complete'].item()
        np.testing.assert_array_equal(z['tick'],np.arange(4,44))
        assert z['horizontal_retract'][-1,0]==pytest.approx(-.043)
        assert np.isnan(z['horizontal_retract'][-1,1])
        assert z['chassis_wxyz'].shape==(40,2,4)
    with pytest.raises(FileExistsError):
        audit.save_fault_tail(target)
    with pytest.raises(ValueError):
        audit.save(tmp_path/'motion.npz')
    assert not (tmp_path/'motion.npz').exists()


def test_step_uses_post_actuation_and_signed_wheel_measurements(tmp_path):
    slots, fields, state, command = setup_pair()
    audit = MatchMotionAudit()
    state.setflags(write=False)
    command.setflags(write=False)
    audit.before(0, slots, fields, state, command)
    slots[0].controller.articulation.get_joint_velocities()[4:] = 14.
    slots[1].dumping = True
    audit.after(0, slots, state)
    slots[0].controller.articulation.get_joint_velocities()[4:] = -77.
    dest = tmp_path/'test.npz'
    summary = audit.save(dest)
    assert json.loads(json.dumps(summary, allow_nan=False)) == analyze(dest)
    with np.load(dest, allow_pickle=False) as archive:
        np.testing.assert_allclose(archive['wheel_rad_s'][0,:,0], [14., -20.])
        np.testing.assert_allclose(archive['wheel_target_rad_s'][0,:,0], [20., -20.])
        np.testing.assert_allclose(archive['steer_rad'][0,:,0], [0., np.pi])
        np.testing.assert_allclose(archive['wheel_clearance_m'][0,:,0], [.025,0.], atol=1.e-6)
        assert archive['fuel_under_pan'][0].tolist() == [1,1]
        assert archive['storage_override'][0].tolist() == [True,True]
        assert archive['dumping'][0].tolist() == [False,True]
        assert archive['drive_blocked_dump'][0].tolist() == [False,True]
        assert archive['request'].shape==(1,2,7)
        assert archive['driver'][0,0].tolist()==[1.,0.,0.]
    assert summary['fields'][0]['escapes_truncated']==1
    assert not command.flags.writeable and not state.flags.writeable


def test_same_strong_drive_stalled_vs_moving(tmp_path):
    slots,fields,state,cmd=setup_pair()
    audit=MatchMotionAudit()
    for t in range(60):
        audit.before(t, slots, fields, state, cmd)
        state[1,0]+=.1/8
        state[1,4]=.25
        audit.after(t, slots, state)
    s=audit.save(tmp_path/'pair.npz')
    assert s['ticks']==60
    pinned,healthy=s['fields']
    assert pinned['stalled_s']==pytest.approx(6.)
    assert pinned['escapes']==1 and pinned['escapes_moved']==0
    assert pinned['stalls'][0]['wheels_above_5mm_fraction']==1.
    assert pinned['stalls'][0]['median_wheel_surface_mps']==pytest.approx(20*WHEEL_RADIUS_M)
    assert healthy['escapes_moved']==1 and healthy['stalled_s']==0
    assert healthy['median_wheel_twist_error_mps']==pytest.approx(abs(20*WHEEL_RADIUS_M-1.))


def test_masked_waits_and_new_pickups_do_not_count_as_stalled(tmp_path):
    slots,fields,state,cmd=setup_pair()
    fields[0].phase='shoot'
    fields[1].phase='collect'
    audit=MatchMotionAudit()
    for t in range(25):
        audit.before(t,slots,fields,state,cmd)
        if t%5==3:
            state[1,8]+=.125
        audit.after(t,slots,state)
    report=audit.save(tmp_path/'wait.npz')
    assert all(q['stalled_s']==0 for q in report['fields'])


def test_missing_instrumentation_is_unknown_and_partial_tick_is_never_published(tmp_path):
    slots, fields, state, cmd=setup_pair()
    for slot in slots:
        slot.controller.articulation=NS()
        slot.router._previous_positions=None
    trace=MatchMotionAudit()
    trace.before(0,slots,None,state,cmd)
    with pytest.raises(ValueError):
        trace.save(tmp_path/'partial.npz')
    with pytest.raises(ValueError):
        trace.after(1,slots,state)
    trace.after(0,slots,state)
    with pytest.raises(ValueError):
        trace.before(2,slots,fields,state,cmd)
    report=trace.save(tmp_path/'result.npz')
    json.dumps(report, allow_nan=False)
    with np.load(tmp_path/'result.npz',allow_pickle=False) as data:
        assert np.isnan(data['wheel_clearance_m']).all()
        assert np.isnan(data['wheel_rad_s']).all()
        assert (data['fuel_under_pan']==-1).all()
    assert report['fields'][0]['median_wheel_twist_error_mps'] is None


def test_link_clearance_distinguishes_chassis_and_link_conventions(tmp_path):
    slots,fields,state,cmd=setup_pair()
    batch=slots[0].controller.articulation._b
    transforms=batch._physics_view.get_link_transforms()
    # 90 degrees around X turns a cylinder onto its flat end.
    transforms[1,0,3:7]=[2**-.5,0.,0.,2**-.5]
    # In the first slot, yaw the chassis 90 degrees clockwise and use a
    # world point that's under the rear of the offset pan only after rotation.
    slots[0].controller.chassis_pose=lambda:([0.,0.,0.],[2**-.5,0.,0.,-2**-.5])
    slots[0].router._previous_positions=np.array([[0.,0.,.04],[0., .41, .08]])
    slots[1].router._previous_positions=np.array([[0.,0.,.2],[.1,0.,WHEEL_RADIUS_M]])
    trace=MatchMotionAudit()
    trace.before(0,slots,fields,state,cmd)
    trace.after(0,slots,state)
    trace.save(tmp_path/'pose.npz')
    with np.load(tmp_path/'pose.npz',allow_pickle=False) as rows:
        assert rows['fuel_under_pan'][0,0]==1
        assert rows['tilt_deg'][0,0]==pytest.approx(0.)
        assert rows['wheel_clearance_m'][0,1,0]==pytest.approx(WHEEL_RADIUS_M-.0225)
        np.testing.assert_allclose(rows['wheel_centers_m'][0,1,0],[0.,0.,WHEEL_RADIUS_M])
        assert rows['fuel_tire_gap_m'][0,1,0]==pytest.approx(.1 - WHEEL_RADIUS_M - .075)


def test_phase_transitions_and_yaw_wrap_are_not_artificial_stalls(tmp_path):
    slots,fields,state,cmd=setup_pair()
    state[:,3]=-1.
    trace=MatchMotionAudit()
    for t in range(20):
        fields[0].phase='return' if t<10 else 'exit'
        trace.before(t,slots,fields,state,cmd)
        state[:,2]=(-1.)**t*.005
        trace.after(t,slots,state)
    a,b=trace.save(tmp_path/'p.npz')['fields']
    assert a['stalled_s']==0
    assert b['stalled_s']==2.
    with pytest.raises(FileExistsError):
        trace.save(tmp_path/'p.npz')


def test_console_reports_each_trace_independently(tmp_path, capsys, monkeypatch):
    from scripts.rl.match_motion_audit import main
    slots,fields,state,cmd=setup_pair()
    trace=MatchMotionAudit()
    trace.before(0,slots,fields,state,cmd)
    trace.after(0,slots,state)
    for name in ['pair2','pair1']:
        trace.save(tmp_path/(name+'.npz'))
    monkeypatch.setattr('sys.argv',['audit',str(tmp_path)])
    main()
    results=[json.loads(s) for s in capsys.readouterr().out.splitlines()]
    assert [r['path'] for r in results]==[str(tmp_path/'pair1.npz'),str(tmp_path/'pair2.npz')]
    assert all(r['ticks']==1 and len(r['fields'])==2 for r in results)
