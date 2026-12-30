"""Read-only 10 Hz drive diagnostics, outside both policy and reward paths.

Record after action selection and before env.step, then call after() with the
next observation. No Kit callbacks, scene edits, additional clock steps or
contact sensor creation. Each row includes the *last* actuator targets and
measurements for that tick, not all three 30 Hz commands. Wheel clearance is
relative to z=0, not to ramps or obstacles. Cached FUEL positions can lag by a
controller interval. Neither clearance nor geometric proximity measures force.

Run with python -m scripts.rl.match_motion_audit path.npz [directory ...].
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from frc_rebuilt.rl.spec import decode_policy_actions
from frc_rebuilt.swerve import MODULE_ORDER, WHEEL_RADIUS_M

VERSION = 1
HZ = 10
WIDTH_HALF = .0225
FUEL_RADIUS = .075
# These are the nominal belly-pan and bumper dimensions in the v6 template.
PAN_CENTER = (-.100, 0., .090)
PAN_HALF = (.340, .330, .012)
# An absent sensor must never stop a rollout or silently become a zero reading.
_UNAVAILABLE = (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError)


def _numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def _rotation(wxyz):
    """World from body. Controller pose quaternions are scalar-first."""
    q = np.asarray(wxyz, dtype=float)
    n = np.linalg.norm(q)
    if q.shape != (4,) or not .99 < n < 1.01:
        raise ValueError("Invalid chassis quaternion")
    w,x,y,z = q / n
    return np.array(((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
                     (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
                     (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))))


def _wheel_geometry(links, origin):
    """PhysX link poses use xyzw, unlike the controller. Axle is local Y."""
    key = links[:,3:7]
    n = np.linalg.norm(key, axis=1)
    if not np.isfinite(links).all() or not np.all(np.abs(n-1.) < .01):
        raise ValueError("Unavailable wheel transform")
    x, y, z, w = (key/n[:,None]).T
    axis = np.stack((2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)),axis=1)
    centers = links[:,:3] - origin
    vertical = axis[:,2]
    clearance = (centers[:,2] - WIDTH_HALF*np.abs(vertical)
                 - WHEEL_RADIUS_M*np.sqrt(np.maximum(0.,1.-vertical**2)))
    return centers, axis, clearance


def _batched_reads(art):
    """One getter per batched buffer. An unavailable getter stays unavailable."""
    result = {}
    try:
        batch = art._b
    except AttributeError:
        return result
    try:
        actions = batch.get_applied_actions()
        result['goals'] = (_numpy(actions.joint_positions), _numpy(actions.joint_velocities))
    except _UNAVAILABLE:
        pass
    try:
        indices = [batch.body_names.index('wheel_'+k) for k in MODULE_ORDER]
        result['links'] = _numpy(batch._physics_view.get_link_transforms())[:,indices]
    except _UNAVAILABLE:
        pass
    return result


def _fuel_snapshot(row, i, slot, pose, rotation, wheel):
    # Use only the existing router cache. Never advance the router, query its
    # ledgers for labels or trigger a fresh simulator FUEL read.
    cache = slot.router._previous_positions
    if cache is None:
        return
    pts = np.asarray(cache)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.isfinite(pts).all():
        return
    delta = pts - pose
    near = np.einsum('ij,ij->i', delta, delta) < 1.2**2
    # Exclude carried FUEL from the geometric screen. IDs stay local.
    carried = np.asarray(list(slot.controller.magazine), dtype=int)
    if len(carried) and (min(carried) < 0 or max(carried) >= len(near)):
        return
    near[carried] = False
    local = delta[near] @ rotation
    row['fuel_near'][i] = len(local)
    d = local - PAN_CENTER
    row['fuel_under_pan'][i] = np.sum(
        (np.abs(d[:,0]) <= PAN_HALF[0]) & (np.abs(d[:,1]) <= PAN_HALF[1])
        & (d[:,2] <= 0) & (d[:,2] >= -.2))
    if not len(local):
        return
    gap = np.linalg.norm(np.maximum(np.abs(d)-PAN_HALF,0.),axis=1)-FUEL_RADIUS
    row['fuel_pan_gap_m'][i] = gap.min()
    if wheel is not None:
        centers, axis, _ = wheel
        rel = pts[near,None,:] - centers
        along = np.einsum('nwi,wi->nw', rel, axis)
        radial = np.linalg.norm(rel - along[...,None]*axis, axis=2)
        # Exterior distance to a finite cylinder minus the ball radius.
        row['fuel_tire_gap_m'][i] = np.hypot(
            np.maximum(0., np.abs(along)-WIDTH_HALF),
            np.maximum(0., radial-WHEEL_RADIUS_M)).min(axis=0) - FUEL_RADIUS


def _record_end(row, i, slot, cache):
    c = slot.controller
    art = c.articulation
    row['dumping'][i] = bool(getattr(slot,'dumping',False))
    row['drive_blocked_dump'][i] = row['dumping'][i] and not row['deadband'][i]
    row['dump_started'][i] = bool(getattr(slot,'dump_started_this_step',False))
    row['dump_aborted'][i] = bool(getattr(slot,'dump_aborted_this_step',False))
    row['dump_completed'][i] = bool(getattr(slot,'dump_completed_this_step',False))
    row['intake_on'][i] = c.intake_on
    row['intake_running'][i] = c.intake_running
    row['feeding'][i] = c._feed
    row['intake_override'][i] = bool(c.intake_on) != row['requested_switches'][i,0]
    row['storage_position'][i] = c.storage_position
    row['storage_target'][i] = c.storage_target
    row['storage_override'][i] = (c.storage_target > .5) != row['requested_switches'][i,1]
    row['shots'][i] = c.shots_fired
    row['slewed'][i] = (*c._driver_field_velocity,c._driver_omega)
    try:
        steers = [c._steer_indices[k] for k in MODULE_ORDER]
        drives = [c._drive_indices[k] for k in MODULE_ORDER]
        position = _numpy(art.get_joint_positions())
        row['steer_rad'][i] = position[steers]
        row['wheel_rad_s'][i] = _numpy(art.get_joint_velocities())[drives]
        if 'goals' in cache:
            pos, vel = cache['goals']
            row['steer_target_rad'][i] = pos[art._i,steers]
            row['wheel_target_rad_s'][i] = vel[art._i,drives]
        for key in ('intake_fold','horizontal_retract','vertical_lower'):
            if key in c._mechanism_indices:
                row[key][i] = position[c._mechanism_indices[key]]
    except _UNAVAILABLE:
        pass
    wheel = None
    try:
        if 'links' in cache:
            wheel = _wheel_geometry(cache['links'][art._i],art._origin)
            row['wheel_centers_m'][i],row['wheel_axis'][i],row['wheel_clearance_m'][i] = wheel
    except _UNAVAILABLE:
        pass
    try:
        pos, quat = c.chassis_pose()
        rot = _rotation(quat)
        row['height_m'][i] = pos[2]
        row['chassis_wxyz'][i] = quat
        row['tilt_deg'][i] = np.degrees(np.arccos(np.clip(rot[2,2],-1.,1.)))
        _fuel_snapshot(row,i,slot,pos,rot,wheel)
    except _UNAVAILABLE:
        pass


def _pose(state):
    return np.stack((8*state[:,0],8*state[:,1],np.arctan2(state[:,2],state[:,3])),axis=1)


class MatchMotionAudit:
    """One physical rollout. before and after are synchronous observer calls."""
    def __init__(self):
        self._rows = []
        self._pending = None

    def before(self, tick, slots, fields, proprio, commands):
        n = len(slots)
        if not n or tick != len(self._rows) or self._pending is not None:
            raise ValueError('Expected a new sequential pre-step')
        if self._rows and len(self._rows[-1]['phase']) != n:
            raise ValueError('Slot count changed during a rollout')
        state = np.asarray(proprio)
        requested = np.array(commands,dtype=np.float32,copy=True)
        if requested.shape!=(n,7) or len(state)!=n:
            raise ValueError('Inconsistent field batch')
        decoded = decode_policy_actions(requested)
        fields = [None]*n if fields is None else fields
        if len(fields)!=n:
            raise ValueError('Inconsistent drivers')
        phase = np.array([getattr(d,'phase','probe') for d in fields],dtype='U16')
        escape = np.array([any(event.get('kind')=='escape' and event.get('t')==tick
                               for event in reversed(getattr(d,'events',[])[-5:])) for d in fields])
        self._pending = dict(
            phase=phase, escape=escape, request=requested, driver=decoded.driver,
            deadband=np.max(np.abs(decoded.driver),axis=1)<=.03,
            requested_switches=np.stack((decoded.intake_on,decoded.storage_extended,
                                         decoded.shoot_blue,decoded.ferry),axis=1),
            pose_before=_pose(state), load_before=np.rint(state[:,8]*8).astype('i2'))

    def after(self, tick, slots, proprio):
        row = self._pending
        n = len(slots)
        if (row is None or tick != len(self._rows) or len(row['phase']) != n
                or len(proprio) != n):
            raise ValueError('Expected matching post-step')
        state = np.asarray(proprio)
        row.update(pose_after=_pose(state), load_after=np.rint(state[:,8]*8).astype('i2'),
                   velocity=(state[:,4:7]*np.array([4.,4.,6.],dtype='f4')))
        for key in ('intake_on','intake_running','feeding','intake_override','storage_override',
                    'dumping','drive_blocked_dump','dump_started','dump_aborted','dump_completed'):
            row[key] = np.zeros(n,dtype=bool)
        for key in ('fuel_under_pan','fuel_near','shots'):
            row[key] = np.full(n,-1,dtype='i2')
        for key in ('storage_target','storage_position','intake_fold','horizontal_retract',
                    'vertical_lower','height_m','tilt_deg','fuel_pan_gap_m'):
            row[key] = np.full(n,np.nan,dtype='f4')
        row['slewed'] = np.full((n,3),np.nan,dtype='f4')
        for key in ('wheel_rad_s','steer_rad','steer_target_rad','wheel_target_rad_s',
                    'wheel_clearance_m','fuel_tire_gap_m','chassis_wxyz'):
            row[key] = np.full((n,4),np.nan,dtype='f4')
        for key in ('wheel_centers_m','wheel_axis'):
            row[key] = np.full((n,4,3),np.nan,dtype='f4')
        cache = _batched_reads(slots[0].controller.articulation)
        for i,slot in enumerate(slots):
            _record_end(row,i,slot,cache)
        self._rows.append(row)
        self._pending = None

    def save_fault_tail(self, path):
        """Save the last 40 completed transitions after an exception, for diagnosis only.

        The post-step joints at tick t align with the pre-step trace at t+1.
        Never sample a damaged simulator or include a pending transition here.
        """
        rows=self._rows[-40:]
        if not rows:
            return 0
        keys=('phase','pose_after','height_m','chassis_wxyz','velocity',
              'horizontal_retract','vertical_lower','intake_fold','storage_position',
              'storage_target','wheel_centers_m','wheel_axis','wheel_rad_s','slewed',
              'fuel_under_pan','fuel_near','load_after','tilt_deg')
        data={k:np.stack([row[k] for row in rows]) for k in keys}
        with Path(path).open('xb') as f:
            np.savez_compressed(f,version=VERSION,module_order=MODULE_ORDER,complete=False,
                                tick=np.arange(len(self._rows)-len(rows),len(self._rows)),**data)
        return len(rows)

    def save(self, path):
        """Write complete transitions, without any pickled arrays."""
        if not self._rows or self._pending is not None:
            raise ValueError('No complete rollout to save')
        data={k:np.stack([row[k] for row in self._rows]) for k in self._rows[0]}
        result=_summary(data)
        with Path(path).open('xb') as f:
            np.savez_compressed(f, version=VERSION, module_order=MODULE_ORDER,
                                tick=np.arange(len(self._rows)), **data)
        return result



def _median(values):
    a = np.asarray(values)
    good = a[np.isfinite(a)]
    return round(float(np.median(good)), 7) if len(good) else None


def _fraction(condition,valid):
    return round(float(np.mean(condition[valid])),5) if np.any(valid) else None


def _stall_intervals(d, effort, ticks=12):
    """Union of same-phase 1.2 s windows of sustained drive with little response."""
    n = len(effort)
    if n < ticks:
        return []
    allowed = ((d['phase'] != 'shoot') & ~d['dumping'] & ~d['deadband']
               & (d['load_after'] <= d['load_before']))
    xy = np.vstack((d['pose_before'][:,:2],d['pose_after'][-1,:2]))
    yaw = np.unwrap(np.r_[d['pose_before'][:,2],d['pose_after'][-1,2]])
    windows = np.lib.stride_tricks.sliding_window_view
    stable = windows(allowed,ticks).all(axis=1)
    stable &= (windows(d['phase'],ticks) == d['phase'][:n-ticks+1,None]).all(axis=1)
    stable &= np.linalg.norm(np.ptp(windows(xy,ticks+1,axis=0),axis=2),axis=1) < .15
    stable &= np.ptp(windows(yaw,ticks+1),axis=1) < .2
    stable &= np.median(windows(effort,ticks),axis=1) >= .5
    intervals = []
    for start in np.flatnonzero(stable).tolist():
        if intervals and start <= intervals[-1][1] and d['phase'][start]==d['phase'][intervals[-1][0]]:
            intervals[-1][1] = start+ticks
        else:
            intervals.append([start,start+ticks])
    return intervals


def _slot_report(d, slot):
    pos = d['pose_after']
    cmd = np.linalg.norm(d['slewed'][:,:2],axis=1)
    speed = np.linalg.norm(d['velocity'][:,:2],axis=1)
    angle = d['steer_rad'] + pos[:,2,None]
    surface = d['wheel_rad_s']*WHEEL_RADIUS_M
    # Symmetric v6 geometry: averaging the four contact directions cancels
    # yaw in a planar no-slip model. Difference includes slip and tilt.
    no_slip = np.stack(((surface*np.cos(angle)).mean(1),(surface*np.sin(angle)).mean(1)),axis=1)
    residual = np.linalg.norm(no_slip-d['velocity'][:,:2],axis=1)
    rate_err = abs(d['wheel_target_rad_s'] - d['wheel_rad_s'])
    steer_err = abs((d['steer_target_rad'] - d['steer_rad'] + np.pi) % (2*np.pi) - np.pi)
    stalls = []
    for a,b in _stall_intervals(d,cmd):
        sl = slice(a,b)
        clearance = d['wheel_clearance_m'][sl]
        under = d['fuel_under_pan'][sl]
        tire = d['fuel_tire_gap_m'][sl]
        stalls.append(dict(
            start=a, stop=b, phase=str(d['phase'][a]), load=int(d['load_before'][a]),
            xy=np.median(pos[sl,:2],axis=0).astype(float).round(4).tolist(),
            median_target_mps=_median(cmd[sl]), median_measured_mps=_median(speed[sl]),
            median_wheel_surface_mps=_median(abs(surface[sl])),
            median_wheel_twist_error_mps=_median(residual[sl]),
            median_wheel_error_rad_s=_median(rate_err[sl]),
            median_steer_error_deg=_median(np.degrees(steer_err[sl])),
            median_tilt_deg=_median(d['tilt_deg'][sl]),
            wheels_above_5mm_fraction=_fraction(clearance>.005,np.isfinite(clearance)),
            all_wheels_above_5mm_fraction=_fraction((clearance>.005).all(1),
                                                   np.isfinite(clearance).all(1)),
            fuel_under_pan_fraction=_fraction(under>0,under>=0),
            tire_near_fuel_fraction=_fraction((tire<.01).any(1),
                (d['fuel_near'][sl]>=0)&np.isfinite(clearance).all(1)),
            escapes=int(d['escape'][sl].sum())))
    times = np.flatnonzero(d['escape']).tolist()
    moved, truncated = [], []
    for t in times:
        distances=np.linalg.norm(pos[t:t+15,:2]-d['pose_before'][t,:2],axis=1)
        if distances.max()>=.3:
            moved.append(t)
        if len(distances)<15:
            truncated.append(t)
    return dict(slot=slot, stalled_s=sum(b['stop']-b['start'] for b in stalls)/HZ,
                stalls=stalls, escapes=len(times), escapes_moved=len(moved),
                escapes_moved_ticks=moved, escapes_truncated=len(truncated),
                truncated_ticks=truncated,
                wheel_ticks=int(np.isfinite(d['wheel_rad_s']).all(1).sum()),
                wheel_pose_ticks=int(np.isfinite(d['wheel_clearance_m']).all(1).sum()),
                target_ticks=int(np.isfinite(d['wheel_target_rad_s']).all(1).sum()),
                fuel_ticks=int((d['fuel_near']>=0).sum()),
                median_wheel_twist_error_mps=_median(residual),
                median_wheel_error_rad_s=_median(rate_err),
                median_steer_error_deg=_median(np.degrees(steer_err)),
                storage_override_ticks=int(d['storage_override'].sum()),
                intake_override_ticks=int(d['intake_override'].sum()),
                dump_drive_blocks=int(d['drive_blocked_dump'].sum()))


def _summary(data):
    ticks, n = data['phase'].shape
    if not ticks or not n or any(a.shape[:2]!=(ticks,n) for a in data.values()):
        raise ValueError('Misaligned telemetry')
    return dict(version=VERSION,ticks=ticks,fields=[
        _slot_report({k:a[:,i] for k,a in data.items()},i) for i in range(n)])


def analyze(path):
    """Read complete compressed traces only. Ticks start at 0, stop is exclusive."""
    with np.load(path,allow_pickle=False) as data:
        if (data['version'].item()!=VERSION or tuple(data['module_order'])!=MODULE_ORDER or
                not np.array_equal(data['tick'],np.arange(len(data['phase'])))):
            raise ValueError('Unknown version, modules or tick order')
        return _summary({k:data[k] for k in data.files if k not in ('version','module_order','tick')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='+')
    args=parser.parse_args()
    files=[path for item in args.paths
           for path in (sorted(item.glob('*.npz')) if item.is_dir() else [item])]
    if not files:
        parser.error('No match motion traces')
    for path in files:
        print(json.dumps(dict(path=str(path),**analyze(path)),allow_nan=False))


if __name__=='__main__':
    main()
