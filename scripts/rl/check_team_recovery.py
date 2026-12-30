"""Short physical fixture, separate from PPO, exploration and match totals."""
from types import SimpleNamespace

import numpy as np

from frc_rebuilt.rl.auxiliary_memory import check_commit
from frc_rebuilt.rl.cycle_v2 import CyclePhase
from frc_rebuilt.rl.team_recovery import AllianceRecovery, HOLD
from scripts.rl import overnight, shift_play


def validate(env, out, progress):
    """Replay the two bad locations with reset-only staging and real contacts.

    An empty robot starts behind the HUB, a loaded robot against the tower
    wall and a control on open carpet. Only ordinary actuator commands after
    staging. This is a geometry regression, not a reproduction of the policy.
    """
    from frc_rebuilt.competition_robot import quat_wxyz_to_matrix
    from frc_rebuilt.rl.vec_env import _LIVE_EXTRA_LOCAL

    original = env.starts
    if len(original) != 3:
        raise ValueError("Recovery fixture requires all three robots")
    env.starts = ((1.307, -7.60, .01), (-2.65, -6.58, .01), (.3445, -6.2828, .01))
    try:
        shift_play.configure(env, True)
        env.reset_slots(range(3))
        a, b, h = env.slots
        for slot in env.slots:
            slot.controller.snap_storage_state(True)
        # Stage the third robot's eight bodies in the first hopper, using
        # existing non-overlapping collection drill anchors. No extra FUEL.
        ids = np.asarray(h.controller.magazine, dtype=np.int32)
        pos, quat = a.controller.chassis_pose()
        a.fuel.set_world_poses(positions=(pos + _LIVE_EXTRA_LOCAL[:len(ids)]
                                         @ quat_wxyz_to_matrix(quat).T).astype(np.float32), indices=ids)
        for slot in env.slots:
            c = slot.controller
            c.sync_magazine(slot.fuel)
            slot.custody.reset(c.magazine)
            slot.cycle_v2.reset(c.magazine, c.chassis_pose()[0], phase=(
                CyclePhase.LEAVE if slot is h else CyclePhase.SCORE))
        loads = [len(s.controller.magazine) for s in env.slots]
        if loads != [16,8,0]:
            raise RuntimeError(f"Invalid recovery staging {loads}")
        pose = env._observe(None)["proprio"]
        drivers = [SimpleNamespace(phase="exit" if s is h else "shoot", handoffs=1,
                                   starts=0, exit_lane=env.starts[s.index][0], events=[])
                   for s in env.slots]
        guard = AllianceRecovery(3)
        first_out, first_shot, trace = None, None, []
        for tick in range(110):
            if tick%10 == 0:
                check_commit()
                progress()
                if (out/"STOP").exists():
                    raise InterruptedError("Stop requested")
            commands = np.tile(np.asarray(HOLD, np.float32),(3,1))
            for s in (a,b):
                if overnight.launch_allowed(s):
                    commands[s.index,5] = 1
            if first_out is None:
                commands[2,1] = .74
            guard.apply(env.slots, drivers, pose, commands, tick)
            obs, _, done, info = env.step(commands)
            if any(done) or info["unhealthy"]:
                raise RuntimeError("Invalid physical fixture")
            pose = obs["proprio"]
            if first_out is None and h.cycle_v2.phase is CyclePhase.COLLECT:
                first_out = (tick+1)/10
            if first_shot is None and a.controller.shots_fired:
                first_shot = (tick+1)/10
            trace.append(dict(t=tick+1, xy=(pose[:,:2]*8).tolist(),
                              shots=[int(s.controller.shots_fired) for s in env.slots],
                              scores=[int(s.custody.fresh_score+s.custody.recycled_score) for s in env.slots]))
            if tick%10 == 9:
                print("RECOVERY_TEST",trace[-1],flush=True)
            if first_out and not a.controller.magazine and not b.controller.magazine and (
                    not a.custody.launches.airborne and not b.custody.launches.airborne):
                break
        result = dict(initial=loads, first_exit_s=first_out, first_shot_s=first_shot,
                      events=[d.events for d in drivers], trace=trace)
        overnight.write_json(out/"clearance_check.json", result)
        if (not first_out or min(trace[-1]["scores"][:2]) <= 0 or
                not drivers[0].events or not drivers[2].events):
            raise RuntimeError("Failed physical clearance regression. Inspect clearance_check.json")
        print("RECOVERY_VERIFIED",first_out,first_shot,trace[-1],flush=True)
    finally:
        env.starts = original
