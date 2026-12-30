"""One Isaac field with two or three independently controlled blue robots."""
from __future__ import annotations

import numpy as np

from frc_rebuilt.rl.vec_env import EnvArticulationAdapter, EnvSlot, VecCompetitionEnv


def spawn_positions(size):
    from frc_rebuilt.competition_robot import BLUE_TRENCH_START_TRANSLATION
    if size not in (2, 3):
        raise ValueError("One shared field supports two or three robots")
    x, y, z = map(float, BLUE_TRENCH_START_TRANSLATION)
    return ((x, y, z), (-x, y, z), (0., -5.70, z))[:size]


class TeamEnv(VecCompetitionEnv):
    """One router, 504 physical balls and a synchronized reset boundary."""

    shared_field = True
    team_varied = False

    def __init__(self, cfg):
        self.starts = spawn_positions(cfg.num_envs)
        if (not cfg.stage_d or not cfg.stagec_v2 or not cfg.match_contacts or
                not cfg.surround_observation or tuple(cfg.cycle_v2_reset_modes) != ("trench_collect",)):
            raise ValueError("Team training requires the full trench match contract")
        cfg.trench_start_jitter = False
        cfg.num_envs = 1  # GridCloner and RigidPrim describe physical fields.
        super().__init__(cfg)
        from concurrent.futures import ThreadPoolExecutor
        self.fusion_pool = ThreadPoolExecutor(max_workers=len(self.starts), thread_name_prefix="rgbd")
        print("TEAM_FUSION_WORKERS",len(self.starts),flush=True)

    def close(self):
        pool = getattr(self,"fusion_pool",None)
        if pool is not None:
            pool.shutdown(wait=True)
            self.fusion_pool = None
        super().close()

    def _author_teammates(self, stage, env0):
        from pxr import Gf, Sdf
        # Copy the composed articulation including its mounted cameras, contact
        # filters and skirt. Internal joint targets must follow each new root.
        layer = stage.Flatten()
        self.mates = []
        for i, position in enumerate(self.starts[1:], 1):
            path = f"{env0}/RobotMate{i}"
            if not Sdf.CopySpec(layer, env0+"/Robot", stage.GetRootLayer(), path):
                raise RuntimeError("Could not clone robot")
            root = path + "/CompetitionRobot"
            prim = stage.GetPrimAtPath(root)
            if not prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*position)):
                raise RuntimeError("Could not separate robot starts before PhysX startup")
            self.mates.append(root)

    def _build_views(self):
        from isaacsim.core.prims import Articulation
        from frc_rebuilt.competition_robot import CompetitionRobotController
        super()._build_views()
        first, = self.slots
        if self.fuel_per_env != 504:
            raise ValueError("Team preload requires the 504-body layout")
        for i, path in enumerate(self.mates, 1):
            view = Articulation(path)
            view.initialize()
            if view.count != 1:
                raise RuntimeError("Unexpected teammate articulation selection")
            adapter = EnvArticulationAdapter(view, 0, first.origin)
            controller = CompetitionRobotController(
                alliance_lock="blue", usd_root_path=path,
                guarded=bool(self.stage.GetPrimAtPath(path+"/chassis/Underbody/Lip_0")),
            )
            controller.intake_retry_enabled = self.cfg.fuel_skirt
            controller.large_hopper = self.cfg.large_hopper
            controller.initialize(adapter)
            self.slots.append(EnvSlot(index=i, origin=first.origin, controller=controller,
                                      router=first.router, articulation=adapter, fuel=first.fuel))
        self.cfg.num_envs = len(self.slots)  # Camera and action batches count robots.

    def _reset_slot(self, slot):
        super()._reset_slot(slot)
        if slot.index:
            slot.stage_d_episode_seed = self.slots[0].stage_d_episode_seed
            slot.out_of_play = self.slots[0].out_of_play
        else:
            slot.router.strict_eligibility = True
            slot.router.rng.seed(int(slot.stage_d_episode_seed))

    def reset_slots(self, indices):
        indices = list(indices)
        if sorted(indices) != list(range(len(self.slots))):
            raise ValueError("A shared field resets the entire alliance together")
        obs = super().reset_slots(indices)
        router = self.slots[0].router
        for slot, pos in zip(self.slots, self.starts, strict=True):
            if (set(slot.controller.magazine) != set(range(408+8*slot.index, 416+8*slot.index))
                    or slot.router is not router or slot.fuel is not self.slots[0].fuel
                    or router.sandbox or not np.allclose(pos[:2], obs['proprio'][slot.index,:2]*8, atol=.08)):
                raise RuntimeError(f"Bad alliance staging at robot {slot.index}")
        return obs

    def _resolve_recaptures(self, slot, fired):
        for other in self.slots:
            if other is not slot:
                ledger = other.custody.launches
                ledger.airborne.difference_update(slot.controller.magazine, fired)
                ledger.ferry.intersection_update(ledger.airborne)

    def step(self, actions):
        result = super().step(actions)
        if not result[2].any():
            self._verify_alliance()
        return result

    def _verify_alliance(self):
        held, credited = set(), set()
        first = self.slots[0]
        for slot in self.slots:
            if (slot.clock_s != first.clock_s or
                    slot.stage_d_first_inactive != first.stage_d_first_inactive):
                raise RuntimeError("Alliance clocks or HUB eligibility disagree")
            if held.intersection(slot.controller.magazine) or credited.intersection(slot.match_scored_this_step):
                raise RuntimeError("Duplicate FUEL custody or team score")
            held.update(slot.controller.magazine)
            credited.update(slot.match_scored_this_step)
        verified = sum(s.custody.fresh_score + s.custody.recycled_score for s in self.slots)
        if verified > first.router.scored["blue"]:
            raise RuntimeError("More verified team scores than HUB events")
