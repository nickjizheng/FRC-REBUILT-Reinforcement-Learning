"""CPU checks for the longer, retention-based trench collection exercise."""

import pytest

from frc_rebuilt.rl.cycle_v2 import CyclePhase, Milestone, MilestoneEvent
from test_trench_collect import make_drill


def sustained_drill():
    env, slot = make_drill()
    assert not env.cfg.sustained_collection
    env.cfg.sustained_collection = True
    env.cfg.stage_d_opener_span_s = 20.
    env._validate_cycle_v2_cfg()
    env._reset_slot(slot)
    return env, slot


def test_collect_keeps_running_past_target_and_ignores_return_triggers():
    env, slot = sustained_drill()
    assert slot.stage_d_lane_end_s == 20.
    assert slot.cycle_v2_stats["sustained_collection"]
    fifteen = MilestoneEvent(Milestone.TARGET_LOAD, 2, 50)
    assert not env._cycle_v2_skill_succeeded(slot, (fifteen,))
    preloads = slot.controller.magazine
    cycle = slot.cycle_v2
    for count, y in [(0, -2.), (15, -2.), (30, -1.), (30, -3.5)]:
        step = cycle.update(preloads + list(range(count)), [], y, 0,
                            hub_live=True, owncourt_score_ready=True, time_remaining=0.)
        assert step.phase is CyclePhase.COLLECT
        assert step.qualified_load == count and step.collect_exit_reason is None
        assert not any(e.name is Milestone.TARGET_LOAD for e in step.milestones)


def test_spill_cancels_pickup_reward_and_reacquisition_cannot_farm_it():
    _, slot = sustained_drill()
    initial = slot.controller.magazine
    def tick(load):
        return slot.cycle_v2.update(load, [], -2., 0).collect_reward
    assert tick(initial[:-1]) == tick(initial) == 0.
    assert tick(initial + [20]) == pytest.approx(1.505)
    assert tick(initial + [20]) == pytest.approx(.005)
    assert tick(initial) == pytest.approx(-1.5)
    assert tick(initial + [20]) == pytest.approx(1.505)
    assert tick(initial + [20, 21]) == pytest.approx(1.510)
    assert tick(initial + [20, 21]) == pytest.approx(.010)


def test_idle_penalty_only_after_clearance_and_grace_and_resets_on_new_peak():
    env, slot = sustained_drill()
    stats = slot.cycle_v2_stats
    preloads = slot.controller.magazine
    def tick(t, n=0, x=3.6, y=-2.):
        slot.clock_s = t
        slot.controller.magazine = preloads + list(range(n))
        step = slot.cycle_v2.update(slot.controller.magazine, [], y, 0)
        return env._record_trench_step(slot, step, x)
    assert tick(3., y=-3.6) == tick(4.) == tick(5.9) == 0.
    field = tick(6.1, x=-.2)
    assert tick(6.2) < field < 0.
    assert tick(6.3, 15) == 0.
    assert tick(6.4, 21) == tick(6.5, 19) == 0.
    assert stats["new_held"] == 19 and stats["peak_new_held"] == 21
    assert stats["first_15_s"] == 6.3
    assert stats["idle_collect_s"] == .2 and stats["wall_idle_s"] == .1
    # Reacquiring previously held balls cannot buy another two seconds.
    assert tick(8.5, 21) < 0.
    full = env.cfg.cycle_v2_chamber_capacity - len(preloads)
    assert tick(9., full) == tick(15., full) == 0.
    env._reset_slot(slot)
    assert slot.cycle_v2_stats["first_15_s"] is None
    assert slot.cycle_v2_stats["idle_collect_s"] == 0.


def test_validation_layouts_are_paired_by_slot_and_opt_in():
    env, slot = sustained_drill()
    assert not env.cfg.balanced_collection_layouts
    env.cfg.balanced_collection_layouts = True
    for i in range(8):
        slot.index = i
        env._reset_slot(slot)
        assert slot.cycle_v2_stats["fuel_layout"] == ("random" if i % 2 else "official")
        positions = slot.fuel.set_world_poses.call_args.kwargs["positions"]
        assert (positions == env._fuel_home).all() == (i % 2 == 0)
    env.cfg.sustained_collection = False
    with pytest.raises(ValueError, match="balanced_collection_layouts"):
        env._validate_cycle_v2_cfg()


def test_sustained_is_scoped_to_trench_drill():
    env, _ = sustained_drill()
    env.cfg.cycle_v2_reset_modes = ("full",)
    with pytest.raises(ValueError, match="sustained_collection"):
        env._validate_cycle_v2_cfg()
