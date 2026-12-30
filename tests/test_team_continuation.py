"""Continuity of the actor and Adam across compatible calibrated blocks."""
import hashlib
import json
from types import SimpleNamespace as NS

import pytest
import torch

from scripts.rl import train_team
from frc_rebuilt.rl import team_ppo
from frc_rebuilt.rl.ramp_departure import intervention_plan


def save(path, obj):
    path.write_text(json.dumps(obj))


def test_v2_is_block_scoped_and_requires_the_recovery_and_timing_switches(tmp_path):
    path = tmp_path / "team_intervention_0227.json"
    plan = dict(version=2, first=227, exit=True, returns=True, late=True,
                reservation=True, timing=True)
    save(path, plan)
    assert all(intervention_plan(tmp_path, i) == plan for i in range(227, 235))
    assert intervention_plan(tmp_path, 235) is None
    for bad in (dict(version=True), dict(timing=1), dict(reservation=1), dict(returns=False),
                dict(first=227.), dict(version=1), dict(extra=True)):
        save(path, dict(plan, **bad))
        with pytest.raises(ValueError):
            intervention_plan(tmp_path, 227)


def test_inherited_critic_respects_explicit_schedule_preserves_actor_adam(tmp_path):
    team = team_ppo.TeamPolicy(63)
    opt = torch.optim.Adam(team.parameters(), lr=.00015)
    sum(p.sum() for p in team.parameters()).backward()
    opt.step()
    actor = team.steer.weight
    state = opt.state[actor]
    original = actor.detach().clone()
    args = NS(out=tmp_path, night_trial={"credit_parent":202})
    assert not train_team.configure_value_fit(args, 235, team, opt)
    save(tmp_path/"team_value_fit.json", dict(version=1, first_index=235))
    args.rollout_only = True
    assert not train_team.configure_value_fit(args, 235, team, opt)
    assert team.critic[-1].weight in opt.state
    args.rollout_only = False
    with pytest.raises(ValueError, match="inside"):
        train_team.configure_value_fit(args, 236, team, opt)
    assert train_team.configure_value_fit(args, 235, team, opt)
    assert opt.state[actor] is state and torch.equal(actor, original)
    assert team.critic[-1].weight not in opt.state
    assert train_team.configure_value_fit(args, 236, team, opt)
    assert opt.param_groups[0]["team_value_scale"] == team_ppo.VALUE_SCALE


def test_continuation_guards_boundaries_and_does_not_rewind(tmp_path):
    ck = tmp_path/"latest_team.pt"
    ck.write_bytes(b"seed")
    spec = dict(version=1, first_index=227, blocks=3, lr=.00015,
                parent_sha256=hashlib.sha256(ck.read_bytes()).hexdigest())
    path = tmp_path/"team_continuation.json"
    assert train_team.continuation_for(tmp_path, 227, {}) is None
    save(path, spec)
    assert train_team.continuation_for(tmp_path, 227, {}) == spec
    ck.write_bytes(b"newer Adam moments")
    with pytest.raises(ValueError, match="parent"):
        train_team.continuation_for(tmp_path, 227, {})
    previous = {"continuation":spec}
    for i in (228, 235, 243, 250):
        assert train_team.continuation_for(tmp_path, i, previous) == spec
    with pytest.raises(ValueError, match="horizon"):
        train_team.continuation_for(tmp_path, 251, previous)
    with pytest.raises(ValueError, match="continuation"):
        train_team.continuation_for(tmp_path, 235, {})
    save(path, dict(spec, lr=.0003))
    with pytest.raises(ValueError, match="continuation"):
        train_team.continuation_for(tmp_path, 235, previous)
    path.unlink()
    with pytest.raises(ValueError, match="continuation"):
        train_team.continuation_for(tmp_path, 235, previous)


@pytest.mark.parametrize("data",[dict(version=True),dict(first_index=228),dict(blocks=0),
                                 dict(lr=0.),dict(blocks=2.),dict(parent_sha256="a")])
def test_bad_continuation_cannot_change_training(tmp_path, data):
    spec = dict(version=1, first_index=227, blocks=3, lr=.00015, parent_sha256="0"*64)
    save(tmp_path/"team_continuation.json", dict(spec, **data))
    with pytest.raises(ValueError, match="Invalid"):
        train_team.continuation_for(tmp_path, 227, {})


def test_preparation_uses_a_clean_parent_and_stages_each_block(tmp_path):
    from scripts.rl.prepare_team_continuation import prepare
    parent = tmp_path/"old"
    parent.mkdir()
    out = tmp_path/"new"
    config = dict(seed=10, robots=3)
    layout = dict(first_index=163, version=2, official_train=6, official_only=True)
    game = dict(index=226, seed=236, layout="official", stage="match", explore=False,
                elapsed_s=159.9, pause_ticks=30, robots=3, cameras=12, teleop_ticks=1399,
                ppo_ticks=0, team_score=531, sensor=531, verified=[180,181,170],
                auto_score=181, teleop_score=350, layout_plan=layout,
                sender=dict(version=1, template="v15", first_index=219, profile={}),
                motion_plan=dict(version=1, first_index=219, stage=0),
                tempo=dict(version=1, first_index=219, adaptive_cycle=True, side_pickup=True))
    save(parent/"0226_result.json", game)
    save(parent/"team_config.json", config)
    save(parent/"team_layout_official.json", layout)
    for name in ("team_opening","team_opening_203","validated_auto","team_collection",
                 "team_ramp_yield","team_launch_clock","team_short_volley",
                 "team_fallback_0227","night_plan","complete"):
        save(parent/(name+".json"), {})
    ck = parent/"0226_team.pt"
    torch.save(dict(contract=config, result=game, next=227, optimizer={
        "param_groups":[{"lr":.0003}]}), ck)
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="digest"):
        prepare(parent, out, 226, "0"*64, 2)
    assert not out.exists()
    prepare(parent, out, 226, sha, 2)
    assert (out/"latest_team.pt").read_bytes() == ck.read_bytes()
    assert (out.with_name("new-audit")/"full_physics").is_dir()
    assert not any((out/(n+".json")).exists() for n in ("night_plan","complete","team_fallback_0227"))
    assert train_team.continuation_for(out,227,game)["lr"] == .0003
    for first in (227,235):
        assert intervention_plan(out, first+7)["reservation"]
        for f in ("tempo","sender","push"):
            assert json.loads((out/f"team_{f}_{first:04}.json").read_bytes())["first_index"] == first
    assert intervention_plan(out,243) is None
    with pytest.raises(FileExistsError):
        prepare(parent, out, 226, sha, 2)
