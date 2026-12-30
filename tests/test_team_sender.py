import json
from types import SimpleNamespace as NS

import pytest

from scripts.rl import train_team
from frc_rebuilt.compressed_shot import ShotProfile


V10 = {"version": 1, "template": "v10"}
V12 = {"version": 1, "template": "v12"}
SPEC = dict(version=1, first_index=107, profile=dict(drum=.951,guide=6.45))


def test_one_match_saves_evidence_without_publishing_or_updating_weights(tmp_path):
    (tmp_path/"latest_team.pt").write_bytes(b"seed")
    status = dict(index=107, stage="match", elapsed_s=159.9, ppo_ticks=1399, explore=True)
    with pytest.raises(ValueError):
        train_team.save_frozen_match(tmp_path, dict(status, elapsed_s=20))
    assert not (tmp_path/"rollout_done.json").exists()
    saved = train_team.save_frozen_match(tmp_path, status)
    assert saved["rollout_only"] and saved["explore"] and saved["sampled_ticks"] == 1399
    assert saved["ppo_ticks"] == 0 and saved["actor_delta"] == 0
    assert json.loads((tmp_path/"0107_result.json").read_bytes()) == saved
    assert json.loads((tmp_path/"rollout_done.json").read_bytes()) == {"index":107}
    assert (tmp_path/"latest_team.pt").read_bytes() == b"seed"
    assert not (tmp_path/"0107_team.pt").exists()


def stage(tmp_path, spec=SPEC):
    (tmp_path/"match_repairs.json").write_text(json.dumps(V10))
    (tmp_path/"team_sender_0107.json").write_text(json.dumps(spec))
    return train_team.stage_sender(tmp_path, 115)


def test_compressed_worker_pins_all_three_and_only_one_block(tmp_path):
    assert train_team.stage_sender(tmp_path, 107) is None
    plan = stage(tmp_path)
    assert json.loads((tmp_path/"match_repairs.json").read_bytes()) == V12
    env = NS(slots=[NS(controller=NS(large_hopper=False)) for _ in range(3)])
    rec = train_team.apply_sender(plan, V12, 107, dict(contact_contract=V10), env)
    for s in env.slots:
        assert s.controller.compressed_shot == ShotProfile(**SPEC['profile'])
    assert train_team.apply_sender(plan, V12, 109, rec, env) == rec
    with pytest.raises(ValueError):
        train_team.apply_sender(None, V10, 109, rec, env)
    with pytest.raises(ValueError):
        train_team.apply_sender(stage(tmp_path, SPEC | dict(profile=dict(drum=.94))), V12, 109, rec, env)
    assert not train_team.apply_sender(None, V10, 115, rec, env)


@pytest.mark.parametrize("over", [dict(first_index=106),dict(version=2),
                                  dict(profile=dict(drum=-1)),dict(capacity=100)])
def test_bad_schedule_cannot_change_live_physics(tmp_path, over):
    with pytest.raises(ValueError):
        stage(tmp_path, SPEC | over)
    assert json.loads((tmp_path/"match_repairs.json").read_bytes()) == V10


def test_pressure_limit_version_must_match_schedule(tmp_path):
    plan = stage(tmp_path, SPEC | dict(template="v13"))
    with pytest.raises(ValueError):
        train_team.apply_sender(plan, V12, 107, {}, NS(slots=[]))
    assert json.loads((tmp_path/"match_repairs.json").read_bytes()) == dict(version=1, template="v13")


def test_calibrated_rollers_require_recorded_motor_settings(tmp_path):
    plan = stage(tmp_path, SPEC | dict(template="v15"))
    contact = dict(version=1, template="v15")
    assert json.loads((tmp_path/"match_repairs.json").read_bytes()) == contact
    with pytest.raises(ValueError, match="Mismatched"):
        train_team.apply_sender(None, contact, 107, {}, NS(slots=[]))
    with pytest.raises(ValueError, match="Mismatched"):
        train_team.apply_sender(plan, V12, 107, {}, NS(slots=[]))


def test_sender_control_keeps_original_foam_and_requires_explicit_profile(tmp_path):
    plan = stage(tmp_path, SPEC | {"template": "v10", "profile": {"drum": 1., "guide": 6.7}})
    assert json.loads((tmp_path/"match_repairs.json").read_bytes()) == V10
    env = NS(slots=[NS(controller=NS(large_hopper=False)) for _ in range(3)])
    prior = train_team.apply_sender(plan, V10, 107, {}, env)
    assert all(s.controller.compressed_shot.guide == 6.7 for s in env.slots)
    assert train_team.apply_sender(plan, V10, 109, prior, env) == prior
    with pytest.raises(ValueError, match="changed"):
        train_team.apply_sender(None, V10, 109, prior, env)
    with pytest.raises(ValueError):
        train_team.apply_sender(plan, V12, 107, {}, env)
