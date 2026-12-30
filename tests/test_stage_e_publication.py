"""The public replays remain verifiable without a local simulator or a run directory."""
from pathlib import Path
import json

import pytest

from scripts.rl import stage_e, verify_stage_e as audit


def test_public_clocks_and_both_scores():
    info, _, rows = audit.scores()
    assert info["score"] == 729 and info["auto"] == 199 and info["teleop"] == 530
    assert [rows[t]["clock_tick"] for t in (200, 229, 230, 231)] == ["200", "200", "200", "201"]
    assert audit.solo_scores() == (282, 294)
    original = json.loads((audit.DATA / "solo_282.json").read_bytes())
    assert original["physics_rerun"]["shots"] == 292
    assert not original["full_fuel_track_saved"]


def test_event_identity_matters_even_if_total_stays_fixed():
    info, ledger, rows = audit.scores()
    ledger["sensor_events"][1] = ledger["sensor_events"][0]
    with pytest.raises(ValueError, match="HUB triggers"):
        audit.verify_scores(info, ledger, rows)


def test_duplicate_robot_credit_cannot_score_twice():
    info, ledger, rows = audit.scores()
    tick, robot, ids = ledger["goals"][0]
    ledger["goals"].append([tick, (robot+1) % 3, [ids[0]]])
    with pytest.raises(ValueError, match="Duplicate"):
        audit.verify_scores(info, ledger, rows)


def test_video_counters_checked_inside_the_match():
    info, ledger, rows = audit.scores()
    rows[1000]["score"] = "0"
    with pytest.raises(ValueError, match="frame 1000"):
        audit.verify_scores(info, ledger, rows)


def test_readonly_inputs_and_route_identity(tmp_path):
    from scripts.rl import team_opening, train_team
    from frc_rebuilt.rl import team_tempo, team_play, match_contacts
    profile = tmp_path / "new"
    settings = stage_e.prepare(profile)
    info = json.loads(stage_e.MANIFEST.read_bytes())
    assert settings["match_repairs"]["template"] == info["contact_contract"]["template"] == "v15"
    assert info["contact_contract"]["sha256"] == match_contacts.GUARDED_TEMPLATE[1]
    assert team_tempo.profile_for(profile, 229).record() == settings["team_tempo_0227"]
    assert train_team.layout_plan(profile, 229)["official_only"]
    assert team_play.WIDTH == info["team_width"]
    assert team_opening.profile_for(profile, 229)["version"] == 2
    with pytest.raises(FileExistsError):
        stage_e.prepare(profile)
    with pytest.raises(ValueError, match="Unexpected SHA-256"):
        stage_e.load_models(Path(__file__), info)
