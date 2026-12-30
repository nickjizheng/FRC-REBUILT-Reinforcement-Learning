"""Production rollouts should enable these repairs together and remain replayable."""
import pytest

KEYS = ("FRC_VOLLEY_RETRY", "FRC_RETURN_SPLIT", "FRC_UPRIGHT_CLEARANCE")


@pytest.fixture
def cleared(monkeypatch):
    for name in (*KEYS, "FRC_MATCH_GUARDS"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_apply_only_inside_team_session(cleared):
    from frc_rebuilt.rl import match_guards as guards
    assert not any(guards.enabled(key) for key in KEYS)
    with guards.team_session():
        assert all(guards.enabled(key) for key in KEYS)
        assert guards.record() == {key: True for key in KEYS}
    assert not any(guards.enabled(key) for key in KEYS)


def test_one_switch_can_reproduce_the_old_controller(cleared, monkeypatch):
    from frc_rebuilt.rl import match_guards as guards
    monkeypatch.setenv("FRC_MATCH_GUARDS", "0")
    with guards.team_session():
        assert not any(guards.enabled(key) for key in KEYS)
        monkeypatch.setenv(KEYS[0], "1")
        assert guards.record() == {KEYS[0]: True, KEYS[1]: False, KEYS[2]: False}


def test_explicit_zero_takes_precedence(cleared, monkeypatch):
    from frc_rebuilt.rl import match_guards as guards
    monkeypatch.setenv(KEYS[1], "0")
    with guards.team_session():
        assert guards.record() == {KEYS[0]: True, KEYS[1]: False, KEYS[2]: True}


def test_invalid_switch_fails_before_a_match_starts(cleared, monkeypatch):
    from frc_rebuilt.rl import match_guards as guards
    monkeypatch.setenv(KEYS[2], "nope")
    with pytest.raises(ValueError, match=KEYS[2]):
        with guards.team_session():
            pytest.fail("simulation should not start")
