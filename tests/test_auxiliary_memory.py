import pytest

from frc_rebuilt.rl import auxiliary_memory as guard


def test_low_commit_stops_optional_sim(monkeypatch):
    monkeypatch.setattr(guard, "available_commit_mib", lambda: 3200)
    with pytest.raises(RuntimeError, match="3200"):
        guard.check_commit(starting=True)
    guard.check_commit()
    monkeypatch.setattr(guard, "available_commit_mib", lambda: 850)
    with pytest.raises(RuntimeError):
        guard.check_commit()


def test_permit_adequate_commit_or_non_windows(monkeypatch):
    for headroom in (13 * 1024, None):
        monkeypatch.setattr(guard, "available_commit_mib", lambda: headroom)
        guard.check_commit(starting=True)
        guard.check_commit()


def test_viewer_reserves_space_for_cuda_dlls_only_when_installed(monkeypatch):
    monkeypatch.setattr(guard, "available_commit_mib", lambda: 11200)
    guard.check_commit(starting=True, viewer_torch="2.7.0+cpu")
    with pytest.raises(RuntimeError):
        guard.check_commit(starting=True, viewer_torch="2.7.0+cu128")


def test_multi_field_assessments_budget_their_own_cameras(monkeypatch):
    monkeypatch.setattr(guard, "available_commit_mib", lambda: 14200)
    guard.check_commit(starting=True, assessment_fields=1)
    with pytest.raises(RuntimeError):
        guard.check_commit(starting=True, assessment_fields=8)
    monkeypatch.setattr(guard, "available_commit_mib", lambda: 22100)
    guard.check_commit(starting=True, assessment_fields=8)
