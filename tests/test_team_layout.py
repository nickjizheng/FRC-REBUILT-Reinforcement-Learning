import json
import pytest
from scripts.rl.train_team import layout_plan, schedule


@pytest.mark.parametrize("first", [51,59])
def test_target_start_and_unchanged_evaluations(tmp_path, first):
    plan = dict(first_index=first, version=1, official_train=5)
    assert layout_plan(tmp_path,first) is None
    (tmp_path/"team_layout.json").write_text(json.dumps(plan))
    for index in range(first):
        assert layout_plan(tmp_path,index) is None
        assert schedule(index,layout=plan) == schedule(index)
    for start in range(first,first+48,8):
        rows = [schedule(i,layout=layout_plan(tmp_path,i)) for i in range(start,start+8)]
        assert [r[1] for r in rows] == [True]*6+[False]*2
        assert [i for i,row in enumerate(rows) if row[2]] == [3,7]
        assert all(r[0]=="match" and r[3:]==(0,1599) for r in rows)
        assert rows[-2:] == [schedule(start+6),schedule(start+7)]


@pytest.mark.parametrize("changes", [dict(first_index=58),dict(first_index=2),
    dict(official_train=6),dict(first_index=51.),dict(version=2)])
def test_mixed_settings_fail_closed(tmp_path,changes):
    plan = dict(first_index=59,version=1,official_train=5)
    plan.update(changes)
    (tmp_path/"team_layout.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        layout_plan(tmp_path,59)


def test_official_only_switch_and_resume(tmp_path):
    old = dict(first_index=59, version=1, official_train=5)
    new = dict(first_index=163, version=2, official_train=6, official_only=True)
    (tmp_path/"team_layout.json").write_text(json.dumps(old))
    (tmp_path/"team_layout_official.json").write_text(json.dumps(new))
    for i in range(155, 163):
        assert layout_plan(tmp_path, i) == old
        assert schedule(i, layout=old)[2] == (i in (158, 162))
    for i in range(163, 355):
        profile = layout_plan(tmp_path, i)
        assert profile == new
        assert schedule(i, layout=profile) == ("match", (i-3)%8 < 6, False, 0, 1599)


@pytest.mark.parametrize("change", [
    dict(first_index=162), dict(first_index=2), dict(first_index=163.0),
    dict(version=1), dict(official_train=5), dict(official_only=False),
    dict(official_only=1), dict(extra_key=True),
])
def test_reject_bad_official_marker(tmp_path, change):
    plan = dict(first_index=163, version=2, official_train=6, official_only=True)
    plan.update(change)
    (tmp_path/"team_layout_official.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        layout_plan(tmp_path, 163)
