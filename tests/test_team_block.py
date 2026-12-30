import json

import pytest

from scripts.rl.team_block import stage, choose, variants
from frc_rebuilt.rl.team_tempo import profile_for


def block(tmp,first,topup=False,yielding=True,score=440,clear_home=False,*,plan=None,scores=None):
    if plan is None:
        plan = dict(official_train=5)
    for j in range(8):
        i = first+j
        if scores is not None:
            score = scores[j]
        settings = dict(first_index=first,peak_translation=.70,trench_escape=True,
                        yield_crossing=yielding,closed_topup=topup,clear_home=clear_home)
        result = dict(layout_plan=plan,tempo=settings,sensor=score,
                      verified=[180,170,score-350],ppo_ticks=1399 if j<6 else 0)
        (tmp/f"{i:04}_result.json").write_text(json.dumps(result))
        yield dict(index=i,run=str(tmp),branch="main",mode="PPO" if j<6 else "Eval",
                   pause_ticks=30,layout="random" if not plan.get("official_only") and j in (3,7)
                   else "official",score=score)


@pytest.mark.parametrize("first", [3, 163, 171])
def test_official_only_retains_both_evaluations_and_six_training_games(tmp_path, first):
    tmp = tmp_path.resolve()
    plan = dict(first_index=first, version=2, official_train=6, official_only=True)
    rows = list(block(tmp,first,plan=plan,scores=range(440,448)))
    assert variants(rows,tmp,first,first+8) == {
        (True,False,False): dict(blocks=[first],official=list(range(440,446)),
                                evaluation=[446,447],random=[])}
    assert not variants(rows[:-1],tmp,first,first+8)
    for j in (3,7):
        changed = rows.copy()
        changed[j] = dict(rows[j],layout="random")
        assert not variants(changed,tmp,first,first+8)


def test_decision_only_compares_games_under_the_current_layout(tmp_path):
    tmp = tmp_path.resolve()
    mixed = dict(first_index=59, version=1, official_train=5)
    plan = dict(first_index=163, version=2, official_train=6, official_only=True)
    rows = list(block(tmp,155,plan=mixed,score=700))
    rows += list(block(tmp,163,plan=plan))
    rows += list(block(tmp,171,plan=plan,topup=True,scores=[440]*7+[590]))
    old = variants(rows,tmp,155,163)
    assert old[True,False,False] == dict(blocks=[155],official=[700]*5,
                                        evaluation=[700],random=[700]*2)
    current = variants(rows[::-1],tmp,155,179)
    assert current[True,False,False]["blocks"] == [163]
    assert choose(current,32)[0] == (True,True,False)


def test_stage_respects_layout_markers_before_and_at_transition(tmp_path):
    tmp = tmp_path.resolve()
    mixed = dict(first_index=59, version=1, official_train=5)
    plan = dict(first_index=163, version=2, official_train=6, official_only=True)
    (tmp/"team_layout.json").write_text(json.dumps(mixed))
    (tmp/"team_layout_official.json").write_text(json.dumps(plan))
    rows = list(block(tmp,147))  # Archived compact form of the mixed plan.
    assert stage(tmp,tmp,155,rows,147)["evidence"][0]["blocks"] == [147]
    rows += list(block(tmp,155,plan=mixed))
    assert stage(tmp,tmp,163,rows,147)["evidence"] == []
    rows += list(block(tmp,163,plan=plan))
    assert stage(tmp,tmp,171,rows,147)["evidence"][0]["blocks"] == [163]


def test_mixed_or_inconsistent_plans_in_one_block_do_not_count(tmp_path):
    tmp = tmp_path.resolve()
    plan = dict(first_index=163, version=2, official_train=6, official_only=True)
    rows = list(block(tmp,163,plan=plan))
    file = tmp/"0165_result.json"
    result = json.loads(file.read_bytes())
    for inconsistent in (dict(plan,first_index=155),dict(official_train=5),None):
        file.write_text(json.dumps(dict(result,layout_plan=inconsistent)))
        assert not variants(rows,tmp,163,171)


@pytest.mark.parametrize("changes", [dict(first_index=164),dict(first_index=171),
    dict(first_index=163.),dict(first_index=-5),dict(official_only=1),
    dict(official_train=5),dict(version=1),dict(extra=True)])
def test_invalid_official_only_plan_does_not_count(tmp_path, changes):
    tmp = tmp_path.resolve()
    plan = dict(first_index=163, version=2, official_train=6, official_only=True)
    plan.update(changes)
    assert not variants(block(tmp,163,plan=plan),tmp,163,171)


def test_stages_only_at_unused_boundary_and_does_not_overwrite(tmp_path):
    tmp = tmp_path.resolve()
    for i in (55,58,60):
        assert stage(tmp,tmp,i,[],59) is None
    assert stage(tmp,tmp,59,[],59)["profile"]["yield_crossing"]
    assert stage(tmp,tmp,59,[],59) is None
    assert not profile_for(tmp,66).closed_topup
    assert profile_for(tmp,66).trench_escape
    assert not profile_for(tmp,66).check_mouth
    assert profile_for(tmp,67) is None
    records = list(block(tmp,59))
    stage(tmp,tmp,67,records,59)
    assert profile_for(tmp,74).closed_topup
    assert profile_for(tmp,74).check_mouth
    assert not profile_for(tmp,74).keep_crossing
    assert not profile_for(tmp,74).inner_bump
    records += list(block(tmp,67,True,True,535))
    stage(tmp,tmp,75,records,59)
    assert profile_for(tmp,75).closed_topup and profile_for(tmp,75).yield_crossing
    assert profile_for(tmp,75).check_mouth and profile_for(tmp,75).clear_home
    assert profile_for(tmp,75).keep_crossing
    assert profile_for(tmp,75).inner_bump
    assert not profile_for(tmp,75).post_clearance
    assert not profile_for(tmp,75).check_fold
    assert not profile_for(tmp,75).ramp_queue
    records += list(block(tmp,75,True,True,405,True))
    decision = stage(tmp,tmp,83,records,59)
    assert len(decision["evidence"])==3
    assert profile_for(tmp,83).closed_topup and not profile_for(tmp,83).yield_crossing
    assert not profile_for(tmp,83).clear_home
    assert profile_for(tmp,83).keep_crossing
    assert profile_for(tmp,83).post_clearance
    assert profile_for(tmp,83).check_fold
    assert profile_for(tmp,83).ramp_queue
    assert profile_for(tmp,91) is None
    records += list(block(tmp,83,True,False,430))
    stage(tmp,tmp,91,records,59)
    assert profile_for(tmp,91).closed_topup and profile_for(tmp,91).yield_crossing
    assert not profile_for(tmp,91).clear_home


def test_incomplete_unverified_or_wrong_layout_never_influences_choice(tmp_path):
    tmp=tmp_path.resolve()
    rows=list(block(tmp,59))
    assert not variants(rows[:-1],tmp,59,67)
    assert variants(rows,tmp,59,67)[True,False,False]["official"] == [440]*5
    for change in (dict(branch="ferry"),dict(score=705),dict(layout="random"),
                   dict(mode="Eval"),dict(pause_ticks=0)):
        assert not variants([dict(rows[0],**change),*rows[1:]],tmp,59,67)
    assert choose({},24)[0] == (True,False,False)


def test_priority_default_eval_and_simple_tie():
    def stats(official,greedy,random):
        return dict(official=[official]*5,evaluation=[greedy],random=[random]*2)
    rows = {(True,True,False):stats(490,550,430),(True,False,False):stats(480,420,650)}
    assert choose(rows,32)[0] == (True,True,False)
    rows[False,True,False] = stats(490,540,420)
    assert choose(rows,32)[0] == (False,True,False)
    rows[True,True,True] = stats(525,570,450)
    assert choose(rows,24)[0] == (False,True,True)
    assert choose(rows,32)[0] == (True,True,True)
