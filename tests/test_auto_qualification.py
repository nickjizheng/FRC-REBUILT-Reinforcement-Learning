from scripts.rl.optimize_auto import qualifies, proposals


def test_validation_scores_only_unfiltered_by_horn_trials():
    rows=[dict(stage="validation",group=1,seed=i,params={"a":1},score20=s,
               score23=220,gap=.1,field=.02,verified=True)
          for i,s in enumerate([205]*8+[185,190])]
    assert qualifies(rows)
    assert not qualifies(rows[1:])
    for delta in (dict(seed=1),dict(score20=195),dict(stage="search"),dict(params={"a":2}),
                  dict(group=2),dict(verified=False),dict(gap=-.01),dict(field=-.01)):
        assert not qualifies([dict(rows[0],**delta),*rows[1:]])
    assert not qualifies([*rows[:-1],dict(rows[-1],score20=140)])


def test_candidate_search_is_repeatable_and_does_not_select_validation_seeds():
    a=proposals([], 0)
    assert a==proposals([],0) and len(a)>=4
    assert any(cfg.get("prespin") for cfg in a)
    assert any(cfg.get("tilt_speed") for cfg in a)


def test_promote_uses_free_boundary_and_next_training_block(tmp_path,monkeypatch):
    from scripts.rl import optimize_auto as study
    from scripts.rl import team_opening as opening
    from hashlib import sha256
    from pathlib import Path
    import pytest
    lab=tmp_path/"auto_consistency"
    lab.mkdir()
    study.night.publish(tmp_path/"auto_slot.json",{"branch":"main"})
    route=Path(opening.__file__).parent/"routes"/"8011_early_unwind.json"
    original=dict(version=1,first_index=55,route=route.name,
                  route_sha256=sha256(route.read_bytes()).hexdigest(),
                  controller_sha256=sha256(Path(opening.alliance_opening.__file__).read_bytes()).hexdigest())
    for name in ("main","credit"):
        (tmp_path/name).mkdir()
        study.night.publish(tmp_path/name/"team_opening.json", original)
    monkeypatch.setattr(study.night,"checkpoint",lambda run:115 if run.name=="main" else 119)
    rows=[dict(stage="validation",group=1,seed=i,params=proposals([],0)[0],score20=203,preload_shots=8,
               score23=207,gap=.1,field=.02,verified=True) for i in range(10)]
    with pytest.raises(ValueError):
        study.promote(lab,rows[:9],study.signatures())
    assert not (tmp_path/"main/team_opening_203.json").exists()
    plans=study.promote(lab,rows,study.signatures())
    assert plans["main"]["first_index"]==115
    assert plans["credit"]["first_index"]==123
    assert opening.profile_for(tmp_path/"credit",122)["version"]==1
    assert opening.profile_for(tmp_path/"credit",123)["params"]==rows[0]["params"]
