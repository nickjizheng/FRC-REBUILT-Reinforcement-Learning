"""A low score is evidence only after a complete comparable block."""
import hashlib
import json

import pytest
import torch

from scripts.rl import team_fallback as fb, team_highlights


def result(i, total=450, auto=160):
    j = (i-3) % 8
    return dict(index=i, seed=9901+i, stage="match", explore=j < 6,
                layout="random" if j in (3, 7) else "official",
                verified=[total-200, 100, 100], sensor=total, team_score=total,
                auto_score=auto, teleop_score=total-auto, elapsed_s=159.9, pause_ticks=30,
                ppo_ticks=1399 if j < 6 else 0, teleop_ticks=1399, robots=3, cameras=12,
                contact_contract={"template": "v15"}, collection_plan={"capacity":84},
                tempo={"first_index":123,"adaptive_cycle":True}, launch_clock=True,
                opening={"version":2})


def block(scores=(450, 440, 460, 445, 455), auto=160, evaluation=470):
    return [result(123+i, s, auto) for i,s in enumerate(
        [*scores[:3], 580, *scores[3:], evaluation, 610])]


def test_official_only_uses_both_frozen_evaluations():
    rows = block()
    plan = dict(first_index=123, version=2, official_train=6, official_only=True)
    for g in rows:
        g.update(layout_plan=plan, layout="official")
    summary = fb.assess(rows, 131)
    assert summary["official"] == [450, 440, 460, 580, 445, 455]
    assert summary["evaluation"] == 540
    assert not summary["weak"]
    for pos in (3, 7):
        rows[pos]["layout"] = "random"
        with pytest.raises(ValueError):
            fb.assess(rows, 131)
        rows[pos]["layout"] = "official"


def test_repeated_drop_requires_weak_teleop_and_no_rebound():
    assert fb.assess(block(), 131)["weak"]
    for rows in (
            block([482, 520, 499, 410, 531], evaluation=334),
            block(auto=100),  # AUTO caused the low totals
            block(evaluation=510),
            block([350, 360, 350, 480, 530]),  # late recovery
            block([510, 530, 390, 395, 390]),
            block([480, 490, 482, 487, 486]),
            block([550]*5, evaluation=300)):
        assert not fb.assess(rows, 131)["weak"]


@pytest.mark.parametrize("field,value", [("layout","random"), ("ppo_ticks",0), ("explore",False),
                                        ("index",101), ("team_score",0), ("sensor",0),
                                        ("launch_clock",False), ("tempo",{}), ("opening",None)])
def test_only_matched_complete_archives_count(field, value):
    rows=block()
    rows[0][field]=value
    with pytest.raises(ValueError):
        fb.assess(rows, 131)


def prepare(run, donor=113):
    team=torch.nn.Linear(2,1)
    opt=torch.optim.Adam(team.parameters(),lr=.0003)
    team(torch.ones(2)).sum().backward()
    opt.step()
    contract={"seed":9901, "robots":3}
    def save(g):
        i=g["index"]
        p=run/f"{i:04}_team.pt"
        (run/f"{i:04}_result.json").write_text(json.dumps(g))
        torch.save(dict(next=i+1, contract=contract, result=g,
                        policy=team.state_dict(), optimizer=opt.state_dict()), p)
        return p
    path=save(result(donor,614,175))
    expected=team.weight.detach().clone()
    with torch.no_grad():
        team.weight.add_(1)
    opt.step()
    for g in block():
        save(g)
    plan=dict(version=1, first_index=131, source_index=donor,
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (run/"team_fallback_0131.json").write_text(json.dumps(plan))
    return team, opt, contract, expected


def test_selection_is_one_shot_and_preserves_archives_and_old_model(tmp_path):
    model,opt,contract,expected=prepare(tmp_path)
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    new,new_opt,info=fb.select(tmp_path,131,model,opt,contract)
    assert info["applied"] and info["source_index"]==113
    assert torch.equal(new.weight,expected) and not torch.equal(model.weight,expected)
    assert new_opt.state[new.weight]["step"]==1 and opt.state[model.weight]["step"]==2
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()}==before
    assert fb.select(tmp_path,132,new,new_opt,contract)==(new,new_opt,None)
    assert fb.select(tmp_path,139,new,new_opt,contract)==(new,new_opt,None)
    assert team_highlights.pre_match(tmp_path,131,dict(checkpoint_choice=info))==tmp_path/"0113_team.pt"
    assert team_highlights.pre_match(tmp_path,132,{})==tmp_path/"0131_team.pt"


def test_cached_match_follows_validated_parent_and_rejects_modified_weights(tmp_path):
    team,opt,contract,_=prepare(tmp_path)
    _,_,info=fb.select(tmp_path,131,team,opt,contract)
    folder=tmp_path/"highlights"
    folder.mkdir()
    archive=tmp_path/"archive.npy"
    archive.touch()
    capture=tmp_path/"0131_capture.json"
    capture.write_text(json.dumps(dict(archive=str(archive))))
    game=tmp_path/"0131_result.json"
    game.write_text(json.dumps(dict(checkpoint_choice=info)))
    (tmp_path/"0131_team.pt").touch()
    old=dict(branch="credit",index=131,run=str(tmp_path),score=605,
             version=[[f.stat().st_size, f.stat().st_mtime_ns] for f in (capture,game,archive)],
             pre_match_checkpoint=str(tmp_path/"0130_team.pt"))
    team_highlights.publish(folder/"recordings.json",dict(records=[old]))
    records,errors=team_highlights.catalogue({"credit":tmp_path},folder)
    assert not errors and records[0]["pre_match_checkpoint"]==str(tmp_path/"0113_team.pt")
    (tmp_path/"0113_team.pt").write_bytes(b"modified")
    records,errors=team_highlights.catalogue({"credit":tmp_path},folder)
    assert not records and "Unverified fallback" in errors["credit-131"]


def test_keep_on_healthy_run_without_reading_donor(tmp_path):
    team,opt,contract,_=prepare(tmp_path)
    (tmp_path/"0113_team.pt").unlink()
    for g in block([525,490,510,504,519]):
        i=g["index"]
        path=tmp_path/f"{i:04}_team.pt"
        ck=torch.load(path, map_location="cpu", weights_only=True)
        ck["result"]=g
        torch.save(ck,path)
        (tmp_path/f"{i:04}_result.json").write_text(json.dumps(g))
    current,current_opt,info=fb.select(tmp_path,131,team,opt,contract)
    assert current is team and current_opt is opt
    assert not info["weak"] and not info["applied"] and "error" not in info


@pytest.mark.parametrize("failure",["tamper","incomplete","contract","not_eval","score_mismatch","no_plan"])
def test_bad_evidence_preserves_active_state(tmp_path,failure):
    team,opt,contract,_=prepare(tmp_path,112 if failure=="not_eval" else 113)
    if failure=="tamper":
        (tmp_path/"0113_team.pt").write_bytes(b"invalid")
    if failure=="incomplete":
        (tmp_path/"0123_team.pt").unlink()
    if failure=="contract":
        contract["seed"]=2
    if failure=="score_mismatch":
        (tmp_path/"0124_result.json").write_text(json.dumps(result(124, 365)))
    if failure=="no_plan":
        (tmp_path/"team_fallback_0131.json").unlink()
    new,new_opt,info=fb.select(tmp_path,131,team,opt,contract)
    assert new is team and new_opt is opt
    if failure=="no_plan":
        assert info is None
    else:
        assert not info["applied"] and info["error"]


def record_trial(run, scores=(520,505,495,541,519), evaluation=520):
    model,opt,contract,_=prepare(run)
    totals=[534,632,543,493,395,588,553,571,*scores[:3],701,*scores[3:],evaluation,707]
    for i,total in enumerate(totals,131):
        g=result(i,total)
        g["tempo"]={"first_index":131 if i<139 else 139,"return_traffic":i>=139}
        g["sender"]={"first_index":g["tempo"]["first_index"],"profile":{"guide":6.7}}
        with torch.no_grad():
            model.weight.fill_(i)
        opt.step()
        (run/f"{i:04}_result.json").write_text(json.dumps(g))
        torch.save(dict(next=i+1,contract=contract,result=g,policy=model.state_dict(),
                        optimizer=opt.state_dict()),run/f"{i:04}_team.pt")
    def digest(i):
        return hashlib.sha256((run/f"{i:04}_team.pt").read_bytes()).hexdigest()
    plan=dict(version=2,first_index=147,source_index=131,sha256=digest(131),
              record_index=132,record_sha256=digest(132))
    (run/"team_fallback_0147.json").write_text(json.dumps(plan))
    return model,opt,contract


def test_record_trial_restores_actual_driving_weights_and_optimizer(tmp_path):
    model,opt,contract=record_trial(tmp_path)
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    new,opt2,info=fb.select(tmp_path,147,model,opt,contract)
    assert info["applied"] and info["record_score"]==632 and info["record_index"]==132
    assert info["source_index"]==131 and info["donor_score"]==534
    old=torch.load(tmp_path/"0131_team.pt",map_location="cpu",weights_only=True)
    assert torch.equal(new.weight,old['policy']['weight'])
    assert opt2.state[new.weight]["step"]==3 and opt.state[model.weight]["step"]==18
    assert team_highlights.pre_match(tmp_path,147,dict(checkpoint_choice=info))==tmp_path/"0131_team.pt"
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()}==before
    assert fb.select(tmp_path,148,new,opt2,contract)==(new,opt2,None)


@pytest.mark.parametrize("reason",["new_record","stronger_block","source","wrong_match","score","missing"])
def test_record_trial_cannot_discard_progress_or_use_unverified_weights(tmp_path,reason):
    scores=[510]*5
    if reason=="new_record":scores[4]=634
    if reason=="stronger_block":scores=[580]*5
    model,opt,contract=record_trial(tmp_path,scores,585 if reason=="stronger_block" else 520)
    if reason=="source":(tmp_path/"0131_team.pt").write_bytes(b"changed")
    if reason=="wrong_match":
        p=tmp_path/"team_fallback_0147.json"
        p.write_text(json.dumps(dict(json.loads(p.read_bytes()),record_index=133)))
    if reason=="score":(tmp_path/"0132_result.json").write_text(json.dumps(result(132,660)))
    if reason=="missing":(tmp_path/"0146_team.pt").unlink()
    m,o,info=fb.select(tmp_path,147,model,opt,contract)
    assert m is model and o is opt and not info["applied"]
    assert ("error" not in info)==(reason in ("new_record","stronger_block"))
