import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.rl import train_team as trainer


def test_filling_or_spilling_cannot_farm_match_reward():
    # One robot spills, one steadily loads until the horn, one discharges.
    loads = [[10, 0, 15], [16, 3, 10], [10, 5, 0], [16, 20, 0]]
    shaped = [trainer.pickup_potential(a, b, .12, final=i == 2)
              for i, (a, b) in enumerate(zip(loads, loads[1:]))]
    assert shaped[0][0] > 0 and shaped[1][0] < 0
    total = sum(trainer.overnight.GAMMA**i * r for i, r in enumerate(shaped))
    np.testing.assert_allclose(total, -.12 * np.array(loads[0]), atol=1.e-6)


def test_collection_plan_uses_a_measured_preference_across_restarts(tmp_path):
    model = SimpleNamespace(fullness=SimpleNamespace(capacity=np.array(72.)))
    contract = dict(template="v15")
    cfg = dict(first_index=107, version=1, capacity=84, pickup_weight=.12)
    marker = tmp_path / "team_collection.json"
    assert trainer.collection_plan(tmp_path, contract, 107, {}, model) is None
    assert model.fullness.capacity == 72
    marker.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        trainer.collection_plan(tmp_path, {"template": "v10"}, 107, {}, model)
    with pytest.raises(ValueError):
        trainer.collection_plan(tmp_path, contract, 108, {}, model)
    assert trainer.collection_plan(tmp_path, contract, 107, {}, model) == cfg
    assert model.fullness.capacity == 84
    previous = dict(collection_plan=cfg)
    assert trainer.collection_plan(tmp_path, contract, 115, previous, model) == cfg
    marker.write_text(json.dumps(dict(cfg, capacity=88)))
    with pytest.raises(ValueError):
        trainer.collection_plan(tmp_path, contract, 108, previous, model)
    marker.unlink()
    with pytest.raises(ValueError):
        trainer.collection_plan(tmp_path, contract, 108, previous, model)
