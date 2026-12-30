from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.rl import initialize_alliance as init


def test_integrity_check_precedes_tensor_loading(tmp_path):
    path = tmp_path / "wrong.pt"
    path.write_bytes(b"invalid data")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        init._verified_load(path, "0" * 64)


@pytest.mark.skipif(
    not (init.PROJECT_ROOT / "models" / "selected" / init.SUFFIX).exists(),
    reason="selected checkpoint bank is local and excluded from Git",
)
def test_selected_alliance_has_independent_noise_and_critics():
    before = torch.random.get_rng_state()
    with pytest.warns(RuntimeWarning, match="unversioned_front_center"):
        prefix, roles, report = init.initialize_alliance(seed=111, allow_camera_rig_migration=True)
    assert torch.equal(before, torch.random.get_rng_state())
    init.check_initialization(prefix, roles)
    assert all(not param.requires_grad for param in prefix.actor.parameters())
    assert report["roles"]["left"]["mirror_x"]
    assert not torch.equal(
        next(roles["left"].agent.critic.parameters()),
        next(roles["right"].agent.critic.parameters()),
    )
    frames = np.zeros((1, 9, 90, 160), np.uint8)
    pro = np.zeros((1, 30), np.float32)
    actions = [
        role.agent.act(frames, pro, explore=True, generator=role.generator)
        for role in roles.values()
    ]
    assert len({action.tobytes() for action in actions}) == 3
