"""Small template files exercise routing and real digest checks on CPU."""
import hashlib

import pytest


@pytest.fixture
def contact_assets(tmp_path, monkeypatch):
    from frc_rebuilt.rl import match_contacts

    # Geometry tests still open the real USD separately via pxr. Only the
    # configuration tests substitute a local, independently hashed file.
    folder = tmp_path / "assets"
    folder.mkdir()
    for key in ("V7_TEMPLATE", "GUARDED_TEMPLATE"):
        name, _ = getattr(match_contacts, key)
        payload = f"#usda 1.0\n# fixture for {name}\n".encode()
        (folder / name).write_bytes(payload)
        monkeypatch.setattr(match_contacts, key, (name, hashlib.sha256(payload).hexdigest()))
    return folder
