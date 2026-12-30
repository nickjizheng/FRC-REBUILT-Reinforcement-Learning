"""Team controls. FRC_MATCH_GUARDS=0 restores the historical defaults."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

_KEYS = ("FRC_VOLLEY_RETRY", "FRC_RETURN_SPLIT", "FRC_UPRIGHT_CLEARANCE")
_team = ContextVar("team_session", default=False)


def enabled(name):
    if name not in _KEYS:
        raise KeyError(name)
    key = name if name in os.environ else "FRC_MATCH_GUARDS"
    value = os.getenv(key, "1" if _team.get() else "0")
    if value not in ("0", "1"):
        raise ValueError(f"{key} must be 0 or 1")
    return value == "1"


def record():
    return {key: enabled(key) for key in _KEYS}


@contextmanager
def team_session():
    """Enable guards in the team driver only, including frozen evaluations."""
    token = _team.set(True)
    try:
        record()  # Reject a malformed switch before initializing Isaac.
        yield
    finally:
        _team.reset(token)
