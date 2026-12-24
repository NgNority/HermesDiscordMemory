"""Shared pytest configuration and Hermes Agent fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_HERMES_CLONE = Path("/tmp/hermes-agent")
if _HERMES_CLONE.is_dir() and str(_HERMES_CLONE) not in sys.path:
    sys.path.insert(0, str(_HERMES_CLONE))


@pytest.fixture
def hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated HERMES_HOME directory and reset Hermes home-key caches."""
    home = tmp_path / "hermes_profile"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    import hermes_constants

    hermes_constants.reset_hermes_home_key_cache()
    yield home
    hermes_constants.reset_hermes_home_key_cache()
