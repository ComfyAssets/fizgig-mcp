"""Keep the suite away from the user's own settings.

An empty, explicitly named configuration file wins over the checkout's .env and the per-user
file, in this process and in every child that inherits its environment. Each test also works in
an empty folder, because the commands report a .env beside them that they ignore. The opt-in
live test needs the real settings, so neither applies there.
"""

import atexit
import os
import tempfile
from pathlib import Path

import fast_records
import pytest
import tool_guard

tool_guard.install()
fast_records.install()

if os.getenv("FIZGIG_LIVE") != "1":
    folder = tempfile.TemporaryDirectory(prefix="fizgig-tests-")
    atexit.register(folder.cleanup)
    empty = Path(folder.name) / "config.env"
    empty.touch(mode=0o600)
    os.environ["FIZGIG_CONFIG"] = str(empty)
    work = Path(folder.name) / "work"
    work.mkdir()

    @pytest.fixture(autouse=True)
    def away_from_the_checkout(monkeypatch):
        monkeypatch.chdir(work)


@pytest.fixture(autouse=True)
def no_comfyui(monkeypatch):
    """A developer's own ComfyUI settings never reach a test; each lab sets what it needs."""
    for name in ("URL", "PROFILES", "LORAS"):
        monkeypatch.delenv("FIZGIG_COMFY_" + name, raising=False)
