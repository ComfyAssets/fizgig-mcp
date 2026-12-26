"""Why a test cannot run on this system. A skip needs one of these reasons."""

import os

import pytest

from fizgig_mcp.review_files import FOLDER_HANDLES

# The refusal itself is tested on every system, in test_windows_start.py.
NO_PRIVATE_FOLDERS = "private review folders need Unix folder handles; refused here"
private_folders = pytest.mark.skipif(not FOLDER_HANDLES, reason=NO_PRIVATE_FOLDERS)
unix_modes = pytest.mark.skipif(
    os.name != "posix", reason="this system has no Unix file modes"
)
unreadable_files = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="chmod cannot make a file unreadable here (root or no Unix modes)",
)
fifos = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="this system has no named pipes"
)
change_times = pytest.mark.skipif(
    os.name == "nt", reason="Windows st_ctime is the creation time, not the last change"
)


def need_private_folders() -> None:
    """The same skip, for a fixture or helper that opens a review folder."""
    if not FOLDER_HANDLES:
        pytest.skip(NO_PRIVATE_FOLDERS)


def child_environment() -> dict[str, str]:
    """PATH and what Windows needs to start a program; nothing of the user's own settings."""
    kept = ("PATH", "SYSTEMROOT", "TEMP", "TMP")
    return {name: os.environ[name] for name in kept if name in os.environ}
