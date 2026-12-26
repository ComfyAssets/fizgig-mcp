"""Whether a file or folder is gone. The one place that decides it.

Only the system's own "there is no such thing" counts. A path that cannot be read, or that is
relative to a folder of Fizgig's that this program does not know, is unknown, and a file that is
there with other content is changed, not gone. Asked about a folder, a file in its place does
not count as one.
"""

import os
import stat
from typing import Literal

HINT = (
    "It was moved, renamed or deleted, or its disk is not connected. Its record in Fizgig's "
    "history stays."
)
RUN_FOLDER = (
    f"This run's output folder no longer exists, nor do the files in it. {HINT}"
)
LIBRARY = "This library folder no longer exists, or its disk is not connected."
LORA = "This LoRA file no longer exists: it was moved, renamed or deleted. List again."
PHOTO = "This reference photo no longer exists: it was moved, renamed or deleted."
NOTHING_LISTED = (
    "Fizgig listed no finished LoRA of this run. Perhaps none was saved, the files were moved or "
    "deleted, the newest was saved only seconds ago (try again), or the folder cannot be read."
)

Presence = Literal["present", "missing", "unknown", "none"]


def presence(path: str | os.PathLike | None, folder: bool = False) -> Presence:
    if not path:
        return "none"
    if not os.path.isabs(path):
        return "unknown"
    try:
        mode = os.stat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except (OSError, ValueError):
        return "unknown"
    return "missing" if folder and not stat.S_ISDIR(mode) else "present"


def is_gone(path: str | os.PathLike | None, folder: bool = False) -> bool:
    return presence(path, folder) == "missing"
