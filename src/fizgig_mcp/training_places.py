"""Where a new training may read and write: the configured roots, named without absolute paths.

A training folder lies inside FIZGIG_DATASETS. An output folder is a new folder directly inside
Fizgig's own LoRA output folder or inside an entry of FIZGIG_OUTPUTS. A reply names either by its
root and the name below it. Nothing here makes a folder: Fizgig does when the run starts.
"""

import os
import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Annotated

from pydantic import Field

from .catalog import configured_paths
from .client import Problem
from .datasets import PICTURE_EXTS, is_mask, same_path, snapshot, writable_roots
from .jobs import check
from .mask_info import role_of
from .review_files import is_link, safe_folder

OutputRoot = Annotated[str, Field(pattern=r"^(fizgig|outputs-[1-9][0-9]?)$")]
FIZGIG = "fizgig"
MAX_DEPTH = 4  # folders below a root
MAX_SCANNED = 2000
MAX_LISTED = 200
PLAIN_NAME = re.compile(r"\w[\w .()+-]{0,79}")
# Windows opens a device for these names, whatever their extension.
DEVICES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{x}{n}" for x in ("COM", "LPT") for n in "0123456789\u00b9\u00b2\u00b3"]
)


@dataclass(frozen=True)
class Root:
    key: str
    label: str
    path: Path

    def text(self, name):
        return f"{self.label} / {name}"


def dataset_roots():
    roots = writable_roots()
    check(
        roots,
        "Set FIZGIG_DATASETS to a JSON array of the folders that hold your training folders, "
        "then restart the MCP.",
    )
    return [
        Root(f"datasets-{n}", f"FIZGIG_DATASETS entry {n}", path)
        for n, path in enumerate(roots, 1)
    ]


def output_roots(preferred):
    """preferred: the LoRA output folder in Fizgig's Preferences, as GET /api/prefs resolves it."""
    found = []
    if isinstance(preferred, str) and os.path.isabs(preferred):
        path = Path(os.path.realpath(preferred))
        found.append(Root(FIZGIG, "Fizgig's LoRA output folder", path))
    return found + [
        Root(f"outputs-{n}", f"FIZGIG_OUTPUTS entry {n}", path)
        for n, path in enumerate(configured_paths("FIZGIG_OUTPUTS", list), 1)
    ]


def relative_name(folder: PurePath, root: PurePath) -> str | None:
    """The folder's name below a root with forward slashes, "." for the root, None outside it."""
    if not folder.is_relative_to(root):
        return None
    name = folder.relative_to(root).as_posix()
    return "".join(c if c.isprintable() else "?" for c in name)


def as_fizgig_reads(path):
    """Refuse a path that Fizgig would shorten: it strips the training and output folder
    (web/server.py _plan), so a name with an outer space can mean the folder beside it."""
    check(
        str(path) == str(path).strip(),
        "This folder's name ends in a space, which Fizgig leaves out, so it would use another "
        "folder. Rename the folder.",
    )


def training_folder(path):
    """(root, name) of a training folder, or a refusal."""
    as_fizgig_reads(path)
    check(
        safe_folder(path),
        "The training folder is missing, reached through a link or not a plain folder.",
    )
    for root in dataset_roots():
        if name := relative_name(path, root.path):
            return root, name
    raise Problem("This training folder is outside FIZGIG_DATASETS.")


def plain_name(name):
    """A LoRA or folder name that means one plain folder on Linux, macOS and Windows."""
    check(
        PLAIN_NAME.fullmatch(name)
        and name[-1] not in " ."
        and name.partition(".")[0].strip().upper() not in DEVICES
        and unicodedata.is_normalized("NFC", name),
        "Use a plain name of up to 80 letters, digits, spaces and . _ - + ( ). It starts with a "
        "letter, digit or _ and does not end with a space or dot. A path is not accepted.",
    )
    return name


def folded(name):
    return unicodedata.normalize("NFC", name).casefold()


def new_folder(root: Path, name: str) -> Path:
    """root/name, refused when anything has that name, an empty folder too. Another spelling in
    upper or lower case is taken as well: it is the same folder on many disks."""
    folder = root / plain_name(name)
    as_fizgig_reads(root)
    try:
        check(
            root.is_dir() and os.path.realpath(root) == str(root),
            "The place for the output is missing or leads elsewhere. Make that folder or "
            "correct the setting.",
        )
        there = [x for x in os.listdir(root) if folded(x) == folded(name)]
        check(
            not any(is_link(root / x) for x in there),
            "A link has the name of the output folder. Choose another name.",
        )
    except OSError:
        raise Problem("The place for the output cannot be read.") from None
    check(
        not there,
        "The output place already has a folder or file with this name. Choose another name.",
    )
    return folder


def holds_pictures(folder):
    try:
        with os.scandir(folder) as entries:
            return any(
                Path(x.name).suffix.lower() in PICTURE_EXTS and not is_mask(x.name)
                for x in entries
            )
    except OSError:
        raise Problem("The place for the output cannot be read.") from None


def outside_training(output: Path, folders):
    """Refuse an output folder inside a folder that a run trains on or a new one could."""
    above = [output, *output.parents]
    inside = any(same_path(p, f) for f in {str(f) for f in folders} for p in above)
    check(
        not inside,
        "The output folder would lie inside a training folder. Choose another output_root.",
    )
    for root in writable_roots():
        for p in above[1:]:
            check(
                not p.is_relative_to(root) or not holds_pictures(p),
                "The output folder would lie inside a folder of pictures. Choose another "
                "output_root.",
            )


def picture_folders(roots):
    """([(root, path, snapshot)], links skipped, folders whose name Fizgig would misread,
    whether that is every folder). Hidden folders and those Fizgig makes are left out."""
    found, seen, links, odd, complete = [], set(), 0, 0, True
    waiting = deque((root, root.path, 0) for root in roots)
    while waiting:
        root, folder, depth = waiting.popleft()
        if folder in seen:
            continue
        if len(seen) >= MAX_SCANNED or len(found) >= MAX_LISTED:
            return found, links, odd, False
        seen.add(folder)
        try:
            snap = snapshot(folder)
            below = []
            for name in sorted(os.listdir(folder)):
                path = folder / name
                if name.startswith(".") or not path.is_dir():
                    continue
                if is_link(path):
                    links += 1
                elif role_of(path.relative_to(root.path)) == "subfolder":
                    below.append(path)
        except (Problem, OSError):
            complete = False  # unreadable, or too many files
            continue
        if snap.pictures and str(folder) != str(folder).strip():
            odd += 1
        elif snap.pictures:
            found.append((root, folder, snap))
        if depth < MAX_DEPTH:
            waiting.extend((root, path, depth + 1) for path in below)
        elif below:
            complete = False
    return found, links, odd, complete
