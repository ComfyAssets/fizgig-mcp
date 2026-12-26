"""curate-snapshot.json, the record Curate writes into a frozen export, read when it is there.

Nothing here is needed: a folder without the record is treated as any other. The shape is Curate's
crates/curate-core/src/snapshot.rs (formats 1 and 2): files lists each file's item, role, name
relative to the folder and content {sha256, len}; the snapshot's id is the SHA-256 of the record.
It is untrusted text, so its names are only compared with files of the folder itself.
"""

import hashlib
import json
from pathlib import PurePosixPath
from typing import Annotated, Literal, NamedTuple

from pydantic import BaseModel, Field, ValidationError

from .datasets import PICTURE_EXTS
from .review_files import ReviewError, read_private

NAME = "curate-snapshot.json"
NEWEST_FORMAT = 2
LIMIT_BYTES = 32 * 1024**2


class Content(BaseModel):
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class RecordedFile(BaseModel):
    item: Annotated[int, Field(ge=0)]
    role: Literal["media", "caption", "mask"]
    name: Annotated[str, Field(min_length=1, max_length=1024)]
    content: Content


class Record(BaseModel):
    format: Annotated[int, Field(ge=1, le=NEWEST_FORMAT, strict=True)]
    files: list[RecordedFile]


class Match(NamedTuple):
    """How a folder compares with its record. items maps a media file name to Curate's number."""

    state: str  # matches, differs, not_covered (clips or sub-folders) or unreadable
    snapshot: str | None
    differences: list
    items: dict
    written: float | None  # when the record was written, by its file date


def own_picture(file):
    """Whether a recorded medium is a picture of the folder itself, as the dataset tools list."""
    path = PurePosixPath(file.name)
    return len(path.parts) == 1 and path.suffix.lower() in PICTURE_EXTS


def compare(folder, found):
    """None without a record. found: {file name: (role, sha256)} of the folder's own files."""
    path = folder / NAME
    unreadable = Match("unreadable", None, [], {}, None)
    try:
        data = read_private(path, LIMIT_BYTES)
        if data is None:
            return None
        written = path.stat().st_mtime
        record = Record.model_validate(json.loads(data))
    except (ReviewError, OSError, ValidationError, ValueError, RecursionError):
        return unreadable
    recorded = {f.name: f for f in record.files}
    if len(recorded) != len(record.files):
        return unreadable
    if any(not own_picture(f) for f in record.files if f.role == "media"):
        return Match("not_covered", None, [], {}, written)
    differences = [
        dict(
            problem="changed" if name in found else "missing",
            role=f.role,
            sha256=f.content.sha256,
        )
        for name, f in recorded.items()
        if found.get(name) != (f.role, f.content.sha256)
    ] + [
        dict(problem="added", role=role, sha256=sha)
        for name, (role, sha) in found.items()
        if name not in recorded
    ]
    if differences:
        return Match("differs", None, differences, {}, written)
    items = {name: f.item for name, f in recorded.items() if f.role == "media"}
    return Match(
        "matches", hashlib.sha256(data).hexdigest(), differences, items, written
    )
