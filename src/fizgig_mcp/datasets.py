"""Training folders as opaque handles, and the file facts every dataset tool binds to.

A dataset is named as "current" (the folder on Fizgig's Start tab, GET /api/state), a run handle
(that run's image_folder in GET /api/runs), a configured library name or an earlier ds- handle.
Replies carry ds- and img- handles only: img-<sha256(file name)[:12]> names a picture within its
dataset, so no file name, folder or path leaves the MCP.

Upstream facts (Fizgig 56dfb585): pictures are the folder's top-level files in training's image
formats, masks left out (dataset/automask.py pictures()); a mask is <stem>-masklabel.<ext> beside
its picture, matched case-insensitively (dataset/masks.py mask_for_stem); a caption is
<stem><caption extension>.
"""

import hashlib
import os
import stat
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field

from .catalog import configured_paths
from .client import Problem, digest
from .jobs import check
from .review_files import open_file, safe_folder

PICTURE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif"})
MASK_SUFFIX = "-masklabel"
MASK_EXTS = (".png", ".webp", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
LIMIT_PICTURES = 5000
LIMIT_ENTRIES = 20000

DatasetRef = Annotated[
    str, Field(pattern=r"^(current|ds-[a-f0-9]{24}|run-[a-f0-9]{24,32}|[\w.-]{1,64})$")
]
ImageId = Annotated[str, Field(pattern=r"^img-[a-f0-9]{12}$")]


def caption_extension(ext):
    """Never a picture, mask or Fizgig data file: a write would overwrite it."""
    if ext.lower() in PICTURE_EXTS | set(MASK_EXTS) | {
        ".json",
        ".jsonl",
        ".safetensors",
    }:
        raise ValueError("A caption extension cannot be a picture or data extension.")
    return ext


CaptionExt = Annotated[
    str,
    Field(pattern=r"^\.[A-Za-z0-9_]{1,12}$"),
    AfterValidator(caption_extension),
]


def image_id(name):
    return "img-" + hashlib.sha256(name.encode()).hexdigest()[:12]


def file_sha(path):
    """SHA-256 of a regular file, None when it is missing, a link or unreadable."""
    try:
        fd = open_file(path)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(os.dup(fd), "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None
    finally:
        os.close(fd)


def same_path(a, b):
    """Same folder after links are resolved (stricter than Fizgig's abspath).

    The disk decides, since only it knows whether it ignores case; normcase does nothing on
    macOS. The paths are compared only when one of them cannot be looked at."""
    if not a or not b:
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        pass
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(
        os.path.realpath(str(b))
    )


def one_entry(a, b):
    """Whether two names reach one file with no link followed: a link beside a file is another
    entry, and Fizgig would write through it."""
    try:
        return os.path.samestat(os.lstat(a), os.lstat(b))
    except OSError:
        return False


def is_mask(name):
    return Path(name).stem.lower().endswith(MASK_SUFFIX)


# Other files that carry a <stem><ext> caption: clips and recordings (web/captions.py).
MEDIA_EXTS = PICTURE_EXTS | {".mp4", ".wav", ".mp3", ".flac", ".m4a"}


@dataclass(frozen=True)
class Picture:
    name: str
    stamp: tuple  # (size, mtime_ns)
    caption: str | None  # caption file name, when present
    caption_stamp: tuple | None
    mask: str | None  # mask file name, when present
    mask_stamp: tuple | None

    @property
    def id(self):
        return image_id(self.name)


@dataclass(frozen=True)
class Snapshot:
    folder: Path
    ext: str
    pictures: tuple = ()
    others: tuple = field(default=())  # other top-level file names

    @property
    def by_id(self):
        return {p.id: p for p in self.pictures}

    @property
    def binding(self):
        """Every picture, caption and mask by name, size and mtime: any change breaks it."""
        return digest(
            [
                [p.name, p.stamp, p.caption, p.caption_stamp, p.mask, p.mask_stamp]
                for p in self.pictures
            ]
        )

    def mask_shas(self):
        return {p.name: file_sha(self.folder / p.mask) for p in self.pictures if p.mask}

    def caption_path(self, picture):
        name = picture.caption or Path(picture.name).stem + self.ext
        return self.folder / name


def stamp_of(entry):
    s = entry.stat(follow_symlinks=False)
    return (s.st_size, s.st_mtime_ns)


def snapshot(folder, ext=".txt"):
    """The folder's pictures with their caption and mask files, from one directory listing."""
    try:
        caption_extension(ext)
    except ValueError as e:
        raise Problem(str(e)) from None
    files = {}
    try:
        with os.scandir(folder) as entries:
            for n, entry in enumerate(entries, 1):
                check(n <= LIMIT_ENTRIES, "The dataset folder holds too many files.")
                if entry.is_file(follow_symlinks=False):
                    files[entry.name] = stamp_of(entry)
    except OSError:
        raise Problem("The dataset folder cannot be read.") from None
    ordered = sorted(files)
    lower = {name.lower(): name for name in reversed(ordered)}
    pictures = []
    for name in ordered:
        if Path(name).suffix.lower() not in PICTURE_EXTS or is_mask(name):
            continue
        stem = Path(name).stem
        caption = stem + ext if stem + ext in files else lower.get((stem + ext).lower())
        # In another case it is this picture's caption only if the disk says so.
        if caption not in (None, stem + ext) and not one_entry(
            Path(folder) / caption, Path(folder) / (stem + ext)
        ):
            caption = None
        mask = next(
            (
                (stem + MASK_SUFFIX + e)
                if (stem + MASK_SUFFIX + e) in files
                else lower[(stem + MASK_SUFFIX + e).lower()]
                for e in MASK_EXTS
                if (stem + MASK_SUFFIX + e) in files
                or (stem + MASK_SUFFIX + e).lower() in lower
            ),
            None,
        )
        pictures.append(
            Picture(
                name,
                files[name],
                caption,
                files[caption] if caption else None,
                mask,
                files[mask] if mask else None,
            )
        )
    check(
        len(pictures) <= LIMIT_PICTURES, "The dataset folder holds too many pictures."
    )
    used = {x for p in pictures for x in (p.name, p.caption, p.mask) if x}
    return Snapshot(
        Path(folder), ext, tuple(pictures), tuple(sorted(set(files) - used))
    )


def chosen_pictures(snap, images):
    """The pictures behind img- ids. Refused when one shares its stem with another picture,
    clip or recording, whatever the case: they share one caption and mask."""
    by_id = snap.by_id
    check(all(i in by_id for i in images), "A picture is not in this dataset.")
    chosen = [by_id[i] for i in images]
    stems = Counter(
        Path(name).stem.casefold()
        for name in (*(p.name for p in snap.pictures), *snap.others)
        if Path(name).suffix.lower() in MEDIA_EXTS and not is_mask(name)
    )
    shared = [p.id for p in chosen if stems[Path(p.name).stem.casefold()] > 1]
    check(
        not shared,
        f"{len(shared)} chosen picture(s) share a name with another file that differs only "
        f"in its extension, and so its caption ({', '.join(shared[:5])}). Rename one first.",
    )
    return chosen


def writable_roots():
    return configured_paths("FIZGIG_DATASETS", list)


class Datasets:
    """Workbench mixin: resolve a DatasetRef to (ds handle, folder)."""

    def dataset(self, ref):
        if ref.startswith("ds-"):
            folder = self.store.get("ds", ref)["path"]
        elif ref == "current":
            folder = self.api("state").get("image_folder")
        elif ref.startswith("run-"):
            origin = self.store.get("run", ref)
            current = next(
                (
                    r
                    for r in self.api("runs")["runs"]
                    if r.get("id") == origin["id"] and r.get("lora") == origin["lora"]
                ),
                None,
            )
            check(current, "That run is no longer in Fizgig's history.")
            folder = current.get("image_folder")
        else:
            check(
                ref in self.libraries,
                "Unknown dataset. Use current, a run or a library.",
            )
            folder = str(self.libraries[ref])
        check(
            isinstance(folder, str) and folder.strip(),
            "No training folder chosen. Choose it on Fizgig's Start tab first.",
        )
        path = Path(folder)
        check(
            path.is_absolute() and safe_folder(path),
            "The training folder is missing, a link or not a plain folder.",
        )
        return self.dataset_handle(path), path

    def dataset_handle(self, path):
        return self.store.handle("ds", dict(path=str(path)))

    def writable(self, folder):
        """FIZGIG_DATASETS is required for any dataset write and must contain the folder."""
        roots = writable_roots()
        check(
            roots,
            "Dataset writes are off: set FIZGIG_DATASETS to a JSON array of the folders "
            "the MCP may change, then restart it.",
        )
        check(
            any(folder.resolve().is_relative_to(r) for r in roots),
            "This dataset is outside FIZGIG_DATASETS. Nothing was planned.",
        )
