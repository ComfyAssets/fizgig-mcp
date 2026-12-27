"""get_mask_info: which pictures of a training folder have a mask, folder by folder.

Upstream facts (Fizgig 56dfb585): GET /api/masks/info?folder= (web/server.py) counts one folder's
top level: pictures, with_mask, kinds (automask.KINDS, the masks Fizgig can make), available and
sam {path, ...}. A mask is a grayscale <stem>-masklabel file: nothing records which kind made it.
Training reads sub-folders at any depth with the Training tab's tick (families/launch.py
subfolders()), never hidden ones or the folders Fizgig makes itself (is_own_subfolder()); detail
crops are trained from one size folder under fizgig_detail_crops/.
"""

import hashlib
import os
import re
from collections import Counter
from pathlib import Path

from .client import Problem
from .datasets import MASK_EXTS, DatasetRef, is_mask, snapshot
from .jobs import check
from .review_files import is_link

MAX_FOLDERS = 50  # listed, one Fizgig request each
MAX_SCANNED = 2000
OWN_FOLDERS = {
    "excluded_by_look": "excluded",
    "excluded_duplicates": "excluded",
    "removed": "removed",
    "detail_masters": "originals",
    "fizgig_detail_crops": "detail_crops",
}
ORIGINALS = re.compile(r"originals(_\d+)?", re.I)
TRAINABLE = ("training_folder", "subfolder")


def role_of(rel):
    if not rel.parts:
        return "training_folder"
    for part in rel.parts:
        if ORIGINALS.fullmatch(part):
            return "originals"
        if role := OWN_FOLDERS.get(part.lower()):
            return role
    return "subfolder"


def folder_id(rel):
    """An opaque name, stable within its dataset: a sub-folder's name can be private."""
    if not rel.parts:
        return "top"
    return "sub-" + hashlib.sha256(rel.as_posix().encode()).hexdigest()[:12]


def percent(part, whole):
    return round(100 * part / whole, 1) if whole else None


def walk(folder, deep):
    """([relative folders], links skipped), the training folder first."""
    found, links = [Path()], 0
    if not deep:
        return found, links
    try:
        for root, dirs, _ in os.walk(folder):
            keep = []
            for name in sorted(d for d in dirs if not d.startswith(".")):
                path = Path(root, name)
                if is_link(path):
                    links += 1
                    continue
                keep.append(name)
                found.append(path.relative_to(folder))
                check(
                    len(found) <= MAX_SCANNED,
                    "The dataset holds too many sub-folders.",
                )
            dirs[:] = keep
    except OSError:
        raise Problem("A sub-folder of the dataset cannot be read.") from None
    return found, links


def count_masks(folder, rel):
    """One folder's row, from its own listing."""
    snap = snapshot(folder / rel)
    masks = {p.mask for p in snap.pictures if p.mask}
    with_mask = sum(1 for p in snap.pictures if p.mask)
    total = len(snap.pictures)
    return dict(
        folder=folder_id(rel),
        role=role_of(rel),
        depth=len(rel.parts),
        pictures=total,
        with_mask=with_mask,
        without_mask=total - with_mask,
        coverage_percent=percent(with_mask, total),
        mask_formats=dict(Counter(Path(m).suffix.lower()[1:] for m in sorted(masks))),
        orphan_masks=sum(
            1
            for name in snap.others
            if is_mask(name) and Path(name).suffix.lower() in MASK_EXTS
        ),
    )


class MaskInfo:
    """Workbench mixin: read-only mask coverage."""

    def get_mask_info(self, dataset: DatasetRef, subfolders: bool = True):
        """Mask coverage of a training folder, per folder: pictures with and without a -masklabel mask, coverage percent, mask file formats and masks whose picture is gone, for the folder itself and each sub-folder holding pictures (role: subfolder, detail_crops, originals, excluded, removed), plus the mask kinds Fizgig can make here. Totals cover the folder and its ordinary sub-folders, which train only with Fizgig's sub-folder tick. Fizgig does not record which kind made a mask. dataset is "current" (the Start tab's folder), a run handle, a library name or a ds- handle. Read-only; counts and opaque folder ids, no names."""
        handle, folder = self.dataset(dataset)
        found, links = walk(folder, subfolders)
        rows = [(rel, count_masks(folder, rel)) for rel in found]
        rows = [
            (rel, r)
            for rel, r in rows
            if not rel.parts or r["pictures"] or r["orphan_masks"]
        ]
        listed = rows[:MAX_FOLDERS]
        infos = [self.api("masks/info", folder=str(folder / rel)) for rel, _ in listed]
        for (_, row), info in zip(listed, infos, strict=True):
            row["agrees_with_fizgig"] = (
                info.get("pictures"),
                info.get("with_mask"),
            ) == (
                row["pictures"],
                row["with_mask"],
            )
        training = [r for _, r in rows if r["role"] in TRAINABLE]
        totals = {
            k: sum(r[k] for r in training)
            for k in ("pictures", "with_mask", "without_mask", "orphan_masks")
        }
        totals["coverage_percent"] = percent(totals["with_mask"], totals["pictures"])
        top = infos[0]
        return dict(
            dataset=handle,
            folders=[r for _, r in listed],
            folder_count=len(rows),
            folders_omitted=len(rows) - len(listed),
            linked_folders_skipped=links,
            totals=totals,
            kinds_available=sorted(top.get("kinds") or {})
            if top.get("available")
            else [],
            sam_available=bool((top.get("sam") or {}).get("path")),
            mask_kind_recorded=False,
        )
