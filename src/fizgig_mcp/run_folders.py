"""The folders a run read besides its training folder, as its saved settings name them.

Upstream facts (Fizgig 56dfb585): families/form.py CONCEPT_ROWS[:concept_count - 1] are the further
subjects; launch.py reg_folder() is a fine-tune's FAMILY_FT_REG_DIR or a standard LoRA's
FAMILY_REG_DIR with its tick on; an edit reads its originals and, with the second choice of
FAMILY_EDIT_PICTURES, extra pictures; a slider made from pairs reads its other end (form.py
inputs(): every source but "Prompts" is pairs). Sub-folders and detail crops are the training
folder's own only (launch.py run_subfolders).

The form keeps the settings of controls that a mode switches off, so effective() leaves those out
as inputs() and launch.py do. Which modes a family has is in its description, not in the settings.

Settings that are there name every folder the run can read: form.py inputs() fills a missing
switch with "off" and a missing folder with "".
"""

import os
from pathlib import Path
from typing import Literal

from .caption_files import scope
from .dataset_crops import CROPS_DIR
from .datasets import same_path
from .settings_form import subjects

SUBJECTS = ("FAMILY_CONCEPT_DIR", "FAMILY_CONCEPT_DIR3", "FAMILY_CONCEPT_DIR4")
KEYS = (
    *SUBJECTS,
    "FAMILY_REG_DIR",
    "FAMILY_FT_REG_DIR",
    "FAMILY_EDIT_DIR",
    "FAMILY_EDIT_EXTRAS_DIR",
    "FAMILY_SLIDER_DIR",
)
WITH_EXTRAS = "The photo + extra pictures"
CROPS_SWITCH = "fizgig_detail_crops.json"
# Families at 56dfb585 that offer regularisation, several subjects, DOP and Isolation. In one that
# is not listed a switch may do nothing, so there it never frees a folder.
ALL_MODES = frozenset(
    "anima anima_29b fibo2 flux3 ideogram46 klein krea2 minimax_image moss_image qwen_image21 "
    "sdxl zimage zimage_base".split()
)
NO_CROPS = frozenset({"acestep15xl", "minimax", "vimoo"})  # songs and clips
SWITCHES = ("kind", "multiconcept", "regularisation", "ft_regularisation")
Use = Literal["training", "further", "possible", "unknown"]


def path_of(value) -> Path | None:
    """A folder setting as a path, relative or not, None when it is blank."""
    return Path(value.strip()) if isinstance(value, str) and value.strip() else None


def folder_of(values, key):
    """The folder a setting names, None when it is blank or not an absolute path."""
    path = path_of(values.get(key))
    return path if path and path.is_absolute() else None


def named_folders(values):
    """Every folder the settings name, used by the run or not: none is a place to write to."""
    return [f for k in KEYS if (f := folder_of(values, k))]


def effective(values: dict, family: str | None) -> dict:
    """scope() without what the run's mode switches off, whatever the form still holds."""
    found = scope(values)
    kind = found["kind"]
    if kind not in ("standard", "unknown"):
        found["regularisation"] = found["multi_person"] = False
    pairs = kind in ("edit", "slider")
    listed = family in ALL_MODES
    if pairs or (listed and kind == "standard" and values.get("FAMILY_REG_ON") is True):
        found.update(multiconcept=False, dop=False, multi_person=False)
    several = [found[k] for k in ("multiconcept", "dop", "multi_person")]
    if pairs or (listed and True in several):
        found["subfolders"] = False
    return found


def used_keys(values, family=None):
    """[(what it is used for, setting)] of the further folders the run reads."""
    found = effective(values, family)
    kind = found["kind"]
    used = []
    if found["multiconcept"] is not False:
        further = SUBJECTS[: subjects(values) - 1]
        used += [(f"subject_{n}", key) for n, key in enumerate(further, 2)]
    if found["ft_regularisation"] is True:
        used.append(("regularisation", "FAMILY_FT_REG_DIR"))
    elif found["regularisation"] is True and kind == "standard":
        used.append(("regularisation", "FAMILY_REG_DIR"))
    if kind == "edit":
        used.append(("edit_originals", "FAMILY_EDIT_DIR"))
        if values.get("FAMILY_EDIT_PICTURES") == WITH_EXTRAS:
            used.append(("edit_extras", "FAMILY_EDIT_EXTRAS_DIR"))
    if kind == "slider" and values.get("FAMILY_SLIDER_SOURCE") != "Prompts":
        used.append(("slider_other_end", "FAMILY_SLIDER_DIR"))
    return used


def takes_crops(found, family):
    """Whether a run in this mode trains detail crops when the folder is switched to them."""
    return (
        family not in NO_CROPS
        and found["kind"] in ("standard", "unknown")
        and found["multi_person"] is not True
    )


def secondary_folders(values, family=None, main=None, crops=False):
    """([(what it is used for, folder or None)], whether that is all the run read). None for the
    second part when the settings do not say. main: the training folder, whose detail crops may
    have trained too; no record says so, except a loss log that names one (crops)."""
    found = effective(values, family)
    folders = [(use, folder_of(values, key)) for use, key in used_keys(values, family)]
    # Sub-folders are not listed, and Isolation also trains on pictures it composes itself.
    if crops or True in (found["subfolders"], found["multi_person"]):
        return folders, False
    if None in [f for _, f in folders]:
        return folders, False
    maybe_crops = (
        main is not None
        and takes_crops(found, family)
        and any(os.path.lexists(Path(main) / n) for n in (CROPS_DIR, CROPS_SWITCH))
    )
    return folders, None if maybe_crops or "unknown" in found.values() else True


def meets(path: Path, folder: Path) -> bool | str:
    """Whether path is this folder: True, False, or "possible" for a relative path whose parts
    the folder ends with. Fizgig resolves those against a folder of its own that it does not
    tell. The disk compares the names, so its case rule holds."""
    if path.is_absolute():
        return same_path(path, folder)
    parts = [
        x for x in Path(os.path.normpath(path)).parts if x not in ("..", path.anchor)
    ]
    if not parts or len(parts) > len(folder.parents):
        return False
    ends = folder.parents[len(parts) - 1].joinpath(*parts)
    return "possible" if same_path(ends, folder) else False


def use_of(
    folder: Path, main: str | None, values: dict | None, family: str | None = None
) -> Use | None:
    """How a run that trains on main with these settings uses a folder, None when it does not.

    training: it is main. further: another folder the run reads. possible: the settings leave
    open whether the run reads it, or name it by a relative path. Without settings that is a
    folder beside or inside main. unknown: nothing points to this folder, but not every folder
    of the run is known."""
    folder, home = Path(os.path.realpath(folder)), path_of(main)
    if home and (here := meets(home, folder)):
        return "training" if here is True else "possible"
    inside = home and next((m for p in folder.parents if (m := meets(home, p))), False)
    if not isinstance(values, dict) or not values:
        beside = home and meets(home.parent, folder.parent)
        return "possible" if inside or beside else "unknown"
    found = effective(values, family)
    crops = (
        inside
        and takes_crops(found, family)
        and any(meets(home / CROPS_DIR, p) for p in (folder, *folder.parents))
    )
    used = [path_of(values.get(key)) for _, key in used_keys(values, family)]
    if "unknown" in [found[k] for k in SWITCHES]:
        maybe = [path_of(values.get(key)) for key in KEYS]
    else:
        maybe = []
    hits = [meets(p, folder) for p in used if p]
    if True in hits or (inside is True and (crops or found["subfolders"] is True)):
        return "further"
    if (
        "possible" in hits
        or (inside and (crops or found["subfolders"] is not False))
        or any(meets(p, folder) for p in maybe if p)
    ):
        return "possible"
    relative = any(p and not p.is_absolute() for p in (home, *used, *maybe))
    return "unknown" if relative else None


def locked(use: Use | None) -> bool | str:
    """use_of() as the read-only tools report it: True, False or "unknown"."""
    return {None: False, "training": True, "further": True}.get(use, "unknown")
