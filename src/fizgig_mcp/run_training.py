"""What one LoRA trained with, for compare_runs: every recorded setting and its dataset's files.

The LoRA file is untrusted text: only numbers, switches and field names leave here, everything
else is compared by digest. A dataset is read as it is today, with the reasons when it may not be
what the run read. None means unknown.
"""

import re

from .caption_files import preprocessing, scope
from .client import Problem, digest
from .datasets import file_sha, snapshot
from .matched_evidence import NOT_SET, NOT_USED
from .recipe import effective, figure, record, section, switch, token
from .review_files import safe_folder

# Recorded per file but a result, a count of the dataset or a time: not a setting.
RESULTS = frozenset(
    "epoch epochs steps max_steps steps_per_epoch best_epoch best_val_loss current_lr "
    "base_model training_seconds trained_resolutions dataset_counts base_precision img_count".split()
)
# Already in the effective recipe.
IN_RECIPE = frozenset(
    "network optimizer.type optimizer.learning_rate optimizer.adaptive_lr "
    "optimizer.adaptive_lr_min optimizer.adaptive_lr_max optimizer.ema_decay "
    "memory.base_precision training_features.masked_training training_features.face_boost "
    "training_features.dop training_features.regularisation_images".split()
)
# Older ss_ keys that repeat the above, and per-file facts.
SS_SKIPPED = frozenset(
    "seed epoch steps num_epochs max_train_steps num_batches_per_epoch num_train_images "
    "num_reg_images dataset_dirs reg_dataset_dirs bucket_info training_started_at "
    "training_finished_at network_dim network_alpha lokr_factor learning_rate optimizer "
    "batch_size_per_device gradient_accumulation_steps base_precision masked_images "
    "masked_training fizgig_reg_images sd_model_name output_name trigger_word".split()
)
RESOLUTION = re.compile(r"\(?(\d{2,5})(?:x|, ?)(\d{2,5})\)?")

# -- training


def flatten(value, prefix="", depth=0):
    """{dotted name: leaf} of nested settings, without results and recipe fields."""
    if depth > 20:
        return {}
    found = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if key in RESULTS or name in IN_RECIPE:
            continue
        if isinstance(item, dict):
            found |= flatten(item, f"{name}.", depth + 1)
        else:
            found[name] = item
    return found


def plain_resolution(value):
    """A size that Fizgig wrote as a pair or as text, as "1024x1024". None for anything else."""
    if isinstance(value, list) and len(value) == 2:
        value = "x".join(map(str, value))
    found = RESOLUTION.fullmatch(value) if isinstance(value, str) else None
    return f"{found[1]}x{found[2]}" if found else None


def comparable_value(value):
    """Numbers and switches as they are; the file's own text only as a digest."""
    if value is None:
        return NOT_SET
    if switch(value) is not None or figure(value) is not None:
        return value if isinstance(value, bool) else figure(value)
    return dict(digest=digest(value))


def always_recorded(cfg):
    """Fields a complete training record always holds, None when this one does not know them.
    Local changes to Fizgig are known to exist, not what they are."""
    version = cfg.get("fizgig_version")
    return dict(
        fizgig_version=None if version in (None, "", "unknown") else version,
        resolution=cfg.get("resolution") or None,
        fizgig_commit=cfg.get("fizgig_commit") or None,
        fizgig_files_changed=False
        if cfg.get("fizgig_files_changed") is False
        else None,
    )


def has_record(meta):
    return bool(section(record(meta), "training_spec"))


def other_settings(meta):
    """Every further setting the file records. Without a training record that is only what the
    older keys hold, which other_fields() then marks as incomplete."""
    cfg = record(meta)
    spec = flatten(section(cfg, "training_spec"))
    whole = flatten({k: v for k, v in cfg.items() if k != "training_spec"}) | spec
    whole |= {
        k: v
        for k, v in meta.items()
        if k.startswith("ss_") and k.removeprefix("ss_") not in SS_SKIPPED
    }
    named = {}
    for name, value in whole.items():
        public = token(name)
        if public and public != "hidden":
            size = plain_resolution(value) if public == "resolution" else None
            named[public] = size or comparable_value(value)
        else:
            named.setdefault("unnamed settings", []).append([name, value])
    if "unnamed settings" in named:
        named["unnamed settings"] = dict(digest=digest(named["unnamed settings"]))
    if not has_record(meta):
        return named
    needed = always_recorded(cfg)
    return named | {k: None if v is None else named.get(k) for k, v in needed.items()}


def other_fields(current, reference):
    """other_settings of both files with every name of either. A setting only one file writes is
    not set in the other, but unknown when a file has no training record."""
    both = [other_settings(m) for m in (current, reference)]
    if has_record(current) and has_record(reference):
        return filled(*both)
    names = dict.fromkeys([*both[0], *both[1]])
    return [{n: x.get(n) for n in names} | dict(other_settings=None) for x in both]


def recipe_fields(meta):
    """The effective recipe, where None is unknown and an unused box says so."""
    ran = effective(meta)
    ran.pop("source")
    unused = {"lokr": ("rank", "alpha"), "lora": ("lokr_factor",)}
    for name in unused.get(str(ran["network"]).lower(), ()):
        ran[name] = NOT_USED
    limits = ran["adaptive_lr"]
    if isinstance(limits, list) and None in limits:
        ran["adaptive_lr"] = None  # on, but not between which rates
    model = record(meta).get("base_model") or meta.get("ss_sd_model_name")
    return dict(ran, base_model=model or None)


def filled(a, b):
    """Both maps with every name of either: a setting only one file writes is not set in the other."""
    names = dict.fromkeys([*a, *b])
    return [{n: x.get(n, NOT_SET) for n in names} for x in (a, b)]


# -- the dataset


def read_dataset(folder, values, meta, *, cached=None):
    """Today's pictures by content, and every reason why they may not be what this LoRA trained
    on. Identical pictures count once, so copies says how many more files there are."""
    missing = dict(pictures=None, reasons=["the training folder is not available"])
    if folder is None or not safe_folder(folder):
        return missing
    ext = preprocessing(values)["extension"]
    actual_ext = ".txt" if ext in ("unknown", "other") else ext
    cache_key = (str(folder), actual_ext)
    scanned = cached.get(cache_key) if cached is not None else None
    if scanned is None:
        try:
            snap = snapshot(folder, actual_ext)
        except Problem:
            return missing
        pictures, unreadable, readable = {}, 0, 0
        for p in snap.pictures:
            found = [
                None if name is None else file_sha(folder / name)
                for name in (p.name, p.caption, p.mask)
            ]
            lost = any(
                name is not None and value is None
                for name, value in zip((p.name, p.caption, p.mask), found, strict=True)
            )
            unreadable += lost
            if found[0]:
                readable += 1
                pictures[found[0]] = (found[1], found[2])
        copies = readable - len(pictures)
        base_reasons = ["some files cannot be read"] if unreadable else []
        fingerprint = digest(sorted([k, *v] for k, v in pictures.items()))[:16]
        scanned = (snap, pictures, fingerprint, copies, base_reasons)
        if cached is not None:
            cached[cache_key] = scanned
    snap, pictures, fingerprint, copies, base_reasons = scanned
    return dict(
        pictures=pictures,
        fingerprint=fingerprint,
        copies=copies,
        reasons=base_reasons + dataset_doubts(snap, copies, values, meta, ext),
    )


def more_folders(values, meta):
    """Whether the run read, or may have read, more than this one folder."""
    found = scope(values)
    flags = [found["subfolders"], found["multiconcept"], found["multi_person"]]
    if True in flags:
        return True
    recorded = figure(meta.get("ss_num_datasets"))
    return "unknown" in flags if recorded is None else recorded != 1


def dataset_doubts(snap, copies, values, meta, ext):
    """Every reason, the weightiest first."""
    if not snap.pictures:
        return ["the folder holds no pictures"]
    found = []
    if ext in ("unknown", "other"):
        found.append("the run does not record a readable caption file extension")
    if more_folders(values, meta):
        found.append("the run may have read other folders, which are not compared")
    started = figure(meta.get("ss_training_started_at"))
    if started is None:
        found.append("the LoRA file does not record when training started")
    elif edited := edited_since(snap, started):
        found.append(f"{edited} file(s) changed after training started")
    trained = figure(meta.get("ss_num_train_images"))
    if trained is None:
        found.append("the LoRA file does not record how many pictures it trained on")
    elif trained != len(snap.pictures):
        found.append(
            f"the file records {trained} training pictures, the folder now holds "
            f"{len(snap.pictures)}"
        )
    if copies:
        found.append(
            f"some pictures are identical copies: {copies} file(s) are not counted again"
        )
    if values.get("FAMILY_REG_ON") or figure(meta.get("ss_num_reg_datasets")):
        found.append("the regularisation pictures are not compared")
    return found


def edited_since(snap, started):
    stamps = [
        s
        for p in snap.pictures
        for s in (p.stamp, p.caption_stamp, p.mask_stamp)
        if s is not None
    ]
    return sum(mtime / 1e9 > started + 1 for _, mtime in stamps)
