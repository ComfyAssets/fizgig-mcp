"""Caption files as the trainer would find them: bounded reads, evidence IDs, text checks and
the recorded run settings that change the training text or folder scope.

Upstream facts (Fizgig 80b90f5, src/fizgig): training reads the same-stem caption file
(dataset/image_dataset.py glob_images and get_caption), strips it and never adds the trigger
while loading. Caption dropout swaps in an encoded empty caption for a share of steps
(families/train.py). No tag shuffle is implemented. Auto-recaption rewrites caption files during
a run (families/loss_watch.py). Sub-folders, Multi Concept subjects, Fizgig LoRA Isolation
(caption_replace), DOP, edit and slider kinds and a regularisation set (a LoRA's, with its
default_caption, or a fine-tune's) change the training text or the folder scope
(families/launch.py, families/multi_person.py); when recorded they are reported as known
limits, otherwise as unknown. Upstream also trains .avif (and .jxl when a plugin is
installed); this audit counts only the adapter's image extensions.
"""

import errno
import hashlib
import math
import os
import re
import stat
from collections import Counter
from pathlib import Path

from .client import digest
from .review_files import file_identity as stat_signature
from .review_files import open_file
from .review_files import safe_folder as safe_folder
from .training import EXTENSIONS

LIMIT_IMAGES = 5000
LIMIT_ENTRIES = 20000
LIMIT_BYTES = 65536

AUDITED = ("clothing", "hair")
INVENTORY = (
    "images",
    "missing",
    "empty",
    "non_utf8",
    "oversized",
    "symlinked",
    "unreadable",
    "unreadable_images",
    "duplicate_stems",
)
PLAIN_SOURCE = "same-stem caption file; images without one are left out"
EXTENSION = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
KINDS = {
    "standard": "standard",
    "standard lora": "standard",
    "edit": "edit",
    "edit (original + edited photo pairs)": "edit",
    "slider": "slider",
    "slider (a dial between two looks)": "slider",
    "finetune": "finetune",
    "fine-tune the whole model": "finetune",
}
# A text-only aggregate hint: how many captions mention any such term. Never a verdict.
VOCABULARY = {
    "clothing": {
        "apron",
        "blazer",
        "blouse",
        "bikini",
        "cardigan",
        "coat",
        "dress",
        "gown",
        "hoodie",
        "jacket",
        "jeans",
        "jumpsuit",
        "leggings",
        "overalls",
        "pants",
        "robe",
        "shirt",
        "shorts",
        "skirt",
        "suit",
        "sweater",
        "swimsuit",
        "t-shirt",
        "tank top",
        "trousers",
        "tuxedo",
        "uniform",
        "vest",
    },
    "hair": {
        "afro",
        "bald",
        "bangs",
        "bob",
        "braid",
        "bun",
        "buzz cut",
        "cornrows",
        "curly hair",
        "dreadlocks",
        "long hair",
        "mohawk",
        "pigtails",
        "ponytail",
        "short hair",
        "straight hair",
        "wavy hair",
    },
}
VOCAB_PATTERNS = {
    attr: re.compile(
        r"(?<![\w-])(?:"
        + "|".join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
        + r")(?:e?s)?(?![\w-])",
        re.I,
    )
    for attr, terms in VOCABULARY.items()
}


def read_bounded(path):
    """(status, raw). One no-follow open, regular files only, at most LIMIT_BYTES + 1 read."""
    try:
        fd = open_file(path)
    except FileNotFoundError:
        return "missing", None
    except OSError as e:
        return ("symlinked" if e.errno == errno.ELOOP else "unreadable"), None
    chunks, total = [], 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return "unreadable", None
        if st.st_size > LIMIT_BYTES:
            return "oversized", None
        while total <= LIMIT_BYTES:
            chunk = os.read(fd, LIMIT_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return "unreadable", None
    finally:
        os.close(fd)
    return ("oversized", None) if total > LIMIT_BYTES else ("ok", b"".join(chunks))


def decode(status, raw):
    """(status, text). Content is untrusted data and never leaves this module by default."""
    if status != "ok":
        return status, None
    try:
        text = raw.decode("utf-8-sig").strip()
    except UnicodeError:
        return "non_utf8", None
    return ("empty", None) if not text else ("ok", text)


def image_sha(path, hashed=True, known=None):
    """SHA-256 of a regular, non-symlinked image, "" when only readability was asked, None if unreadable.

    known is a (stat_signature, sha) pair cached earlier; its hash is reused only while the open
    file still has that signature, and the file is hashed again on any mismatch.
    """
    try:
        fd = open_file(path)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if not hashed:
            return ""
        if (
            isinstance(known, tuple)
            and len(known) == 2
            and isinstance(known[1], str)
            and known[0] == stat_signature(st)
        ):
            return known[1]
        with os.fdopen(os.dup(fd), "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None
    finally:
        os.close(fd)


def bind(name, image_hash, status, raw):
    """Opaque and bound to both files' bytes as read once. Any change requires a fresh review."""
    text = hashlib.sha256(raw).hexdigest() if raw is not None else None
    return "cap-" + digest(["caption-audit-v2", name, image_hash, status, text])[:24]


def evidence_id(image, caption):
    """The ID an observation must carry for this image and caption; None if the image is unreadable."""
    image, caption = Path(image), Path(caption)
    found = image_sha(image)
    if found is None:
        return None
    return bind(image.name, found, *read_bounded(caption))


def eligible(folder):
    """The advisor's image rules: top-level regular images, no masks, no symlinks. None past the limits."""
    found = []
    with os.scandir(folder) as entries:
        for scanned, entry in enumerate(entries, 1):
            if scanned > LIMIT_ENTRIES:
                return None
            image = Path(entry.path)
            if (
                image.suffix.lower() in EXTENSIONS
                and not image.stem.lower().endswith("-masklabel")
                and entry.is_file(follow_symlinks=False)
            ):
                found.append(image)
                if len(found) > LIMIT_IMAGES:
                    return None
    return sorted(found)


def norm(text):
    return " ".join(text.split()).casefold() if text else ""


def mentioned(text, phrase):
    phrase = norm(phrase)
    return bool(phrase) and bool(
        re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", norm(text))
    )


def mentions(text, attribute):
    pattern = VOCAB_PATTERNS.get(attribute)
    return bool(pattern and pattern.search(text))


def trigger_pattern(trigger):
    return re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)


def trigger_missing_state(text, trigger, pattern, multi_caption):
    """(missing_or_inside, inside_another_word) for one caption text."""
    units = (
        [text]
        if multi_caption is False
        else [x.strip() for x in text.splitlines() if x.strip()]
    )
    lacking = [u for u in units if not pattern.search(u)]
    if not lacking:
        return False, False
    folded = trigger.casefold()
    return True, any(folded in u.casefold() for u in lacking)


def position(unit, match):
    if match.start() == 0:
        return "start"
    return "end" if re.fullmatch(r"[\s,.;]*", unit[match.end() :]) else "middle"


def clean_trigger(trigger):
    """A blank or non-string trigger is unknown."""
    return trigger.strip() if isinstance(trigger, str) else ""


def trigger_checks(texts, trigger, multi_caption):
    """One entry per image. Lines stand alone unless multi-caption is known to be off."""
    trigger = clean_trigger(trigger)
    normalized = Counter(norm(t) for t in texts)
    lines = [[x.strip() for x in t.splitlines() if x.strip()] for t in texts]
    result = dict(
        trigger_known=bool(trigger),
        trigger_missing=None,
        trigger_inside_word=None,
        trigger_repeated=None,
        trigger_position=None,
        duplicate_caption_images=sum(n for n in normalized.values() if n > 1),
        multiline=sum(len(x) > 1 for x in lines),
        mentions={a: sum(mentions(t, a) for t in texts) for a in AUDITED},
    )
    if not trigger:
        return result
    pattern = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
    checks = Counter()
    where = dict(start=0, end=0, middle=0)
    for text, split in zip(texts, lines, strict=True):
        units = [text] if multi_caption is False else split
        hits = [list(pattern.finditer(u)) for u in units]
        checks["trigger_repeated"] += any(len(h) > 1 for h in hits)
        lacking = [u for u, h in zip(units, hits, strict=True) if not h]
        if lacking:
            inside = any(trigger.casefold() in u.casefold() for u in lacking)
            checks["trigger_inside_word" if inside else "trigger_missing"] += 1
        first = next(((u, h[0]) for u, h in zip(units, hits, strict=True) if h), None)
        if first:
            where[position(*first)] += 1
    result.update(
        trigger_missing=checks["trigger_missing"],
        trigger_inside_word=checks["trigger_inside_word"],
        trigger_repeated=checks["trigger_repeated"],
        trigger_position=where,
    )
    return result


def dropout_share(value):
    """Mirror families/form.py caption_dropout_share for finite values. Anything else stays unknown."""
    if type(value) in (int, float):
        share = float(value)
    elif isinstance(value, str) and value.strip():
        if value.strip() == "Off":
            return 0.0
        try:
            share = float(value.split(" ")[0])
        except ValueError:
            return "unknown"
    else:
        return "unknown"
    return max(0.0, min(0.5, share)) if math.isfinite(share) else "unknown"


def scope(settings):
    """Recorded settings that change the training text or the folder scope."""

    def flag(key):
        v = settings.get(key)
        return v if type(v) is bool else "unknown"

    label = settings.get("FAMILY_KIND")
    kind = (
        KINDS.get(label.strip().casefold(), "unknown")
        if isinstance(label, str)
        else None
    )
    if kind is None:
        legacy = [
            settings.get(k) for k in ("FAMILY_EDIT", "FAMILY_SLIDER", "FAMILY_FT")
        ]
        kind = "unknown"
        if all(type(v) is bool for v in legacy):
            edit, slider, ft = legacy
            kind = (
                "finetune"
                if ft
                else "slider"
                if slider
                else "edit"
                if edit
                else "standard"
            )
    return dict(
        subfolders=flag("TRAIN_SUBFOLDERS"),
        multi_person=flag("FAMILY_MULTI_PERSON"),
        multiconcept=flag("FAMILY_MULTICONCEPT"),
        dop=flag("FAMILY_DOP"),
        kind=kind,
        regularisation=flag("FAMILY_REG_ON"),
        ft_regularisation=ft_regularisation(settings, kind),
    )


def ft_regularisation(settings, kind):
    """A fine-tune trains a non-empty FAMILY_FT_REG_DIR as its own block (launch.py ft_reg_dir)."""
    if kind != "finetune":
        return "unknown" if kind == "unknown" else False
    folder = settings.get("FAMILY_FT_REG_DIR")
    return bool(folder.strip()) if isinstance(folder, str) else "unknown"


def preprocessing(settings):
    """Only what the trainer source proves, plus recorded run values when present."""
    settings = settings if isinstance(settings, dict) else {}

    def value(key, kind):
        v = settings.get(key)
        return v if type(v) is kind else "unknown"

    ext = settings.get("DATASET_CAPTION_EXT")
    if ext is None or (isinstance(ext, str) and not ext.strip()):
        extension = "unknown"
    elif isinstance(ext, str) and EXTENSION.match(ext.strip()):
        extension = ext.strip()
    else:
        extension = "other"
    found = scope(settings)
    limits = [k for k, v in found.items() if v is True]
    if found["kind"] in ("edit", "slider"):
        limits.append("kind")
    recaption = value("KREA2_AUTO_RECAPTION", bool)
    if recaption is True:
        # The run rewrote caption files, so today's sidecars may not be what earlier epochs read.
        limits.append("auto_recaption")
    if limits:
        source = "same-stem caption file, changed by known_limits"
    elif "unknown" in found.values():
        source = "unknown"
    else:
        source = PLAIN_SOURCE
    return dict(
        caption_source=source,
        scope=found,
        known_limits=limits,
        extension=extension,
        trigger_added_when_loading=False,
        tag_shuffle=False,
        caption_dropout=dropout_share(settings.get("CAPTION_DROPOUT")),
        caption_dropout_applied="unknown",
        multi_caption=value("MULTI_CAPTION", bool),
        auto_recaption=recaption,
        non_utf8="trainer decodes UTF-16 with a BOM, then UTF-8, then cp1252 or latin-1",
    )


def collect(entries, hashed, known=None):
    """Read each caption once. Returns (inventory, items, texts) with texts per image.

    known maps image names to (stat_signature, sha) pairs; a hash is reused only while the
    image's signature is unchanged.
    """
    inventory = Counter(images=len(entries))
    items, texts, captioned = [], [], Counter()
    known = known or {}
    for image in entries:
        cap = image.with_suffix(".txt")
        opened, raw = read_bounded(cap)
        found = image_sha(image, hashed, known.get(image.name))
        if found is None:
            inventory["unreadable_images"] += 1
        if opened != "missing":
            try:
                st = os.lstat(cap)
                cap_key = (st.st_dev, st.st_ino)
            except OSError:
                cap_key = image.stem
            captioned[cap_key] += 1
        status, text = decode(opened, raw)
        if status != "ok":
            inventory[status] += 1
        else:
            texts.append(text)
        if hashed:
            key = bind(image.name, found, opened, raw)
            items.append(
                dict(
                    image_hash=found,
                    evidence_id=key if found is not None else None,
                    caption=status,
                    text=text,
                    visual=[],
                )
            )
    inventory["duplicate_stems"] = sum(n for n in captioned.values() if n > 1)
    return {k: inventory[k] for k in INVENTORY}, items, texts
