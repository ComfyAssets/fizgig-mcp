"""The parts of an evaluation file that do not depend on the trainer.

A training folder becomes numbered items with content hashes, and review findings become findings
about those items. The img- and ds- handles of this installation stay out: a handle is a hash of a
name, which hides nothing.
"""

import time
import uuid
from typing import NamedTuple

from pydantic import ValidationError

from .client import Problem, digest
from .config import NAME, package_version
from .curate_record import compare
from .datasets import file_sha, snapshot
from .evaluation_file import CHECK_OF, CHECKS, FORMAT, Evaluation
from .public_values import CAPTION_EXTENSIONS, SCORERS, one_of

ROLES = ("media", "caption", "mask")
MOVED = "The training folder changed while it was read. Try again when nothing writes to it."
NOT_BEFORE = "The folder's record matches, but nothing shows that it was written before the training started."
CHANGED = "The folder's record matches today's files, but files changed after the training started."
CANNOT_TELL = (
    "The folder's record matches today's files, but it cannot be told whether something was "
    "added or removed after the training started."
)
NOT_RECORDED = (
    "The trainer does not record which contents it read. The hashes are of the files at "
    "hashed_at."
)
PROVEN = "The folder's record was written before the training started and still matches every file."
NOT_ASKED = "Not looked at for this evaluation."


def now():
    return stamp(time.time())


def stamp(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(seconds))


class Described(NamedTuple):
    dataset: dict
    numbers: dict  # {img- id: item number}


def trained_on(record, started, drift):
    """(claim, reason). These files only when the folder's record was there before the start,
    still matches, and the evidence says that nothing changed since."""
    if record is None or record.state != "matches":
        return "unknown", NOT_RECORDED
    if started is None or record.written >= started:
        return "unknown", NOT_BEFORE
    if drift != "unchanged":
        return "unknown", CHANGED if drift == "changed" else CANNOT_TELL
    return "these_files", PROVEN


def describe(snap, key, *, use="training", started=None, drift=None, changed=None):
    """One folder's pictures as numbered items. changed: {img- id: whether the file changed since
    the run started}, None when that is unknown. drift: the status of dataset_drift()."""
    hashed_at = now()
    found = {}  # {file name: (role, sha256)}
    for p in snap.pictures:
        for role, name in zip(ROLES, (p.name, p.caption, p.mask), strict=True):
            if name:
                found[name] = (role, file_sha(snap.folder / name))
    if any(sha is None for _, sha in found.values()):
        raise Problem(
            "A file of the training folder cannot be read. Nothing was written."
        )
    record = compare(snap.folder, found)
    if snapshot(snap.folder, snap.ext).binding != snap.binding:
        raise Problem(MOVED)
    items = [
        dict(
            item=n,
            curate_item=record.items.get(p.name) if record else None,
            changed_since_run_started=None if changed is None else changed[p.id],
            files=[
                dict(role=role, sha256=found[name][1])
                for role, name in zip(ROLES, (p.name, p.caption, p.mask), strict=True)
                if name
            ],
        )
        for n, p in enumerate(snap.pictures, 1)
    ]
    claim, reason = trained_on(record, started, drift)
    return Described(
        dict(
            dataset=key,
            use=use,
            hashed_at=hashed_at,
            caption_extension=one_of(snap.ext, CAPTION_EXTENSIONS),
            trained_on=claim,
            trained_on_why=reason,
            curate=dict(
                state=record.state,
                snapshot=record.snapshot,
                differences=record.differences,
            )
            if record
            else None,
            items=items,
        ),
        {p.id: n for n, p in enumerate(snap.pictures, 1)},
    )


# -- findings


def convert(row, key, numbers):
    """A finding of findings.py about numbered items instead of handles. Its id depends only on
    the evaluation's items and the signal."""
    about = row["about"]
    whole = about["scope"] == "dataset"
    items = [] if whole else sorted(numbers[i] for i in about["images"])
    others = sorted(numbers[i] for i in about.get("others", []))
    strength = {}
    for name, value in row["strength"].items():
        if name == "suggested_to_keep":
            strength[name] = numbers[value]
        elif name == "scorer":
            strength[name] = one_of(value, SCORERS)
        elif not isinstance(value, dict | list):
            strength[name] = value  # a number, or a word of this MCP
    counter = row.get("counterexamples")
    id_parts = (
        [row["signal"], key, items, others] if others else [row["signal"], key, items]
    )
    return dict(
        id="find-" + digest(id_parts)[:24],
        about=dict(
            scope="dataset" if whole else "items",
            dataset=key,
            items=items,
            compared_with=others,
        ),
        signal=row["signal"],
        meaning=row["meaning"],
        strength=strength,
        evidence=row["evidence"],
        against=row["against"],
        counterexamples=counter["count"] if counter else None,
        proposal=row["proposal"]["action"],
    )


def convert_all(candidates, general, key, numbers):
    """Every finding, in the order of the review: the pictures to look at first come first."""
    rows = [f for c in candidates for f in c["findings"]] + list(general)
    return [convert(row, key, numbers) for row in rows]


def measured_checks(board, key, numbers, findings, *, untied=(), unread=None):
    """What this run recorded, for every check of the format. untied: checks whose record may be
    another run's. unread: {dataset: items} of folders nobody looked at. An item with a finding
    is not one the check says nothing about, also when the check did not finish."""
    found = []
    named = {(CHECK_OF[f["signal"]], i) for f in findings for i in f["about"]["items"]}
    for check in CHECKS:
        source = "loss" if check == "caption_changes" else check  # one log holds both
        cover = board.coverage.get(source)
        if cover is None:
            found.append(dict(check=check, state="unknown", why=NOT_ASKED))
            continue
        state = "not_tied_to_run" if source in untied else cover["state"]
        row = dict(check=check, state=state, why=cover["why"])
        silent = sorted(
            numbers[i]
            for i, missing in board.missing.items()
            if source in missing and (check, numbers[i]) not in named
        )
        if state == "measured" and check != "likeness":
            row["unknown_items"] = ({key: silent} if silent else {}) | (unread or {})
        found.append(row)
    return found


def capabilities(available):
    """What the tool can measure for this model family; None where nobody has checked."""
    return [
        dict(check=check, available=available.get(check), signals=list(signals))
        for check, signals in CHECKS.items()
    ]


# -- the file


def evaluation(*, tool=NAME, version=None, at=None, key=None, **parts):
    """The checked file. at and key are given only to make a reproducible example."""
    body = dict(
        format=FORMAT,
        evaluation="eval-" + (key or uuid.uuid4().hex),
        written_by=dict(
            tool=tool, version=version or package_version(), at=at or now()
        ),
        **parts,
    )
    try:
        return Evaluation.model_validate(body)
    except ValidationError as e:
        where = ".".join(str(x) for x in e.errors(include_input=False)[0]["loc"])
        raise Problem(
            f"The evaluation cannot be written: {where or 'its parts'} does not fit the format."
        ) from None
