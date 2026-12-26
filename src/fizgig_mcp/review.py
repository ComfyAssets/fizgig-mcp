"""Portable review decisions. These never modify the underlying experiment."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .client import Problem, digest
from .jobs import check as require

Reason = Literal[
    "cropped_face",
    "small_face",
    "extra_subjects",
    "missing_detection",
    "wrong_subject",
    "clothing_carryover",
    "hairstyle_carryover",
    "prompt_miss",
    "artifact",
    "unclear",
    "checked",
]


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_id: Annotated[str, Field(pattern=r"^view-[0-9a-f]{24}$")]
    source: Literal["human", "ai"]
    decision: Literal["accept", "exclude", "uncertain"]
    confidence: Literal["low", "medium", "high"]
    reasons: Annotated[list[Reason], Field(min_length=1, max_length=10)]


Reviews = Annotated[list[Review], Field(min_length=1, max_length=40)]
adapter = TypeAdapter(Reviews)


class StaleReview(Problem):
    """Entries that do not fit the current targets. A saved set then reads as stale."""


def check(condition, message):
    if not condition:
        raise StaleReview(message)


def target(experiment_id, evidence, flags, **location):
    return dict(
        **location,
        evidence_id="view-" + digest([experiment_id, location, evidence])[:24],
        automatic_flags=flags,
    )


def review_targets(targets, reviews, available):
    """One vote per source per target. No automatic flag makes a visual decision."""
    entries = adapter.validate_python(reviews) if reviews is not None else []
    grouped = {t["evidence_id"]: {} for t in targets}
    for entry in entries:
        check(
            available, "Visual review requires complete, intact, consistent evidence."
        )
        check(entry.evidence_id in grouped, "Unknown or stale review evidence.")
        votes = grouped[entry.evidence_id]
        check(entry.source not in votes, "Duplicate reviewer source for this evidence.")
        check(len(set(entry.reasons)) == len(entry.reasons), "Duplicate review reason.")
        if "checked" in entry.reasons:
            check(
                entry.decision == "accept" and len(entry.reasons) == 1,
                "Use checked only for acceptance without issues.",
            )
        votes[entry.source] = entry
    for t in targets:
        votes = grouped[t["evidence_id"]].values()
        decisions = {v.decision for v in votes}
        if not decisions:
            status = "unreviewed"
        elif len(decisions) > 1:
            status = "disputed"
        elif any(v.confidence == "low" for v in votes):
            status = "uncertain"
        else:
            status = next(iter(decisions))
        t.update(
            status=status,
            eligible=available and status == "accept" and t.get("scene") != "company",
        )
    return dict(
        available=available,
        targets=targets,
        visual_reviews=[v.model_dump() for v in entries],
    )


SaveReview = Annotated[
    str,
    Field(
        pattern=r"^(new|rev-[a-f0-9]{24})$",
        description="Use new to save the complete set locally, or the current revision to replace it.",
    ),
]
ReviewMap = Annotated[
    dict[Annotated[str, Field(pattern=r"^exp-[a-f0-9]{32}$")], Reviews],
    Field(min_length=1, max_length=8),
]


def revision(body):
    """Also accepts the raw text of an unreadable body, so it stays replaceable."""
    return "rev-" + digest(body)[:24]


def parse(stored):
    """(body, revision) of one stored row value, readable or not. Unreadable text keeps
    its raw revision; SQL NULL, BLOB and other values get a tagged, deterministic form.
    None of these forms is a dict, so they never match a saved review set."""
    try:
        body = json.loads(stored)
    except (TypeError, ValueError, RecursionError):
        form = (
            stored if isinstance(stored, str) else [type(stored).__name__, repr(stored)]
        )
        return None, revision(form)
    return body, revision(body)


def recalled(store, record, supplied=None):
    """A saved decision is valid only for the exact immutable experiment."""
    key = record.get("experiment_id")
    if not isinstance(key, str):
        return supplied, dict(status="unavailable")
    if supplied is not None:
        return supplied, dict(status="temporary")
    found = store.raw("reviews-" + key)
    if found is None:
        return None, dict(status="none")
    body, current = parse(found[0])
    meta = dict(status="stale", revision=current)
    if not isinstance(body, dict) or body.get("record_digest") != digest(record):
        return None, meta
    try:
        if body.get("votes_digest") != digest(body["visual_reviews"]):
            return None, meta
        entries = adapter.validate_python(body["visual_reviews"])
    except (ValueError, KeyError):
        return None, meta
    return entries, dict(meta, status="saved")


def stale(memory):
    """A saved set that no longer fits the current targets: raw results only."""
    return None, dict(memory, status="stale")


def remember(store, record, audit, expected):
    require(
        audit["available"] and audit["visual_reviews"],
        "Supply structured visual_reviews for complete and intact evidence.",
    )
    key = record["experiment_id"]
    body = dict(
        record_digest=digest(record),
        visual_reviews=audit["visual_reviews"],
        votes_digest=digest(audit["visual_reviews"]),
    )
    store.save_reviews(key, body, expected)
    return dict(status="saved", revision=revision(body))
