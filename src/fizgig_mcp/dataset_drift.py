"""Whether a training folder still holds what a run started with, as far as that can be known.

Fizgig records the folder of a run, not its contents, so the only witnesses are file dates, the
folder's own date (it moves when a file is added, removed or renamed) and the run's per-picture
loss log: it names pictures that are gone and captions the trainer took over mid-run (an edit in
Fizgig or auto-recaption, web/image_loss.py caption_state at 56dfb585). An edit that keeps an old
date cannot be seen. So "unchanged" means nothing points to a change.
"""

import os

from .caption_files import preprocessing
from .client import Problem
from .datasets import snapshot
from .training_status import number

SLACK = 1  # seconds between a run's recorded start and the files written just before it
MAX_IMAGES = 50
PARTS = (("pictures", "stamp"), ("captions", "caption_stamp"), ("masks", "mask_stamp"))
LIMITS = (
    "From file dates and the run's own logs: an edit that kept an old date cannot be seen, and "
    "what the run really read is not recorded."
)


def in_folder(row):
    """A loss log key of the folder's own pictures, not of a sub-folder or another subject."""
    return not {":", "/", "\\"} & set(str(row.get("key") or ":"))


def changed_files(snap, after, until, captions):
    """Files dated in (after, until], by kind, with every picture they belong to. captions
    False: which caption files the run read is unknown, so they are not counted. not_only_caption
    holds the pictures whose image or mask changed; shown_drift() leaves it out."""
    counts, images, files = {}, [], set()
    for part, field in PARTS:
        if part == "captions" and not captions:
            counts[part] = None
            continue
        hits = [
            p.id
            for p in snap.pictures
            if (stamp := getattr(p, field)) and after < stamp[1] / 1e9 <= until
        ]
        counts[part] = len(hits)
        images += hits
        if part != "captions":
            files.update(hits)
    return dict(counts, images=list(dict.fromkeys(images)), not_only_caption=files)


def dataset_drift(folder, record, rows=None, *, snap=None):
    """The folder against one run, with every changed picture; shown_drift() fits it for a reply.

    rows: the run's per-picture loss rows, None unless the log is known to be this run's."""
    record = record or {}
    known = preprocessing(record.get("values"))
    result = dict(status="unknown", reason=None, auto_recaption=known["auto_recaption"])
    started = number(record.get("started_at"))
    if started is None:
        why = "the run does not record when it started" if record else "no run"
        return dict(result, reason=f"Cannot be dated: {why}.", limits=LIMITS)
    captions = known["extension"] not in ("unknown", "other")
    ext = known["extension"] if captions else ".txt"
    try:
        if snap is None or snap.ext != ext:
            snap = snapshot(folder, ext)
        moved = os.stat(folder).st_mtime > started + SLACK
    except (Problem, OSError) as e:
        why = str(e) if isinstance(e, Problem) else "The folder cannot be read."
        return dict(result, reason=why, limits=LIMITS)
    ended = number(record.get("ended_at")) or float("inf")
    during = changed_files(snap, started + SLACK, ended, captions)
    after = changed_files(snap, max(ended, started + SLACK), float("inf"), captions)
    names = {os.path.splitext(p.name)[0]: p.id for p in snap.pictures}
    own = [r for r in rows or [] if in_folder(r)]
    replaced = [
        names[r["key"]]
        for r in own
        if number(r.get("applied")) is not None and r["key"] in names
    ]
    gone = None if rows is None else sum(not r.get("path") for r in own)
    if during["images"] or after["images"] or replaced or gone:
        status, reason = "changed", "Files or captions changed after the run started."
    elif moved:
        status = "unknown"
        reason = (
            "Something was added, removed or renamed in the folder after the run started; "
            "that can also be a file Fizgig wrote there itself."
        )
    elif not captions:
        status, reason = (
            "unknown",
            "The run does not record which caption files it read.",
        )
    else:
        status, reason = "unchanged", "No file is dated after the run started."
    return dict(
        result,
        status=status,
        reason=reason,
        during_run=during,
        after_run=after,
        captions_replaced_in_run=replaced,
        pictures_gone=gone,
        limits=LIMITS,
    )


def shown_drift(drift):
    """The same with at most MAX_IMAGES ids per list; the counts stay whole."""
    out = dict(drift)
    for part in ("during_run", "after_run"):
        if part in out:
            block = {k: v for k, v in out[part].items() if k != "not_only_caption"}
            out[part] = dict(block, images=block["images"][:MAX_IMAGES])
    if "captions_replaced_in_run" in out:
        out["captions_replaced_in_run"] = out["captions_replaced_in_run"][:MAX_IMAGES]
    return out


def changed_during(drift):
    """Whether the run itself trained on changing files, not only that they changed later."""
    return bool(
        drift.get("captions_replaced_in_run")
        or (drift.get("during_run") or {}).get("images")
    )


def not_what_it_judged(drift):
    """Pictures whose loss may describe an older file: changed after the run, or during it
    unless it was only a caption that the trainer took over, which restarts its history."""
    during, after = drift.get("during_run") or {}, drift.get("after_run") or {}
    replaced = set(drift.get("captions_replaced_in_run", []))
    return (
        set(after.get("images", []))
        | (set(during.get("images", [])) - replaced)
        | set(during.get("not_only_caption", []))
    )
