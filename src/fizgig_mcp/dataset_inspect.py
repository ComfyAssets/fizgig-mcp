"""inspect_dataset: what will train, as counts and handles.

Upstream facts (Fizgig 56dfb585, web/server.py): GET /api/masks/info?folder= reports pictures,
with_mask, kinds, available (litert), sam {path, ...}, baselines (bool) and faces; GET /api/
masks/edit/list?folder= lists {name, mask} per picture; GET /api/look/status is one global scan
(its folder may be another); POST /api/dupes/status {folder, strictness} regroups a finished scan
without rescanning and answers stage idle when there is none (at most 3 folders are kept); GET
/api/captions/loss?folder= gives the loss watch's verdict per picture stem from the newest run on
that folder; GET /api/prep/options reports face_tools.
"""

from collections import Counter
from typing import Annotated

from pydantic import Field

from .caption_files import decode, read_bounded
from .catalog import Cursor, page
from .datasets import CaptionExt, DatasetRef, same_path, snapshot
from .run_folders import locked
from .training_status import active_use, safe_text

CAPTION_STATES = (
    "ok",
    "missing",
    "empty",
    "non_utf8",
    "oversized",
    "unreadable",
    "symlinked",
)


ImageLimit = Annotated[int, Field(ge=1, le=500)]


def caption_states(snap):
    """One caption state per picture, in the order of snap.pictures."""
    return [decode(*read_bounded(snap.caption_path(p)))[0] for p in snap.pictures]


def caption_counts(states):
    counts = Counter(states)
    result = {k: counts[k] for k in CAPTION_STATES}
    result["present"] = len(states) - counts["missing"]
    return result


def look_summary(look, folder):
    if look.get("state") != "done" or not same_path(look.get("folder"), folder):
        return dict(
            scanned=False,
            state=safe_text(look.get("state"))
            if same_path(look.get("folder"), folder)
            else "other folder or none",
        )
    rows = [r for r in look.get("rows") or [] if isinstance(r, dict)]
    return dict(
        scanned=True,
        embedder=safe_text(look.get("embedder")),
        median=look.get("median"),
        cutoff=look.get("cutoff"),
        verdicts=dict(Counter(safe_text(r.get("verdict")) or "other" for r in rows)),
        suggested_out=sum(1 for r in rows if r.get("suggest")),
    )


def dupes_summary(d):
    if d.get("stage") != "done":
        return dict(scanned=False, stage=safe_text(d.get("stage")) or "unknown")
    groups = [g for g in d.get("groups") or [] if isinstance(g, dict)]
    return dict(
        scanned=True,
        strictness=d.get("strictness"),
        groups=d.get("group_count", len(groups)),
        pairs=d.get("pair_count"),
        pictures_in_first_page=sum(int(g.get("count") or 0) for g in groups),
    )


class DatasetInspect:
    def inspect_dataset(
        self,
        dataset: DatasetRef,
        caption_ext: CaptionExt = ".txt",
        limit: ImageLimit = 200,
        cursor: Cursor = 0,
    ):
        """What a training folder holds before or after prep: pictures, caption problems (counts only), mask coverage and available mask tools, the Look Filter and duplicate scans if any, loss-watch verdicts from the newest run on it, and whether a live run trains on it. dataset is "current" (the Start tab's folder), a run handle, a library name or a ds- handle. images lists each picture's img- id, as the dataset plans take it, with its caption state and whether it has a mask: limit per page, follow next_cursor; everything else always covers the whole folder. An img- id names a file, whatever it holds; version changes with any picture, caption or mask, so list again from the start when it differs between pages. Read-only."""
        handle, folder = self.dataset(dataset)
        snap = snapshot(folder, caption_ext)
        captions = caption_states(snap)
        shown, following = page(
            [
                dict(image=p.id, caption=state, mask=p.mask is not None)
                for p, state in zip(snap.pictures, captions, strict=True)
            ],
            cursor,
            limit,
        )
        info = self.api("masks/info", folder=str(folder))
        listing = self.api("masks/edit/list", folder=str(folder)).get("pictures") or []
        with_mask = sum(1 for p in snap.pictures if p.mask)
        run = self.run_status()
        verdicts = self.api("captions/loss", folder=str(folder))
        result = dict(
            dataset=handle,
            version=snap.binding[:16],
            pictures=len(snap.pictures),
            captions=caption_counts(captions),
            masks=dict(
                **{"with": with_mask, "without": len(snap.pictures) - with_mask},
                fizgig_counts=dict(
                    pictures=info.get("pictures"), with_mask=info.get("with_mask")
                ),
                kinds_available=sorted(info.get("kinds") or {})
                if info.get("available")
                else [],
                sam_available=bool((info.get("sam") or {}).get("path")),
                look_baselines=bool(info.get("baselines")),
            ),
            face_tools=bool(self.api("prep/options").get("face_tools")),
            look=look_summary(self.api("look/status"), folder),
            duplicates=dupes_summary(
                self.api("dupes/status", dict(folder=str(folder), strictness=4))
            ),
            loss_watch=self.loss_watch(verdicts),
            locked_by_training=locked(active_use(run, folder)),
        )
        result["agrees_with_fizgig"] = info.get("pictures") == len(
            snap.pictures
        ) and len(listing) == len(snap.pictures)
        result["next_checks"] = next_checks(result)
        result.update(images=shown, next_cursor=following)
        return result

    def loss_watch(self, data):
        items = data.get("items") if isinstance(data.get("items"), dict) else {}
        run = data.get("run") if isinstance(data.get("run"), dict) else None
        handle = None
        if run:
            record = next(
                (r for r in self.api("runs")["runs"] if r.get("id") == run.get("id")),
                None,
            )
            handle = self.run_handle(record) if record else None
        return dict(
            run=handle,
            live=bool(run and run.get("live")),
            epoch=run.get("epoch") if run else None,
            verdicts=dict(
                Counter(
                    safe_text(v.get("verdict")) or "none"
                    for v in items.values()
                    if isinstance(v, dict)
                )
            ),
        )


def next_checks(r):
    out = []
    c, m = r["captions"], r["masks"]
    if c["missing"] or c["empty"]:
        out.append(
            f"{c['missing']} picture(s) have no caption file and {c['empty']} an empty one."
        )
    if c["non_utf8"]:
        out.append(f"{c['non_utf8']} caption(s) are not UTF-8.")
    if m["without"] and m["with"]:
        out.append(
            f"{m['without']} of {r['pictures']} pictures have no mask: masked training "
            "uses the whole picture for those."
        )
    if not r["look"]["scanned"]:
        out.append(
            "No Look Filter scan for this folder: plan_dataset_screen can run one."
        )
    if not r["duplicates"]["scanned"]:
        out.append("Not scanned for duplicates: plan_dataset_screen can run one.")
    if not r["agrees_with_fizgig"]:
        out.append("Fizgig counts a different picture list than this folder listing.")
    if r["locked_by_training"] is True:
        out.append("A run reads this folder now: dataset changes are refused.")
    elif r["locked_by_training"]:
        out.append(
            "Fizgig does not say whether the active run reads this folder: dataset changes "
            "may be refused. Check the run in Fizgig first."
        )
    return out
