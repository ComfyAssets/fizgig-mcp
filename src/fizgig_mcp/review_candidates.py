"""review_dataset: which pictures of a training folder a person should look at first, and why.

It joins what Fizgig and the folder already say about each picture (loss watch, captions,
duplicate and Look Filter scans, masks, a person's caption verdicts) by its img- id. It starts no
scan and changes nothing. A signal that was not recorded is unknown, never good.

Upstream facts (Fizgig 56dfb585): per-picture loss is written only when a run has the loss watch
or something built on it switched on (families/form.py KREA2_LOSS_WATCH, off by default) and the
model family offers it (GET /api/schema loss_watch). Verdicts are training/loss_logger.py's:
stuck needs a high loss without improvement for several epochs, excluded means that two AI
captions did not help and the trainer now skips the picture. A high loss says a picture is hard,
not that it is bad, so it never leads to a removal here.
"""

from collections import defaultdict
from pathlib import Path
from typing import Annotated, NamedTuple

from pydantic import Field

from . import gone
from .caption_audit import audit_captions
from .caption_files import (
    clean_trigger,
    decode,
    eligible,
    norm,
    preprocessing,
    read_bounded,
    trigger_missing_state,
    trigger_pattern,
)
from .caption_review_state import LIMIT_HUMAN
from .catalog import Cursor, page
from .client import Problem
from .dataset_crops import CROPS_DIR
from .dataset_drift import (
    dataset_drift,
    in_folder,
    not_what_it_judged,
    shown_drift,
)
from .dataset_screen import SCORES
from .datasets import (
    CaptionExt,
    DatasetRef,
    file_sha,
    image_id,
    same_path,
    snapshot,
)
from .findings import finding, proposal
from .review_board import Board, shared_names
from .review_import import UNUSABLE, load_review
from .run_folders import locked, secondary_folders
from .run_triggers import folder_word
from .training_status import active_use, number, safe_text, untied_logs
from .trigger_tokens import assess, run_helper

STRICTNESS = 4  # Fizgig's own default for near duplicates
WATCH_SWITCHES = (
    "KREA2_LOSS_WATCH",
    "KREA2_PER_IMAGE_LR",
    "KREA2_AUTO_RECAPTION",
    "KREA2_WARMUP_LOOK",
)
LOSS_SIGNALS = dict(
    excluded="excluded_by_trainer",
    stuck="loss_high_all_through",
    suspect="loss_high_early",
    watch="loss_high_lately",
)
TRAINS_WELL = frozenset({"learning", "mid", "easy"})
CAPTION_SIGNALS = dict(
    missing="caption_missing",
    empty="caption_empty",
    non_utf8="caption_not_utf8",
    oversized="caption_unusable",
    unreadable="caption_unusable",
    symlinked="caption_unusable",
)
LIMITS = (
    "An order for looking, not a verdict: nothing was changed and every plan needs a person's "
    "yes and its own run_experiment. Unknown signals are listed as missing, never as good. Only "
    "the folder's own top-level pictures are covered."
)


# -- captions


def add_names(board):
    for image in sorted(board.shared):
        board.add(
            "names",
            image,
            "shared_name",
            "look_at",
            count=1,
            unit="file listings",
            strength=dict(shares="caption and mask"),
            against=["The files can be meant to share one caption."],
        )


def add_captions(board, trigger, multi):
    """Returns {image: text} of the readable captions."""
    texts = {}
    for p in board.snap.pictures:
        state, text = decode(*read_bounded(board.snap.caption_path(p)))
        if state == "ok":
            texts[p.id] = text
            continue
        signal = CAPTION_SIGNALS[state]
        fixable = state in ("missing", "empty")
        board.add(
            "captions",
            p.id,
            signal,
            "change_caption" if fixable else "look_at",
            board.caption_plan(p.id) if fixable else None,
            count=1,
            unit="files",
            strength=dict(caption=state),
            against=[
                "Fizgig also reads UTF-16 and Windows-1252, so training may have read it "
                "correctly."
                if state == "non_utf8"
                else "A run can also take its captions from files with another extension."
                if state == "missing"
                else None
            ],
        )
    board.cover("captions", "measured")
    board.settle("captions")
    if not trigger:
        board.cover(
            "trigger", "unknown", "No trigger word is recorded for this folder."
        )
        return texts
    board.cover("trigger", "measured")
    board.settle("trigger", unknown={i for i in board.ids if i not in texts})
    pattern = trigger_pattern(trigger)
    for image, text in texts.items():
        lacking, inside = trigger_missing_state(text, trigger, pattern, multi)
        if not lacking:
            continue
        board.add(
            "trigger",
            image,
            "trigger_missing",
            "change_caption",
            board.caption_plan(image),
            count=1,
            unit="files",
            strength=dict(inside_another_word=inside),
            against=[
                "Pictures of ordinary people or of another subject leave the word out on "
                "purpose."
            ],
        )
    return texts


def add_review(board, run, record, trigger):
    """A person's confirmed caption verdicts, from the review the operator mapped to the run."""
    if board.ext != ".txt":
        why = "The caption review covers .txt files, not the captions looked at here."
        return board.cover("caption_review", "unknown", why)
    status, human, detail = (
        load_review(run, board.snap.folder) if run else ("no_run", None, None)
    )
    if human is None:
        why = detail or f"No confirmed caption review can be used ({status})."
        return board.cover("caption_review", "unknown", why)
    try:
        entries = eligible(board.snap.folder)
        if entries is None:
            raise ValueError
        audit = audit_captions(
            board.snap.folder,
            trigger,
            human.observations,
            settings=record.get("values"),
            detail=True,
            limit=LIMIT_HUMAN,
            policy=human.policy,
            entries=entries,
        )
        if audit["status"] != "audited":
            raise ValueError
        items = zip(entries, audit.get("items", []), strict=True)
        verdicts = {image_id(e.name): i["visual"] for e, i in items}
    except UNUSABLE:
        return board.cover("caption_review", "unknown", "The review cannot be read.")
    judged = {
        image: [v for v in rows if "human" in v["sources"]]
        for image, rows in verdicts.items()
    }
    board.cover(
        "caption_review", "measured", reviewed=sum(bool(v) for v in judged.values())
    )
    board.settle("caption_review", unknown={i for i in board.ids if not judged.get(i)})
    by_id = board.by_id
    for image, rows in judged.items():
        wrong = [v["attribute"] for v in rows if v["verdict"] == "contradiction"]
        if not wrong or image not in by_id:
            continue
        board.add(
            "caption_review",
            image,
            "caption_contradicts_picture",
            "change_caption",
            board.caption_plan(image),
            count=len(wrong),
            unit="confirmed verdicts",
            strength=dict(attributes=wrong),
            against=[
                "An AI reviewer saw it differently."
                if any(v["ai_disagreed"] for v in rows)
                else None
            ],
        )


# -- the loss watch


def why_no_loss(record, offered):
    if record is None:
        return "No run in Fizgig's history trained on this folder."
    if offered is False:
        return "Fizgig does not offer per-picture loss for this model family."
    values = record.get("values") if isinstance(record.get("values"), dict) else {}
    switches = [values.get(k) for k in WATCH_SWITCHES]
    if switches[0] is False and True not in switches:
        return (
            "Per-picture loss was switched off for this run, as it is by default. Tick "
            '"Track how each image trains" before the next one.'
        )
    return (
        "No per-picture loss log can be tied to this run: it is off by default in Fizgig, and "
        "another run in the same output folder replaces it."
    )


def split_rows(images, folder):
    """({img id: row} of this folder's own pictures, how many belong elsewhere)."""
    own, elsewhere, same = {}, 0, {}
    for row in images:
        path = row.get("path")
        if isinstance(path, str) and path:
            p = Path(path)
            if p.is_absolute():
                parent = str(p.parent)
                if parent not in same:
                    same[parent] = same_path(p.parent, folder)
                if same[parent]:
                    own[image_id(p.name)] = row
                    continue
            elsewhere += 1
        elif not in_folder(row):
            elsewhere += 1
    return own, elsewhere


def loss_evidence(row):
    n = number(row.get("n"))
    if n:
        return dict(count=int(n), unit="training samples")
    return dict(count=len(row.get("series") or []) or 1, unit="epochs")


def add_loss(board, rows, elsewhere, stale, live):
    """Returns the rows that count. stale: pictures whose file is not the one the loss describes.
    Only a settled verdict on today's file accuses or clears a picture; warm-up, exhausted and
    unknown words do neither."""
    settled = {
        i: r
        for i, r in rows.items()
        if i in board.by_id
        and i not in stale
        and (r.get("verdict") in LOSS_SIGNALS or r.get("verdict") in TRAINS_WELL)
    }
    board.cover(
        "loss",
        "measured",
        pictures=len(settled),
        changed_since=len(stale & rows.keys()),
        elsewhere=elsewhere,
        run_still_going=live,
    )
    board.settle("loss", unknown={i for i in board.ids if i not in settled})
    for image, row in rows.items():
        applied = number(row.get("applied"))
        if applied is not None and image in board.by_id:
            board.add(
                "caption_changed",
                image,
                "caption_changed_in_run",
                "look_at",
                board.caption_plan(image),
                count=1,
                unit="recorded changes",
                strength=dict(epoch=applied),
                against=["The new caption may be the better one."],
            )
        signal = LOSS_SIGNALS.get(row.get("verdict"))
        if not signal or image not in settled:
            continue
        board.add(
            "loss",
            image,
            signal,
            "look_at",
            board.caption_plan(image),
            strength=dict(
                verdict=row["verdict"],
                recent=number(row.get("recent")),
                mean=number(row.get("mean")),
                compared_with="the other pictures at the same noise level; 0 is average",
            ),
            **loss_evidence(row),
            against=[
                "A high loss also marks rare but good pictures, such as an unusual pose or view.",
                f"Its caption was replaced at epoch {applied}, and its history starts again "
                "there."
                if applied is not None
                else None,
                "Another file has the same name, so the log does not say which one it means."
                if image in board.shared
                else None,
            ],
        )
    return settled


# -- scans and masks


def add_look(board, look):
    folder = board.snap.folder
    if look.get("state") != "done" or not same_path(look.get("folder"), folder):
        why = (
            "No finished Look Filter scan of this folder: plan_dataset_screen runs one."
        )
        return board.cover("look", "unknown", why)
    try:
        written = (folder / SCORES).stat().st_mtime_ns
    except OSError:
        written = None
    by_id = board.by_id
    scored = {}
    for row in look.get("rows") or []:
        if not isinstance(row, dict):
            continue
        image = image_id(Path(row.get("path") or "").name)
        if number(row.get("score")) is None or image not in by_id:
            continue
        if written is None or by_id[image].stamp[1] <= written:
            scored[image] = row
    unknown = {i for i in board.ids if i not in scored}
    board.cover("look", "measured", pictures=len(scored))
    board.settle("look", unknown=unknown)
    for image, row in scored.items():
        if not row.get("suggest") or row.get("baseline"):
            continue
        board.add(
            "look",
            image,
            "look_outlier",
            "look_at",
            board.removal_plan(image),
            count=1,
            unit="scans",
            strength=dict(
                score=number(row.get("score")),
                cutoff=number(look.get("cutoff")),
                median=number(look.get("median")),
                scorer=safe_text(look.get("embedder")),
            ),
            against=[
                "Side views, small faces and new hairstyles also score low, and they can be "
                "worth training on."
            ],
        )


def own_picture(board, item, same=None):
    """The img- id of a scanned file that is a picture of the folder itself, else None."""
    if not isinstance(item, dict):
        return None
    raw = item.get("path")
    if not isinstance(raw, str) or not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        return None
    image = image_id(path.name)
    if image not in board.by_id:
        return None
    parent = str(path.parent)
    if same is not None:
        if parent not in same:
            same[parent] = same_path(path.parent, board.snap.folder)
        return image if same[parent] else None
    return image if same_path(path.parent, board.snap.folder) else None


def whole_scan(board, overview, groups, same=None):
    """Whether a finished duplicate scan compared as many pictures as the folder holds, without a
    failure and without one from elsewhere in a group. Fizgig counts what it was given and lists
    what it could not read (web/duplicates.py)."""
    members = [i for g in groups for i in g.get("items") or []]
    return (
        all(own_picture(board, i, same) for i in members)
        and number(overview.get("total"))
        == number(overview.get("scanned"))
        == len(board.ids)
        and overview.get("truncated") is False
        and overview.get("failures") == []
    )


def add_duplicates(board, overview, groups, texts):
    if overview.get("stage") != "done":
        why = "No finished duplicate scan of this folder: plan_dataset_screen runs one."
        return board.cover("duplicates", "unknown", why)
    same = {}
    whole = whole_scan(board, overview, groups, same)
    board.cover(
        "duplicates",
        "measured",
        None
        if whole
        else "The scan did not cover every picture, so only its matches are used.",
        groups=len(groups),
        complete=whole,
    )
    board.settle("duplicates", unknown=() if whole else set(board.ids))
    for group in groups:
        add_group(board, group, number(overview.get("strictness")), texts, same)


def add_group(board, group, strictness, texts, same=None):
    """One group of alike pictures. Only files that are byte for byte the same now are called
    identical, whatever the scan said."""
    by_id, folder = board.by_id, board.snap.folder
    here = {own_picture(board, i, same) for i in group.get("items") or []} - {None}
    images = sorted(here, key=lambda i: by_id[i].name)
    if len(images) < 2:
        return
    shas = {i: file_sha(folder / by_id[i].name) for i in images}
    # The copy with a usable caption, then a mask, then the larger file, then the first name is
    # the one to keep.
    keep = max(
        images,
        key=lambda i: (i in texts, bool(by_id[i].mask), by_id[i].stamp[0]),
    )
    for image in images:
        twins = [i for i in images if i != image and shas[i] and shas[i] == shas[image]]
        # Only a copy of the one to keep can go; other twins are for a person to sort out.
        same = bool(twins) if image == keep else keep in twins
        others = twins if same else [i for i in images if i != image]
        captions = {norm(texts.get(i)) for i in (image, *others)}
        action = "none" if image == keep else "leave_out" if same else "look_at"
        board.add(
            "duplicates",
            image,
            "identical_picture" if same else "near_duplicate",
            action,
            None if image == keep else board.removal_plan(image),
            others=others,
            count=len(others) + 1,
            unit="matching pictures",
            strength=dict(
                distance=0 if same else number(group.get("distance")),
                strictness=strictness,
                suggested_to_keep=keep,
            ),
            against=[
                None
                if same
                else "Close pictures can differ in a pose or an expression worth keeping.",
                "Their captions differ." if len(captions) > 1 else None,
                None
                if same
                else "Fizgig does not say when it scanned; a picture changed since may no "
                "longer match.",
            ],
        )


def add_masks(board, masked):
    """masked: whether the run trained with masks, None when that is not recorded."""
    without = [p.id for p in board.snap.pictures if not p.mask]
    if masked is False:
        return board.cover("masks", "not_used", "The run did not use masked training.")
    if len(without) == len(board.ids) and masked is None:
        return board.cover("masks", "not_used", "No picture has a mask.")
    board.cover("masks", "measured", without=len(without), pictures=len(board.ids))
    board.settle("masks")
    for image in without:
        board.add(
            "masks",
            image,
            "no_mask",
            "add_mask",
            board.mask_plan(),
            count=1,
            unit="file listings",
            strength=dict(without_mask=len(without), pictures=len(board.ids)),
            against=[
                "The run does not record whether it used masks."
                if masked is None
                else None,
                "Without a mask the whole picture trains, which can be fine when the "
                "background varies.",
            ],
        )


def token_finding(board, family, trigger, wanted):
    """How the trigger word splits, for the whole dataset. The word itself is not repeated."""
    why = (
        "Not checked: set check_tokens=true, which loads the tokenizer on the CPU."
        if not wanted
        else "No trigger word is recorded for this folder."
        if not trigger
        else "The run's model family is unknown."
        if not family
        else None
    )
    if why:
        board.coverage["trigger_tokens"] = dict(state="unknown", why=why)
        return []
    request = dict(family=family, triggers=[trigger], others=[], class_word=None)
    try:
        words, _ = run_helper(request)
    except Problem as e:
        board.coverage["trigger_tokens"] = dict(state="unknown", why=str(e))
        return []
    result = assess(words[0], [])
    board.coverage["trigger_tokens"] = dict(
        state="measured", why=None, verdict=result["verdict"]
    )
    if result["verdict"] == "good":
        return []
    return [
        finding(
            "review",
            "trigger_splits_badly",
            dict(scope="dataset", dataset=board.area),
            count=1,
            unit="words",
            strength=dict(
                verdict=result["verdict"],
                problems=result["problems"],
                tokens=result["token_count"],
            ),
            against=[
                "This says how the word splits, not how well it trained: a tested LoRA can "
                "still answer to it."
            ],
            proposal=proposal("look_at"),
        )
    ]


# -- ranking


def with_counterexamples(board, settled):
    """For every other signal: pictures that have it too and still train well by the loss watch."""
    well = {i for i, r in settled.items() if r["verdict"] in TRAINS_WELL}
    well_having = defaultdict(list)
    seen = defaultdict(set)
    for image, found in board.findings.items():
        if image not in well:
            continue
        for f in found:
            sig = f["signal"]
            if image not in seen[sig]:
                seen[sig].add(image)
                well_having[sig].append(image)
    measured = board.coverage["loss"]["state"] == "measured"
    for image, found in board.findings.items():
        in_well = image in well
        for f in found:
            if f["area"] == "loss":
                continue
            if not measured:
                f["counterexamples"] = None
                continue
            pool = well_having[f["signal"]]
            if in_well and image in seen[f["signal"]]:
                others = [i for i in pool[:6] if i != image][:5]
                count = len(pool) - 1
            else:
                others = pool[:5]
                count = len(pool)
            f["counterexamples"] = dict(count=count, images=others)
            if in_well:
                f["against"] = [*f["against"], "The loss watch sees it train normally."]


def ranked(board):
    rows = []
    for image, found in board.findings.items():
        hit = {f.pop("area") for f in found}
        found.sort(key=lambda f: (-f["weight"], f["signal"]))
        rows.append(
            dict(
                rank=0,
                image=image,
                weight=sum(f["weight"] for f in found),
                findings=found,
                clean=sorted(board.clean[image] - hit),
                missing=sorted(board.missing[image]),
            )
        )
    rows.sort(key=lambda r: (-r["weight"], r["image"]))
    return [dict(r, rank=n) for n, r in enumerate(rows, 1)]


def run_values(record):
    """The settings a history record holds, {} when it has none."""
    values = (record or {}).get("values")
    return values if isinstance(values, dict) else {}


class Joined(NamedTuple):
    """Everything review_dataset knows, before it is cut into a reply."""

    folder: Path
    record: dict | None  # the run in Fizgig's history
    runs: list
    run: str | None
    board: Board
    drift: dict
    general: list  # findings about the whole dataset
    candidates: list  # every ranked picture
    crops: bool = False  # the loss log names a detail crop of this run


class DatasetReview:
    """Workbench mixin: ranked pictures to look at (read-only)."""

    def review_dataset(
        self,
        dataset: DatasetRef = "current",
        caption_ext: CaptionExt | None = None,
        check_tokens: bool = False,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
        cursor: Cursor = 0,
    ):
        """Which pictures of a training folder a person should look at first, ranked, and why. Read-only: it joins what is already there per img- id (loss-watch verdicts, captions and trigger word, a person's caption verdicts, duplicate and Look Filter scans, masks), starts no scan and changes nothing. Each finding has a stable finding_id, signal, strength, evidence count, what speaks against it, counterexamples (pictures with the same trait that train well) and a proposal: an action and a reversible plan by tool name and arguments, for a person to decide; add what you_provide names. High loss alone only means look at it. coverage and missing name every signal that is unknown, which is never good: per-picture loss is off by default in Fizgig and a log that may be another run's, or a verdict on a file changed since, is not used. dataset_drift says whether files changed since the run started. dataset is "current", a run handle (uses that run), a library name or a ds- handle (uses the live or newest run on it). check_tokens also checks how the recorded trigger word splits (CPU, needs FIZGIG_PYTHON). After a correction and a new training, compare both with compare_runs."""
        found = self.joined_evidence(dataset, caption_ext, check_tokens)
        folder, record, board = found.folder, found.record, found.board
        shown, following = page(found.candidates, cursor, limit)
        use = active_use(self.run_status(), folder)
        return dict(
            dataset=board.area,
            version=board.snap.binding[:16],
            run=found.run,
            pictures=len(board.snap.pictures),
            other_folders=self.other_folders(record, folder, found.crops)
            if record
            else None,
            coverage=board.coverage,
            dataset_drift=shown_drift(found.drift),
            locked_by_training=locked(use),
            dataset_findings=found.general,
            total=len(found.candidates),
            candidates=shown,
            next_cursor=following,
            after_a_correction=dict(
                tool="compare_runs",
                note="Train again with only the corrected files changed, render both LoRAs in "
                "one full-quality test, then compare them there.",
            ),
            limits=LIMITS,
        )

    def joined_evidence(self, dataset, caption_ext=None, check_tokens=False):
        """Every signal there is about a dataset, joined per picture and ranked."""
        handle, folder = self.dataset(dataset)
        runs = self.api("runs")["runs"]
        record = self.run_on(dataset, folder, runs)
        run = self.run_handle(record) if record else None
        values = run_values(record)
        known = preprocessing(values)
        ext = caption_ext or known["extension"]
        snap = snapshot(folder, ".txt" if ext in ("unknown", "other") else ext)
        trigger = folder_word(values) or clean_trigger(
            self.api("trigger", folder=str(folder)).get("word")
        )
        board = Board(handle, snap, snap.ext, shared_names(snap))
        images, why = self.loss_rows(record, runs)
        rows, elsewhere = split_rows(images or [], folder)
        drift = dataset_drift(folder, record, images, snap=snap)
        add_names(board)
        texts = add_captions(board, trigger, known["multi_caption"])
        add_review(board, run, record, trigger)
        settled = {}
        if images is None:
            board.cover("loss", "unknown", why)
        else:
            live = record.get("result") in ("running", "paused")
            stale = not_what_it_judged(drift)
            settled = add_loss(board, rows, elsewhere, stale, live)
        add_look(board, self.api("look/status"))
        add_duplicates(board, *self.dupes_groups(folder, STRICTNESS), texts)
        masked = values.get("MASKED_TRAINING")
        add_masks(board, masked if isinstance(masked, bool) else None)
        family = (record or {}).get("family")
        general = token_finding(board, family, trigger, check_tokens)
        with_counterexamples(board, settled)
        crops = any(str(i.get("key")).startswith(CROPS_DIR + "/") for i in images or [])
        shown = ranked(board)
        return Joined(folder, record, runs, run, board, drift, general, shown, crops)

    def run_on(self, ref, folder, runs):
        """The run a review rests on: the one named, else the live one on the folder, else the
        newest with a per-picture log, else the newest. Fizgig lists runs newest first."""
        if ref.startswith("run-"):
            origin = self.store.get("run", ref)
            found = next(
                (
                    r
                    for r in runs
                    if r.get("id") == origin["id"] and r.get("lora") == origin["lora"]
                ),
                None,
            )
            if found is None:
                raise Problem("That run is no longer in Fizgig's history.")
            return found
        here = [
            r
            for r in runs
            if r.get("image_folder") and same_path(r["image_folder"], folder)
        ]
        live = [r for r in here if r.get("result") in ("running", "paused")]
        logged = [r for r in here if r.get("image_loss")]
        return next(iter([*live, *logged, *here]), None)

    def loss_rows(self, record, runs):
        """(the run's per-picture loss rows, None) or (None, why there are none)."""
        # Fizgig reports no log for a missing folder, which is not a log that was never made.
        if record and gone.is_gone(record.get("output_dir"), folder=True):
            return None, gone.RUN_FOLDER
        if record and record.get("image_loss"):
            if untied := untied_logs(record, runs)["picture"]:
                return None, untied
            try:
                data = self.api("runs/image_loss", id=record["id"])
                return [
                    i for i in data.get("images") or [] if isinstance(i, dict)
                ], None
            except Problem:
                return None, "The run's per-picture loss log cannot be read."
        return None, why_no_loss(record, self.offers_loss(record))

    def offers_loss(self, record):
        """Whether the run's model family has the loss watch, None when Fizgig does not say."""
        if record is None:
            return None
        listed = self.api("schema").get("families") or []
        family = next((f for f in listed if f.get("key") == record.get("family")), {})
        offered = family.get("loss_watch")
        return offered if isinstance(offered, bool) else None

    @staticmethod
    def other_folders(record, folder, crops=False):
        """Whether the run read other folders too: True, False or "unknown"."""
        found, complete = secondary_folders(
            run_values(record), record.get("family"), folder, crops
        )
        if complete is False or any(not same_path(f, folder) for _, f in found):
            return True
        return "unknown" if complete is None else False
