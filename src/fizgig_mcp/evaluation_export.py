"""One Fizgig run as an evaluation file, written into a folder a person names.

It reads Fizgig, the training folder and saved epoch comparisons, and starts nothing.
"""

import json
import os
import re
from pathlib import Path

from .catalog import sha
from .client import Problem
from .curate_record import NAME as CURATE_RECORD
from .dataset_drift import dataset_drift
from .datasets import same_path, snapshot
from .evaluation_build import (
    capabilities,
    convert_all,
    describe,
    evaluation,
    measured_checks,
    stamp,
)
from .evaluation_file import CHECKS, FILE, LIMIT_BYTES
from .matched_evidence import spread
from .preview_quality import preview_quality
from .public_values import COMMIT, FAMILIES, SCORERS, VERSION, one_of, setting, shaped
from .recipe import effective
from .recipe import record as training_record
from .review_candidates import run_values
from .review_files import safe_folder
from .run_compare import intact
from .run_folders import named_folders, secondary_folders
from .studio import shared_embedder
from .suites import SUITES
from .training import cached_epochs, finite, read_cache, samples
from .training_status import number, untied_logs

RUN = re.compile(r"run-[a-f0-9]{24,32}")
STATES = frozenset({"running", "paused", "finished", "stopped", "failed"})
POINTS = "points, 100 times the cosine similarity"
NO_SCORES = (
    "No likeness scores were exported: this run has none cached for its previews, and no "
    "epoch comparison was named."
)
NOT_ONE_MODEL = "The pictures were not all scored with one face model."
INCOMPLETE = "A picture has no score, is damaged, or the comparison did not finish."
# Kept apart from settings, or not a setting.
ELSEWHERE = frozenset("source seed epoch epochs steps max_steps".split())
MEASURES = (
    ("trigger", "triggered_likeness", True),
    ("plain", "plain_likeness", False),
    ("separation", "separation", True),
)


# -- the run


def whole(value):
    """A count from an untrusted file: a whole number of zero or more, else None."""
    return value if type(value) is int and value >= 0 else None


def run_block(run, record, meta):
    """Which run, as far as the newest LoRA's own record says. None: not recorded."""
    ran, cfg = effective(meta), training_record(meta)
    changed = cfg.get("fizgig_files_changed")
    started = number(record.get("started_at"))
    state = record.get("result")
    return dict(
        id=run,
        trainer=dict(
            name="Fizgig",
            version=shaped(cfg.get("fizgig_version"), VERSION),
            commit=shaped(cfg.get("fizgig_commit"), COMMIT),
            changed_locally=changed if isinstance(changed, bool) else None,
        ),
        family=one_of(record.get("family"), FAMILIES),
        state=state if state in STATES else None,
        started_at=None if started is None else stamp(started),
        seed=ran["seed"] if type(ran["seed"]) is int else None,
        epochs_done=whole(ran["epoch"]),
        epochs_planned=whole(ran["epochs"]),
        steps_done=whole(ran["steps"]),
        steps_planned=whole(ran["max_steps"]),
        settings={k: setting(k, v) for k, v in ran.items() if k not in ELSEWHERE},
    )


def changed_items(snap, drift):
    """{img- id: whether its files changed since the run started}, None when that is unknown."""
    if drift["status"] not in ("changed", "unchanged"):
        return None
    hit = {
        *drift["during_run"]["images"],
        *drift["after_run"]["images"],
        *drift["captions_replaced_in_run"],
    }
    return {p.id: p.id in hit for p in snap.pictures}


class Checkpoints:
    """The run's LoRAs that something in the file is about, each listed once."""

    def __init__(self):
        self.rows = []

    def key(self, epoch, sha256=None, step=None):
        for row in self.rows:
            if (row["epoch"], row["sha256"]) == (epoch, sha256):
                return row["checkpoint"]
        key = f"c{len(self.rows) + 1}"
        name = None if epoch is None else f"epoch {epoch}"
        self.rows.append(
            dict(checkpoint=key, name=name, sha256=sha256, epoch=epoch, step=step)
        )
        return key

    def of_epoch(self, epoch, path):
        """The checkpoint an epoch's previews belong to, None when the epoch had two files: the
        previews do not say which one made them."""
        hashes = {row["sha256"] for row in self.rows if row["epoch"] == epoch}
        if not hashes:
            return self.key(epoch)
        current = sha(path)
        return self.key(epoch, current) if hashes == {current} else None


# -- scores


def score(checkpoint, measure, higher, values, samples, *, why, **parts):
    """One measure of one checkpoint. With a value missing there is no average: the rest would
    describe other pictures than the next checkpoint's."""
    known = [v for v in values if v is not None]
    usable = why is None and known and len(known) == len(values)
    stats = spread(known) if usable else None
    return dict(
        checkpoint=checkpoint,
        measure=measure,
        higher_is_better=higher,
        unit=POINTS,
        value=stats.pop("mean") if stats else None,
        why=None if stats else why or INCOMPLETE,
        pictures=len(samples),
        without_score=len(values) - len(known),
        spread=stats,
        samples=samples,
        **parts,
    )


def comparison_scores(workbench, experiment_id, run, checkpoints):
    """The saved scores of one epoch comparison, over the pairs a person accepted or else all."""
    record = workbench.get_experiment(experiment_id)
    plan = record["plan"]
    if plan.get("operation") != "royale":
        raise Problem(
            "Only a saved epoch comparison (compare_epochs, plan_evaluation) can be exported. "
            "Scores of full-quality tests are not saved."
        )
    if plan["run"] != run:
        raise Problem("That comparison is about another run.")
    result = workbench.replayed(record)[0]
    accepted = (result["reviewed"] or {}).get("pairs")
    scenes = [
        s
        for s in result["scenes"]
        if s["scene"] != "company" and (accepted is None or s["pair"] in accepted)
    ]
    batches = result["batches"]
    scorer = shared_embedder(batches)
    why = (
        INCOMPLETE
        if record["state"] != "complete"
        else NOT_ONE_MODEL
        if scorer is None
        else None
    )
    turbo = plan.get("model_choices", {}).get("follow_turbo")
    common = dict(
        chosen_by_person=accepted is not None,
        scorer=dict(name=one_of(scorer, SCORERS), version=None),
        prompt_set=suite_name(plan),
        render=dict(
            previews=True if turbo else None,
            speed_addon=None if turbo is None else bool(turbo),
            settings=dict(width=plan.get("width"), height=plan.get("height")),
        ),
    )
    unique_hashes = {
        b["images"][i]["sha256"]
        for i in range(len(plan["candidates"]))
        for s in scenes
        for n in s["batches"]
        for b in (batches[n - 1],)
    }
    sound_by_sha = {h: intact(workbench.store, h) for h in unique_hashes}
    rows = []
    for i, candidate in enumerate(plan["candidates"]):
        key = checkpoints.key(candidate["epoch"], candidate["sha256"])
        for field, measure, higher in MEASURES:
            values, pictures = [], []
            for s in scenes:
                pair = [batches[n - 1] for n in s["batches"]]
                shown = [b["images"][i]["sha256"] for b in pair]
                sound = all(sound_by_sha[x] for x in shown)
                value = s["scores"][i][field] if sound else None
                values.append(value)
                chosen = {"trigger": [0], "plain": [1], "separation": [0, 1]}[field]
                pictures += [
                    dict(
                        sha256=shown[n],
                        prompt=f"p{s['batches'][n]}",
                        seed=pair[n]["seed"],
                        value=None if field == "separation" else value,
                    )
                    for n in chosen
                ]
            rows.append(
                score(key, measure, higher, values, pictures, why=why, **common)
            )
    return rows


def suite_name(plan):
    """A fixed prompt set of this MCP by name and revision; None for the person's own prompts."""
    name, revision = plan.get("suite"), plan.get("revision")
    if name not in SUITES or not revision:
        return None
    return f"{name} {revision[:16]}"


def preview_scores(workbench, run, record, checkpoints):
    """The likeness Fizgig cached for the run's training previews. Always marked as previews.
    With previews switched off, the pictures are from other settings and none counts."""
    quality = preview_quality(record)
    if quality["previews_enabled"] is False:
        return []
    try:
        root, owner, rows = workbench.inventory(run)
        anchor = workbench.handles(run, rows[:1])[0]["checkpoint"]
        photos = list(workbench.gallery(anchor).values())
        cache = read_cache(root, owner, photos) if len(photos) == 3 else None
        if not cache:
            return []
        cached = cached_epochs(cache, root, owner)
        values = samples(cache, root, owner)
    except (Problem, ValueError, TypeError, KeyError, OSError, AttributeError):
        return []  # no usable cache: the likeness check then says unknown
    common = dict(
        chosen_by_person=False,
        scorer=dict(name=one_of(cache.get("embedder_label"), SCORERS), version=None),
        prompt_set=None,
        render=dict(
            previews=True,
            speed_addon=quality["turbo"],
            settings={k: quality[k] for k in ("turbo_strength", "steps", "cfg")},
        ),
    )
    files = {x["epoch"]: Path(x["path"]) for x in rows}
    found = []
    for row in cached:
        path = files.get(row["epoch"])
        key = path and checkpoints.of_epoch(row["epoch"], path)
        if key is None:
            continue
        cells = [
            (index, seed, values.get((row["epoch"], index, seed)))
            for index, seed in row["conditions"]
        ]
        points = [round(100 * v, 3) if finite(v) else None for _, _, v in cells]
        pictures = [
            dict(sha256=None, prompt=f"p{index + 1}", seed=seed, value=value)
            for (index, seed, _), value in zip(cells, points, strict=True)
        ]
        found.append(
            score(
                key,
                "triggered_likeness",
                True,
                points,
                pictures,
                why=None if row["likeness"] is not None else INCOMPLETE,
                **common,
            )
        )
    return found


# -- export


def newest_lora(workbench, run, checkpoints):
    """The metadata of the run's newest LoRA, {} when there is none that is surely this run's."""
    try:
        workbench.history(run)
        listed = workbench.list_checkpoints(run=run, limit=50)["items"]
        newest = next((x for x in listed if x["kind"] == "lora"), None)
        if newest is None:
            return {}
        path = workbench.resolve(newest["checkpoint"])
        meta = workbench.api("metadata", path=str(path))["meta"] or {}
    except Problem:
        return {}
    ran = effective(meta)
    epoch = newest["epoch"] if newest["epoch"] is not None else whole(ran["epoch"])
    checkpoints.key(epoch, sha(path), whole(ran["steps"]))
    return meta


def other_datasets(record, values, extension, first, crops=False):
    """([described dataset], whether every folder the run read is listed). A folder that cannot
    be read is left out, and then the list is not complete."""
    folders, complete = secondary_folders(values, record.get("family"), first, crops)
    found, seen = [], [first]
    for use, folder in folders:
        if folder is None or any(same_path(folder, x) for x in seen):
            continue
        seen.append(folder)
        if not safe_folder(folder):
            complete = False
            continue
        try:
            snap = snapshot(folder, extension)
        except Problem:
            complete = False
            continue
        drift = dataset_drift(folder, record)
        found.append(
            describe(
                snap,
                f"d{len(found) + 2}",
                use=use,
                started=number(record.get("started_at")),
                drift=drift["status"],
                changed=changed_items(snap, drift),
            )
        )
    return found, complete


def evidence(workbench, run):
    """What is known about one run. A library, "current" or a dataset handle would name a folder
    and let a run be picked, so only a run handle is taken."""
    if not isinstance(run, str) or not RUN.fullmatch(run):
        raise Problem(
            "Name the run by its run handle (run-...), as list_runs shows it."
        )
    found = workbench.joined_evidence(run)
    if found.run != run:
        raise Problem("The evidence is about another run. Refresh the run list.")
    return found


def evaluate(workbench, run, experiments=()):
    """The evaluation of one run in Fizgig's history. Reads only."""
    found = evidence(workbench, run)
    record, board, drift = found.record, found.board, found.drift
    checkpoints = Checkpoints()
    meta = newest_lora(workbench, run, checkpoints)
    scores = [
        row
        for x in dict.fromkeys(experiments)
        for row in comparison_scores(workbench, x, run, checkpoints)
    ] + preview_scores(workbench, run, record, checkpoints)
    key = "d1"
    first = describe(
        board.snap,
        key,
        started=number(record.get("started_at")),
        drift=drift["status"],
        changed=changed_items(board.snap, drift),
    )
    others, complete = other_datasets(
        record, run_values(record), board.ext, found.folder, found.crops
    )
    findings = convert_all(found.candidates, found.general, key, first.numbers)
    likeness = any(s["value"] is not None for s in scores)
    board.cover("names", "measured")
    del board.coverage["trigger_tokens"]  # needs a tokenizer, so it was not asked for
    board.coverage["likeness"] = dict(
        state="measured" if likeness else "unknown", why=None if likeness else NO_SCORES
    )
    untied = record.get("image_loss") and untied_logs(record, found.runs)["picture"]
    offered = workbench.offers_loss(record)
    return evaluation(
        can_measure=capabilities(
            dict.fromkeys(CHECKS, True)
            | dict(loss=offered, caption_changes=offered, likeness=likeness or None)
        ),
        measured=measured_checks(
            board,
            key,
            first.numbers,
            findings,
            untied=("loss",) if untied else (),
            unread={
                d.dataset["dataset"]: sorted(d.numbers.values())
                for d in others
                if d.numbers
            },
        ),
        datasets=[d.dataset for d in (first, *others)],
        datasets_complete=complete,
        run=run_block(found.run, record, meta),
        checkpoints=checkpoints.rows,
        findings=findings,
        scores=scores,
    )


# -- writing


def refuse_dataset(folder, training_folders):
    """The file never goes into a dataset: Curate refuses a frozen folder that changed, and a
    trainer may read what lies there."""
    inside = [folder, *folder.parents]
    if any((p / CURATE_RECORD).exists() for p in inside) or any(
        same_path(p, t) for p in inside for t in training_folders
    ):
        raise Problem("That folder is part of a dataset. Name one outside of it.")
    if snapshot(folder).pictures:
        raise Problem(
            "That folder holds pictures, so it may be a dataset. Name another."
        )


def publish(temporary, target):
    """Give a finished file its name in one step that fails when the name is taken."""
    try:
        os.link(temporary, target)
    except FileExistsError:
        raise Problem(
            f"That folder already has an {FILE}. Name another folder."
        ) from None
    except (OSError, AttributeError, NotImplementedError):
        raise Problem(
            "That place cannot hold hard links, so a file already there could be replaced "
            "unseen. Nothing was written. Name a folder on another drive."
        ) from None


def save(found, folder, training_folders=()):
    """Write evaluation.json whole under a temporary name, then give it its own. Never replaces
    a file, also not one that appears meanwhile."""
    folder = plain_folder(folder)
    refuse_dataset(folder, training_folders)
    text = json.dumps(found.model_dump(), indent=2, ensure_ascii=False, allow_nan=False)
    data = text.encode() + b"\n"
    if len(data) > LIMIT_BYTES:
        raise Problem(
            "The evaluation is too large for its format. Nothing was written."
        )
    target = folder / FILE
    temporary = folder / f".{FILE}.{os.urandom(8).hex()}.tmp"
    try:
        with open(temporary, "xb") as f:
            os.chmod(temporary, 0o600)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        publish(temporary, target)
    except OSError:
        raise Problem("The evaluation file cannot be written there.") from None
    finally:
        temporary.unlink(missing_ok=True)
    return target


def plain_folder(folder):
    folder = Path(folder)
    if not safe_folder(folder):
        raise Problem(
            "Name an existing folder by its absolute path, without links in it."
        )
    return folder


def own_folder(workbench, found):
    """A new folder for this evaluation in the MCP's own state folder."""
    folder = workbench.store.root.resolve() / "evaluations" / found.evaluation
    try:
        folder.parent.mkdir(mode=0o700, exist_ok=True)
        folder.mkdir(mode=0o700)
    except OSError:
        raise Problem(
            "The state folder cannot be written. Check FIZGIG_STATE."
        ) from None
    return folder


def training_folders(workbench):
    """Every folder that a run in the history or the current form names. A run keeps one flat
    map of settings; the form (GET /api/state) keeps one for each model."""
    runs, state = workbench.api("runs")["runs"], workbench.api("state")
    settings = [run_values(r) for r in runs]
    settings += [v for v in run_values(state).values() if isinstance(v, dict)]
    main = [r.get("image_folder") for r in [*runs, state]]
    return [x for x in main if isinstance(x, str) and x.strip()] + [
        folder for values in settings for folder in named_folders(values)
    ]


def export(workbench, run, folder=None, experiments=()):
    """Without a folder the file goes into the state folder. A named one is checked first, so
    nothing is hashed for a place that is refused."""
    if folder is not None:
        folder = plain_folder(folder)
        if os.path.lexists(folder / FILE):
            raise Problem(f"That folder already has an {FILE}. Name another folder.")
    known = training_folders(workbench)
    if folder is not None:
        refuse_dataset(folder, known)
    found = evaluate(workbench, run, experiments)
    return found, save(found, folder or own_folder(workbench, found), known)
