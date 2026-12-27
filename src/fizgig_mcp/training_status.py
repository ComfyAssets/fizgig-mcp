"""What Fizgig is doing now, and one run's training health, as counts and handles only.

Upstream facts (Fizgig 56dfb585, web/server.py): GET /api/run is the live run (state, stage,
progress from _progress_dict, image_folder, web_queue from web/queue.py status()); GET /api/stats
gives vram/ram as [used, total] bytes; GET /api/prep/status?since=N returns the prep log from N
(so a large N returns no text, only its size). GET /api/runs/loss is step_log.read(); /api/runs/
image_loss is image_loss.residuals() plus each image's path, and answers 404 without a loss log;
/api/runs/train_maps without key lists keys and epochs only, with key and t one picture's grids
{"loss": {w, h, v}, "effect": {w, h, v}} per epoch (training/train_maps.py).
"""

import math
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from . import gone
from .catalog import Handle
from .client import Problem
from .datasets import image_id, same_path
from .jobs import check
from .run_folders import Use, effective, path_of, use_of, used_keys
from .training_log import log_events

RUN_STATES = frozenset(
    {"idle", "starting", "running", "paused", "completed", "stopped", "failed", "moved"}
)
ACTIVE = frozenset({"starting", "running", "paused"})
JOB_STATE = re.compile(r"^[a-z_]{1,24}$")
SAFE_TEXT = re.compile(r"^[\w .:/%()+-]{0,40}$")
VERDICTS = (
    "excluded",
    "stuck",
    "suspect",
    "watch",
    "warmup",
    "exhausted",
    "learning",
    "mid",
    "easy",
)
PROBLEMS = ("excluded", "stuck", "suspect", "watch")  # app.js IL_PROBLEMS
JOBS = ("prep", "look", "captions", "profile", "royale", "refmod", "studio")
NO_LOG = 10**12  # since= beyond any log: prep/status returns its size, never text
GiB = 2**30
DIVERGING = 1.5  # an epoch mean this many times the lowest one before it
PLATEAU_MIN_EPOCHS = 10  # twice the 5-epoch slope window


def is_active(run):
    return bool(run.get("running") or run.get("state") in ACTIVE)


def active_folder(run):
    """The folder a starting, running or paused run trains on, else None. It may read more:
    active_use() says whether a dataset is in use."""
    return run.get("image_folder") or None if is_active(run) else None


def active_use(run: dict, folder: Path) -> Use | None:
    """How the starting, running or paused run uses a folder. GET /api/run has its settings."""
    if not is_active(run):
        return None
    return use_of(folder, run.get("image_folder"), run.get("values"), run.get("family"))


def any_active(run):
    return bool(
        run.get("running")
        or run.get("state") not in {"idle", "completed", "stopped", "failed", "moved"}
    )


def safe_text(value):
    return value if isinstance(value, str) and SAFE_TEXT.fullmatch(value) else None


def number(value):
    """A finite number, else None: Fizgig's JSON carries NaN and Infinity as they are."""
    return value if type(value) in (int, float) and math.isfinite(value) else None


UNTIED = (
    "The {what} log cannot be tied to this run: another run used the same output folder, or "
    "nothing was written to it since this run started."
)
NO_LOG_FILE = (
    "The {what} log is not there: this run has not written one, or it was deleted."
)


def untied_logs(record, runs):
    """{step, picture}: why that loss log is missing or may hold another run's numbers, None when
    it is this run's own.

    Upstream facts (Fizgig 56dfb585): the loss by step is .fizgig_loss_<LoRA>.jsonl and the
    per-picture log loss_log/per_image_loss.jsonl, both in the output folder. A run is recorded
    before it caches, but empties the first (training/step_log.py StepLog) and moves the second
    away (families/loss_watch.py _cleanup) only when its trainer starts. So a log is the run's own
    when it was written after the run started and no other run could have written it since."""
    started = number(record.get("started_at"))
    raw_dir = record.get("output_dir") or ""
    if not raw_dir or not Path(raw_dir).is_absolute():
        return dict(
            step=UNTIED.format(what="loss"),
            picture=UNTIED.format(what="per-picture loss"),
        )
    folder = Path(raw_dir)
    name = str(record.get("lora") or "").lower()

    def written(path):
        try:
            return started is not None and (folder / path).stat().st_mtime >= started
        except OSError:
            return False

    def overlaps(other):
        times = [other.get(k) for k in ("started_at", "resumed_at", "ended_at")]
        return (
            number(times[0]) is None
            or other.get("result") in ("running", "unknown")
            or max(number(t) or 0 for t in times) >= started
        )

    others = [
        o
        for o in runs
        if o.get("id") != record.get("id")
        and same_path(o.get("output_dir"), record.get("output_dir"))
    ]
    namesakes = [o for o in others if str(o.get("lora") or "").lower() == name]
    logs = dict(
        step=("loss", f".fizgig_loss_{record.get('lora')}.jsonl", namesakes),
        picture=("per-picture loss", "loss_log/per_image_loss.jsonl", others),
    )

    def problem(what, path, rivals):
        if written(path) and not any(map(overlaps, rivals)):
            return None
        lost = gone.is_gone(folder / path)
        return (NO_LOG_FILE if lost else UNTIED).format(what=what)

    if gone.is_gone(folder, folder=True):
        return dict.fromkeys(logs, gone.RUN_FOLDER)
    return {key: problem(*log) for key, log in logs.items()}


def job_state(reply):
    s = reply.get("state") if isinstance(reply, dict) else None
    return s if isinstance(s, str) and JOB_STATE.fullmatch(s) else "unknown"


def slope(values):
    n = len(values)
    if n < 2:
        return None
    mx, my = (n - 1) / 2, sum(values) / n
    den = sum((i - mx) ** 2 for i in range(n))
    val = sum((i - mx) * (v - my) for i, v in enumerate(values)) / den
    return round(val, 6) if math.isfinite(val) else None


def diverging_epochs(means):
    """Epochs whose mean loss is at least DIVERGING times the lowest earlier epoch mean. A mean
    of zero or less is no baseline: every later loss would be far above it."""
    found, lowest = [], None
    for epoch, value in means:
        if lowest is not None and value >= DIVERGING * lowest:
            found.append(epoch)
        if value > 0:
            lowest = value if lowest is None else min(lowest, value)
    return found


def epoch_means(data):
    """([[epoch, mean loss]], epochs whose mean is not finite) of a loss reply."""
    rows = [
        m for m in data.get("epoch_mean") or [] if isinstance(m, list) and len(m) == 3
    ]
    means = [[m[1], m[2]] for m in rows if number(m[2]) is not None]
    return means, [
        m[1] for m in rows if type(m[2]) is float and not math.isfinite(m[2])
    ]


def loss_summary(data):
    means, nonfinite = epoch_means(data)
    last5 = [v for _, v in means[-5:]]
    s = slope(last5)
    avg = data.get("running_avg") or []
    lrs = [
        p[3]
        for p in data.get("points") or []
        if isinstance(p, list) and len(p) == 4 and number(p[3]) is not None
    ]
    plateau, reason = plateau_of(means, s)
    return dict(
        steps=data.get("steps") or 0,
        epochs=len(data.get("epochs") or []),
        epoch_mean=means[-50:],
        nonfinite_epochs=nonfinite[-50:],
        diverging_epochs=diverging_epochs(means)[-50:],
        running_avg_last=number(avg[-1][1])
        if avg and isinstance(avg[-1], list)
        else None,
        slope_last_5_epochs=s,
        lr_last=lrs[-1] if lrs else None,
        plateau=plateau,
        plateau_reason=reason,
    )


def plateau_of(means, s):
    """(plateau, reason). Flat: the last 5 epoch means move less than 1% of their mean per
    epoch. Never claimed before PLATEAU_MIN_EPOCHS epochs: early epochs are too few to tell
    a plateau from a slow descent."""
    if len(means) < PLATEAU_MIN_EPOCHS:
        return None, (
            f"Too few epochs to judge: {len(means)} of at least {PLATEAU_MIN_EPOCHS}."
        )
    last5 = [v for _, v in means[-5:]]
    mean = sum(last5) / len(last5)
    if not mean or s is None:
        return None, "The epoch means cannot be judged."
    flat = abs(s) < 0.01 * abs(mean)
    return flat, (
        "The last 5 epoch means move less than 1% per epoch."
        if flat
        else "The last 5 epoch means still move 1% or more per epoch."
    )


def grid_mean(grid):
    v = grid.get("v") if isinstance(grid, dict) else None
    if not isinstance(v, list) or not v:
        return None
    nums = [x for x in v if number(x) is not None]
    return round(sum(nums) / len(nums), 6) if nums else None


def slot_record(run, rows):
    """The history record (newest first in rows) of the run Fizgig has now, or None.

    A running run is known by its history id: after a week Fizgig lists its result as unknown.
    A paused one may have come back from its files without an id, and Fizgig stops or resumes
    the newest record with its name (in any case) and output folder. So that record must be the
    paused run itself, and no other namesake may look unfinished."""
    name = str(run.get("lora") or "").lower()
    namesakes = [
        r
        for r in rows
        if str(r.get("lora") or "").lower() == name
        and same_path(r.get("output_dir"), run.get("output_dir"))
    ]
    key = run.get("history_id")
    if run.get("state") != "paused" or run.get("running"):
        return next(
            (
                r
                for r in namesakes
                if (r.get("id") == key if key else r.get("result") == "running")
            ),
            None,
        )
    if not namesakes:
        return None
    row, *others = namesakes
    own = (
        row.get("result") == "paused"
        and key in (None, "", row.get("id"))
        and row.get("lora") == run.get("lora")
        and row.get("family") == run.get("family")
        and same_path(row.get("image_folder"), run.get("image_folder"))
        and not any(r.get("result") in ("running", "paused") for r in others)
    )
    return row if own else None


class TrainingStatus:
    """Workbench mixin: read-only live state and training signals."""

    def run_status(self):
        run = self.api("run")
        check(
            isinstance(run, dict) and "state" in run,
            "Unexpected run status from Fizgig. Check the UI.",
        )
        return run

    def live_record(self, run=None, runs=None):
        """The history record of the starting, running or paused run, if any."""
        run = run or self.run_status()
        if not active_folder(run):
            return None
        return slot_record(run, self.api("runs")["runs"] if runs is None else runs)

    def run_handle(self, record):
        return self.store.handle(
            "run", {k: record[k] for k in ("id", "family", "lora", "output_dir")}
        )

    def get_training_status(self, include_queue: bool = True):
        """What Fizgig is doing now: the live run's state and progress, the queue, background jobs, GPU memory and which dataset handles are locked by training: dataset_locked is the training folder, other_datasets_locked the further ones the run reads (null when Fizgig does not say). Read-only; no names or paths."""
        run = self.run_status()
        stats = self.api("stats")
        jobs = dict(
            prep=job_state(self.api("prep/status", since=NO_LOG)),
            look=job_state(self.api("look/status")),
            captions=job_state(self.api("captions/status")),
            **{k: job_state(self.api(k + "/status")) for k in JOBS[3:]},
        )
        state = run.get("state")
        progress = run.get("progress") if isinstance(run.get("progress"), dict) else {}
        record = self.live_record(run)
        folder = active_folder(run)
        result = dict(
            training=dict(
                state=state if state in RUN_STATES else "unknown",
                running=bool(run.get("running")),
                paused=state == "paused",
                stage=safe_text(run.get("stage")),
                family=safe_text(run.get("family")),
                run=self.run_handle(record) if record else None,
                epoch=number(progress.get("epoch")),
                total_epochs=number(progress.get("total_epochs")),
                step=number(progress.get("step")),
                total_steps=number(progress.get("total_steps")),
                percent=number(progress.get("percent")),
                eta=safe_text(progress.get("eta")),
            ),
            jobs=jobs,
            gpu=self.gpu(stats),
            dataset_locked=self.locked_handle(folder),
            other_datasets_locked=self.other_locked(run),
        )
        if include_queue:
            result["queue"] = self.queue(run)
        return result

    def other_locked(self, run):
        """Handles of the further folders the active run reads, None when it does not say or
        names one by a relative path."""
        if not is_active(run):
            return []
        values = run.get("values")
        if not isinstance(values, dict) or not values:
            return None
        found_switches = effective(values, run.get("family"))
        if (
            found_switches["regularisation"] is True
            and found_switches["kind"] == "unknown"
        ):
            return None
        main = run.get("image_folder")
        used = [path_of(values.get(k)) for _, k in used_keys(values, run.get("family"))]
        if any(p and not p.is_absolute() for p in used):
            return None
        found = [
            self.locked_handle(f)
            for f in used
            if f and not (main and same_path(f, main))
        ]
        return list(dict.fromkeys(h for h in found if h))

    def locked_handle(self, folder):
        if not folder or not Path(folder).is_absolute() or not Path(folder).is_dir():
            return None
        return self.dataset_handle(Path(folder))

    @staticmethod
    def gpu(stats):
        def gb(pair, i):
            v = pair[i] if isinstance(pair, list) and len(pair) == 2 else None
            return round(v / GiB, 2) if number(v) is not None else None

        peak = number(stats.get("vram_peak"))
        return dict(
            vram_used_gb=gb(stats.get("vram"), 0),
            vram_total_gb=gb(stats.get("vram"), 1),
            vram_peak_gb=round(peak / GiB, 2) if peak is not None else None,
            ram_used_gb=gb(stats.get("ram"), 0),
        )

    @staticmethod
    def queue(run):
        q = run.get("web_queue") if isinstance(run.get("web_queue"), dict) else {}
        items = q.get("items") if isinstance(q.get("items"), list) else []
        return dict(
            held=bool(q.get("held")),
            waiting=bool(q.get("waiting")),
            failed=bool(q.get("failed")),
            items=[
                dict(
                    kind=safe_text(i.get("kind")) or "training",
                    family=safe_text(i.get("family")),
                    continues=bool(i.get("continues")),
                )
                for i in items[:50]
                if isinstance(i, dict)
            ],
        )

    # -- training signals

    def get_training_signals(
        self,
        run: Handle | Literal["live"] = "live",
        per_image: bool = True,
        maps: bool = False,
        limit: Annotated[int, Field(ge=1, le=100)] = 24,
        events: bool = True,
    ):
        """Training health for one run (a run handle from list_runs) or the live one: the loss trend by epoch with non-finite and diverging epochs, per-image loss-watch verdicts with the problem images first, classified events from the run's log (warnings, errors, out of memory, NaN or infinite loss, instability, plateau, resume, previews, epoch boundaries and how it ended) as counts and epoch numbers, and optionally training-map numbers. availability says which logs exist and whether each can be tied to this run; a log that may be another run's is left out. Read-only; images are img- ids, never names, and log lines are never returned."""
        runs = self.api("runs")["runs"]
        record, live = self.signal_record(run, runs=runs)
        untied = untied_logs(record, runs) if record else dict(step="", picture="")
        loss = {}
        if untied["step"] is None:
            loss = self.api("runs/loss", id=record["id"])
        availability = dict(
            loss=bool(loss.get("steps")),
            image_loss=untied["picture"] is None and bool(record.get("image_loss")),
            maps=bool(record and record.get("train_maps")),
            loss_tied_to_run=untied["step"] is None if record else None,
            image_loss_tied_to_run=untied["picture"] is None if record else None,
        )
        result = dict(
            run=self.run_handle(record) if record else None,
            live=live,
            loss=loss_summary(loss),
            availability=availability,
        )
        if per_image and availability["image_loss"]:
            result["per_image"] = self.per_image(record, limit, availability)
        if availability["maps"]:
            result["maps"] = self.map_summary(record, maps, availability)
        if events:
            log = log_events(record, runs) if record else None
            availability["log"] = bool(log and log["logs_read"])
            if log:
                result["log_events"] = log
        return result

    def signal_record(self, run, runs=None):
        if runs is None:
            runs = self.api("runs")["runs"]
        if run == "live":
            record = self.live_record(runs=runs)
            if record:
                record = next((r for r in runs if r.get("id") == record["id"]), record)
            return record, True
        origin = self.store.get("run", run)
        record = next(
            (
                r
                for r in runs
                if r.get("id") == origin["id"] and r.get("lora") == origin["lora"]
            ),
            None,
        )
        check(record, "That run is no longer in Fizgig's history.")
        if (
            record.get("result") == "unknown"
        ):  # so listed after a week, still training or not
            status = self.run_status()
            return record, is_active(status) and slot_record(status, runs) is record
        return record, record.get("result") in ("running", "paused")

    def per_image(self, record, limit, availability):
        try:
            data = self.api("runs/image_loss", id=record["id"])
        except Problem:
            availability["image_loss"] = False
            return None
        images = [i for i in data.get("images") or [] if isinstance(i, dict)]
        counts = {v: 0 for v in VERDICTS}
        for im in images:
            verdict = im.get("verdict") if im.get("verdict") in VERDICTS else "none"
            counts[verdict] = counts.get(verdict, 0) + 1
        flagged = sorted(
            (im for im in images if im.get("verdict") in PROBLEMS),
            key=lambda im: (
                PROBLEMS.index(im["verdict"]),
                -(number(im.get("recent")) or 0),
            ),
        )
        return dict(
            counts_by_verdict=counts,
            images=len(images),
            flagged=[self.flag(im) for im in flagged[:limit]],
            flagged_total=len(flagged),
            live=bool(data.get("live")),
        )

    @staticmethod
    def flag(im):
        raw = str(im.get("path") or "").replace("\\", "/")
        name = Path(raw).name or str(im.get("key"))
        return dict(
            image=image_id(name),
            verdict=im["verdict"],
            multiplier=number(im.get("multiplier")),
            recent=number(im.get("recent")),
            mean=number(im.get("mean")),
            n=number(im.get("n")),
            caption_queued=bool(im.get("queued")),
            caption_applied_epoch=number(im.get("applied")),
        )

    def map_summary(self, record, detail, availability):
        try:
            first = self.api("runs/train_maps", id=record["id"])
        except Problem:
            availability["maps"] = False
            return None
        keys = [k for k in first.get("keys") or [] if isinstance(k, str)]
        steps = [t for t in first.get("timesteps") or [] if number(t) is not None]
        result = dict(
            keys=len(keys),
            epochs=[
                e.get("epoch") for e in first.get("epochs") or [] if isinstance(e, dict)
            ],
        )
        if not detail or not keys or not steps:
            return result
        names = first.get("images") if isinstance(first.get("images"), dict) else {}
        t = steps[len(steps) // 2]
        result["t"] = t
        result["per_key"] = [self.map_key(record, k, t, names) for k in keys[:3]]
        return result

    def map_key(self, record, key, t, names):
        data = self.api("runs/train_maps", id=record["id"], key=key, t=f"{float(t):g}")
        rows = []
        for e in data.get("epochs") or []:
            grids = ((e.get("maps") or {}).get(key) or {}).get(f"{float(t):g}") or {}
            rows.append(
                [
                    e.get("epoch"),
                    grid_mean(grids.get("loss")),
                    grid_mean(grids.get("effect")),
                ]
            )
        raw = str(names.get(key) or "").replace("\\", "/")
        name = Path(raw).name or key
        return dict(
            image=image_id(name),
            epochs=rows[-50:],
            columns=["epoch", "loss_mean", "effect_mean"],
        )
