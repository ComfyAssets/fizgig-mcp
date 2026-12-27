"""What a run's log says happened, as counts and epoch numbers. Never a line of it.

Upstream facts (Fizgig 56dfb585): web/server.py _open_run_log() starts one file per launch,
user_data/logs/<YYYY-mm-dd_HHMMSS>_<LoRA name>.log, right after history.start(), and keeps the
newest 20 (LOGS_KEPT): then it deletes the last of all names ending in .log, sorted backwards.
A resume, Continue and automatic restart open one each. A resume or Continue carries on its history record (web/history.py
start()), so one run can own several files. append_log() writes a progress bar's redraw at most
once a minute, and drops a message that shares the bar's line with it, so counts are minimums.
GET /api/log is no substitute: an endless event stream of the current server's console only.

The wording matched below is from families/train.py, training/adaptive_lr.py,
training/loss_logger.py, dataset/image_dataset.py, families/cache.py, web/oom.py (the memory
marks) and web/server.py _run_stages(). Fizgig has no automatic early stop and prints no
divergence message: a run ends early only when it is stopped, paused or fails.
"""

import math
import os
import re
import time
from collections import Counter
from datetime import datetime

from .client import Problem
from .face_scoring import fizgig_source, helper_python
from .review_files import open_file

LOG_LIMIT = 32 * 1024**2  # the end of a longer log is read
LINE_LIMIT = 4000
MAX_EPOCHS = 100
MAX_LOGS = 20
LOGS_KEPT = 20  # Fizgig's own limit
SLACK = 5  # seconds between a history record's times and its log's name

STAMP = re.compile(r"(\d{4}-\d\d-\d\d_\d{6})_(.+)\.log")
LOGGER = re.compile(r"(INFO|WARNING|ERROR|CRITICAL):[\w.]+:")
BAR = re.compile(r"\d+%\|")
TAG = re.compile(r"\[([a-z][a-z _-]{1,24})\]")
WARNING_TAGS = frozenset(
    "adapter batch blocks clip dop finetune loss-watch masks precision "
    "preview previews reg resume sample share slider speed stages state vram".split()
) | {"caption dropout", "block swap"}

NUMBER = r"([^\s,\])]+)"
EPOCH_START = re.compile(r"epoch incremented: \d+ -> (\d+)")
EPOCH_END = re.compile(rf"epoch (\d+)/(\d+)\s+avr_loss={NUMBER}")
RESUME = re.compile(r"\[resume\] from .*: continuing at epoch (\d+)/(\d+)")
ADAPTIVE = re.compile(rf"\[adaptive_lr\] epoch (\d+): loss={NUMBER}")
OWN_EPOCH = re.compile(r"\[[a-z_ -]+\] (?:the )?epoch (\d+)\b")
BAR_LOSS = re.compile(rf"avr_loss={NUMBER}")
BAR_GRADIENT = re.compile(rf"\bgn={NUMBER}")
PREVIEWS = re.compile(r"\[sample\] epoch \d+: (?:\d+ preview|previews )")
PREVIEW_FAILED = re.compile(r"\[previews\] the epoch \d+ preview failed")
PLATEAU = re.compile(r"\[loss-watch\] epoch \d+: training has PLATEAUED")
CACHE_NAN = re.compile(r"NaN in .* [-—] replaced with 0")
NONFINITE = re.compile(r"[+-]?(?:nan|inf(?:inity)?)", re.I)

GPU_MARKS = (
    "cuda out of memory",
    "outofmemoryerror",
    "hip out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)
RAM_MARKS = (
    "defaultcpuallocator: can't allocate memory",
    "defaultcpuallocator: not enough memory",
    "memoryerror",
    "paging file is too small",
    "os error 1455",
    "cannot allocate memory",
    "std::bad_alloc",
)
OUTCOMES = {"✔ Run": "completed", "■ ": "stopped", "⏸ Paused": "paused", "✖ ": "failed"}


def nonfinite(match, group):
    return bool(match and NONFINITE.fullmatch(match[group]))


class Reader:
    """Walks log lines in order, keeping only event names, epochs and counts."""

    def __init__(self):
        self.epoch = None
        self.planned = None
        self.outcome = None
        self.started = set()
        self.events = {}
        self.sources = Counter()

    def add(self, kind, epoch=None):
        event = self.events.setdefault(kind, dict(count=0, epochs=set(), outside=0))
        event["count"] += 1
        epoch = self.epoch if epoch is None else epoch
        if epoch is None:
            event["outside"] += 1
        else:
            event["epochs"].add(epoch)

    def log(self, lines):
        """One launch's log: it starts outside any epoch and without an outcome."""
        self.epoch = self.outcome = None
        for line in lines:
            self.line(line[:LINE_LIMIT].strip())

    def line(self, text):
        if found := LOGGER.match(text):
            self.logged(found[1], text[found.end() :])
            return
        if bar := BAR.search(text):
            # The logger's text can follow a bar's redraw on the same line.
            message = LOGGER.search(text, bar.end())
            self.bar(text[: message.start()] if message else text)
            if not message:
                return
            text = text[message.start() :]
        if found := LOGGER.match(text):
            self.logged(found[1], text[found.end() :])
        else:
            self.console(text)

    def bar(self, text):
        if nonfinite(BAR_LOSS.search(text), 1):
            self.add("nonfinite_loss")
        if nonfinite(BAR_GRADIENT.search(text), 1):
            self.add("nonfinite_gradient")

    def logged(self, level, text):
        own = OWN_EPOCH.match(text)
        own = int(own[1]) if own else None
        if level == "INFO":
            self.info(text, own)
            return
        if level == "WARNING":
            self.add("warnings", own)
            tag = TAG.match(text)
            self.sources[tag[1] if tag and tag[1] in WARNING_TAGS else "other"] += 1
        else:
            self.add("errors", own)
        if PREVIEW_FAILED.match(text):
            self.add("preview_failed", own)
        if CACHE_NAN.match(text):
            self.add("nonfinite_cache")
        self.memory(text)

    def info(self, text, own):
        """Matched at the start only: prompts and paths are quoted further along."""
        if m := EPOCH_START.match(text):
            self.epoch = int(m[1])
            self.started.add(self.epoch)
        elif m := EPOCH_END.match(text):
            # Always written, unlike "epoch incremented", which the log can drop.
            self.epoch = int(m[1])
            self.started.add(self.epoch)
            self.planned = int(m[2])
            if nonfinite(m, 3):
                self.add("nonfinite_loss", int(m[1]))
        elif m := RESUME.match(text):
            self.planned = int(m[2])
            self.add("resume", int(m[1]))
        elif m := ADAPTIVE.match(text):
            if nonfinite(m, 2):
                self.add("nonfinite_loss", own)
            if "(stability:" in text:
                self.add("instability", own)
        elif PREVIEWS.match(text):
            self.add("previews", own)
        elif PLATEAU.match(text):
            self.add("plateau", own)

    def console(self, text):
        """Fizgig's own marks, and what a process prints without a logger."""
        for mark, outcome in OUTCOMES.items():
            if text.startswith(mark):
                self.outcome = outcome
                self.add(outcome)
                if "system memory (RAM) ran out" in text:
                    # Linux kills the process without a message: only this line tells.
                    self.add("out_of_memory_ram")
                return
        if text.startswith("↻ Out-of-memory recovery"):
            self.add("memory_recovery")
        elif text.startswith("Traceback (most recent call last)"):
            self.add("errors")
        elif "expandable_segments: memory mapping failed" in text:
            self.add("memory_pressure")
        else:
            self.memory(text)

    def memory(self, text):
        low = text.lower()
        if any(m in low for m in GPU_MARKS):
            self.add("out_of_memory_gpu")
        elif any(m in low for m in RAM_MARKS):
            self.add("out_of_memory_ram")

    def result(self):
        early = None if self.outcome is None else self.outcome != "completed"
        return dict(
            epochs=dict(
                started=len(self.started),
                first=min(self.started, default=None),
                last=max(self.started, default=None),
                planned=self.planned,
            ),
            outcome=dict(
                state=self.outcome,
                stopped_early=early,
                last_epoch=self.epoch,
                planned_epochs=self.planned,
            ),
            events={
                kind: dict(
                    count=e["count"],
                    epochs=sorted(e["epochs"])[-MAX_EPOCHS:],
                    outside_epochs=e["outside"],
                )
                for kind, e in self.events.items()
            },
            warnings_by_source=dict(self.sources),
        )


def classify(logs, planned=None):
    """The events of one run's logs (each an iterable of lines), oldest first. planned: the
    epochs its settings ask for, when no line says it."""
    reader = Reader()
    for lines in logs:
        reader.log(lines)
    reader.planned = reader.planned or planned
    return reader.result()


def logs_folder(what="Log events are"):
    """Fizgig's log folder, found from FIZGIG_SOURCE or FIZGIG_PYTHON as the helpers are."""
    if os.getenv("FIZGIG_SOURCE", "").strip():
        source = fizgig_source(None)
    else:
        source = fizgig_source(helper_python(what))
    return source.parent / "user_data" / "logs"


def old_logs(starts: int) -> dict:
    """How many of the oldest logs so many new runs make Fizgig delete, as things are now. It
    depends on other runs too, so it is shown with a plan and never part of what it binds."""
    fixed = dict(new=starts, kept=LOGS_KEPT)
    if os.getenv(
        "FIZGIG_USER_DATA"
    ):  # upstream user_data.py: its logs are then elsewhere
        reason = "FIZGIG_USER_DATA is set, and logs in such a folder are not read."
        return dict(state="unknown", reason=reason, **fixed)
    try:
        folder = logs_folder("Counting Fizgig's logs is")
        there = sum(name.endswith(".log") for name in os.listdir(folder))
    except Problem as e:
        return dict(state="unknown", reason=str(e), **fixed)
    except FileNotFoundError:
        reason = "Fizgig's log folder is not there. Fizgig makes it with its first run."
        return dict(state="unknown", reason=reason, **fixed)
    except OSError:
        reason = "Fizgig's log folder cannot be read."
        return dict(state="unknown", reason=reason, **fixed)
    return dict(
        state="counted",
        logs=there,
        can_remove=max(0, there + starts - LOGS_KEPT),
        **fixed,
        note="Every run that starts or resumes adds a log, and Fizgig then deletes the oldest "
        "beyond its limit. Log events of those runs cannot be read afterwards: copy a log you "
        "want to keep first. A run that Fizgig restarts by itself adds one more. The count "
        "assumes Fizgig's default user_data folder: a FIZGIG_USER_DATA set only for Fizgig "
        "cannot be seen from here.",
    )


def seconds(value):
    return (
        float(value) if type(value) in (int, float) and math.isfinite(value) else None
    )


def run_logs(folder, record, runs):
    """The record's own log files, oldest first: its LoRA name, opened while it ran, and not
    opened by another run of the same name."""
    begun = seconds(record.get("started_at"))
    if begun is None:
        return []
    resumed = seconds(record.get("resumed_at"))
    if record.get("result") in ("running", "unknown"):
        ended = time.time()
    else:
        ended = seconds(record.get("ended_at")) or time.time()
        if resumed is not None and resumed > ended:
            ended = time.time()

    def label(lora):
        return re.sub(r"[^\w.-]+", "_", lora or "run")[:80]

    name = label(record.get("lora"))
    rivals = [
        at
        for r in runs
        if r.get("id") != record.get("id") and label(r.get("lora")) == name
        for at in (seconds(r.get("started_at")), seconds(r.get("resumed_at")))
        if at is not None
    ]
    found = []
    try:
        entries = sorted(p.name for p in folder.iterdir())
    except OSError:
        return []
    for entry in entries:
        m = STAMP.fullmatch(entry)
        if not m or m[2] != name:
            continue
        try:
            opened = datetime.strptime(m[1], "%Y-%m-%d_%H%M%S").timestamp()
        except ValueError:
            continue
        # The name holds whole seconds, so it can read just before the record's time.
        if not begun - 1 <= opened <= ended + SLACK:
            continue
        if any(at - 1 <= opened <= at + SLACK for at in rivals):
            continue
        found.append(folder / entry)
    return found[-MAX_LOGS:]


def read_log(path):
    """(lines, truncated) of a regular file, or None. A link is not followed."""
    try:
        with open(open_file(path), "rb") as f:
            size = os.fstat(f.fileno()).st_size
            f.seek(max(0, size - LOG_LIMIT))
            data = f.read(LOG_LIMIT)
    except OSError:
        return None
    lines = data.decode("utf-8", "replace").splitlines()
    cut = size > LOG_LIMIT
    return lines[1:] if cut else lines, cut


def planned_epochs(record):
    values = record.get("values")
    text = str(values.get("MAX_TRAIN_EPOCHS")) if isinstance(values, dict) else ""
    return int(text) if re.fullmatch(r"[1-9][0-9]{0,5}", text) else None


def log_events(record, runs):
    """The reply block for one history record; {"logs_read": 0, "note"} without a log."""
    if os.getenv("FIZGIG_USER_DATA"):
        return dict(
            logs_read=0,
            note="FIZGIG_USER_DATA is set, and logs in such a folder are not read.",
        )
    try:
        paths = run_logs(logs_folder(), record, runs)
    except Problem as e:
        return dict(logs_read=0, note=str(e))
    read = [r for r in map(read_log, paths) if r]
    if not read:
        return dict(
            logs_read=0,
            note="No readable log of this run. Fizgig keeps the 20 newest.",
        )
    return dict(
        logs_read=len(read),
        truncated=any(cut for _, cut in read),
        **classify([lines for lines, _ in read], planned_epochs(record)),
        note="Counts are matching log lines and are minimums: Fizgig writes progress to "
        "its log about once a minute.",
    )
