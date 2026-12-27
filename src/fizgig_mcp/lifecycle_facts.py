"""What a start, pause, resume or stop depends on, read and reduced. Nothing here sends a request.

Upstream facts, read in web/server.py, web/queue.py, web/history.py and families/train.py at both
revisions in CHECKED, whose code for these routes is identical:

- GET /api/run is the server's one run slot: running (a process lives), state, lora, output_dir,
  family, values, image_folder, pause, resume (the saved state of a paused run) and, except for a
  pause restored after a Fizgig restart, history_id. Between two stages running is false while
  state stays "running": /api/pause and /api/stop then do nothing.
- POST /api/start {family, values, image_folder, anyway} answers problems, warnings (nothing
  started; anyway skips them), fetching (it downloads the model and then starts), ok, or ok with
  queued. It would also replace a paused run in the slot and drop the startup question.
- POST /api/pause and /api/stop take no run id. A pause is a flag the trainer reads at the end of
  the epoch, where it saves its state and exits. Stop ends the process at once, or else sets a
  paused run aside; its saves stay. Both hold a queue that has items.
- A run that ends out of memory can start again by itself, from its newest save or from the
  beginning, with the same or lighter settings. A pause that finds no saved state just ends.
- GET /api/runs lists a run that still trains as unknown a week after its first start.
- POST /api/resume {} builds the trainer command again from the run's settings and the current
  preferences, as POST /api/plan does with RESUME_TRAINING set to the saved state. It trains the
  server's own paused run on, in the newest history record of that name and folder. The queue held for that pause follows it afterwards.
- A Fizgig restart records a run that was training as stopped.
"""

import hashlib
import os
import re
import stat
from pathlib import Path

from .client import Problem, digest
from .datasets import same_path
from .review_files import JUNCTION, is_link
from .settings_form import NAME, PATH_KEY, RESUME
from .store import OWN_LOCKS
from .training_status import number

START, PAUSE = "train_start", "train_pause"
RESUME_RUN, STOP = "train_resume", "train_stop"
OPERATIONS = frozenset({START, PAUSE, RESUME_RUN, STOP})
RELEASES = OWN_LOCKS  # pause and stop give the GPU back, so nothing may delay them
ROUTES = {START: "start", PAUSE: "pause", RESUME_RUN: "resume", STOP: "stop"}
CHECKED = (  # the Fizgig commits all four actions were read in
    "56dfb585b36097ca7ae6d6469b87bb8992097cb6",
    "bf6ccddcad98e96a632c554d148b984cff8a4881",
)

REFMOD = "minimax_refmod"  # made in one go: upstream refuses to pause it
MOVES = frozenset({"moving", "back", "moved"})
STATE_MARKERS = ("training_state.json", "random_states_0.pkl")
FILES_LIMIT = 50_000
HASH_LIMIT = 256 * 1024**2  # bytes; pictures, captions and masks are far smaller
RUN_SHAPE = dict(
    running=bool,
    state=str,
    lora=str,
    output_dir=str,
    family=str,
    values=dict,
    image_folder=str,
    pause=bool,
)
SPEED = re.compile(r"(\d+(?:\.\d+)?) ?(s/it|it/s)")
# Settings that name a run but do not change how long it trains.
COST_FREE = frozenset({NAME, "LORA_OUTPUT_DIR"})


def supported(commit):
    """Refuse a Fizgig whose code for these actions was not read. It reports full hashes."""
    if commit not in CHECKED:
        raise Problem(
            f"This action is unsupported on Fizgig commit {(commit or 'unknown')[:12]}. It "
            f"was checked on {', '.join(c[:8] for c in CHECKED)} only. Use Fizgig's own page."
        )


def checked_run(run):
    """The run slot, refused when a field these actions rely on is missing or has another type."""
    if (
        any(type(run.get(k)) is not t for k, t in RUN_SHAPE.items())
        or "startup" not in run
    ):
        raise Problem(
            "Fizgig's run status has an unsupported shape. Use Fizgig's own page."
        )
    return run


def phase(run):
    """running, paused, between (two processes of one run) or none."""
    if run["running"]:
        return "running" if run["state"] in ("running", "starting") else "none"
    if run["state"] == "paused":
        return "paused"
    return "between" if run["state"] in ("running", "starting") else "none"


def paused_slot(run, row):
    """Whether the run slot holds this record's run, paused, whatever the record says. A pause
    restored after a Fizgig restart has no id, only the name and output folder."""
    return (
        phase(run) == "paused"
        and run.get("history_id") in (None, "", row.get("id"))
        and str(row.get("lora") or "").lower() == run["lora"].lower()
        and same_path(row.get("output_dir"), run["output_dir"])
    )


def slot(run):
    """What must not differ between the preview and the request. Progress may."""
    return digest(
        [
            phase(run),
            run["state"],
            run.get("history_id"),
            run["lora"],
            run["output_dir"],
            run["family"],
            run["image_folder"],
            run["values"],
            run["pause"],
            run.get("resume"),
            run.get("resume_mode"),
            run["startup"],
            (run.get("move") or {}).get("state"),
        ]
    )


def stamp(path):
    """A model or other single file by identity: hashing gigabytes at each check is too slow."""
    s = os.stat(path)
    return [os.path.realpath(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]


def content(path):
    """A plain file's SHA-256, or its identity when it is very large. Links are refused."""
    s = os.lstat(path)
    if (
        stat.S_ISLNK(s.st_mode)
        or getattr(s, "st_reparse_tag", 0) == JUNCTION
        or not stat.S_ISREG(s.st_mode)
    ):
        raise Problem(
            "The training files hold a link or special file, which cannot be checked. "
            "Replace it with a plain file, or use Fizgig's own page."
        )
    if s.st_size > HASH_LIMIT:
        return stamp(path)
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def failed_walk(error):
    raise error


def tree(folder, counter):
    """Every file under a folder with its content. A link or an unreadable part is refused."""
    found = []
    if is_link(folder):
        raise Problem("A training folder is a link. Use the real folder in Fizgig.")
    for root, folders, files in os.walk(folder, onerror=failed_walk):
        counter.append(len(folders) + len(files))
        if sum(counter) > FILES_LIMIT:
            raise Problem(
                "The training folders hold too many files to check. Use Fizgig's own page."
            )
        folders.sort()
        for name in folders:
            full = os.path.join(root, name)
            if is_link(full):
                raise Problem("A training folder holds a link to another folder.")
            found.append([os.path.relpath(full, folder)])
        for name in sorted(files):
            full = os.path.join(root, name)
            found.append([os.path.relpath(full, folder), content(full)])
    return found


def files_digest(folders, files=()):
    """Folders by content and single files by identity."""
    counter = []
    try:
        return digest(
            [
                [[p, os.path.realpath(p), tree(p, counter)] for p in folders],
                [[p, stamp(p) if os.path.exists(p) else "missing"] for p in files],
            ]
        )
    except OSError:
        raise Problem("A training file or folder cannot be read.") from None


def inputs_digest(folder, values, more=()):
    """The dataset and every other file or folder the settings name, except the output."""
    keys = {k for k in values if PATH_KEY.search(k)} | set(more)
    named = {
        v.strip()
        for k in keys - {"LORA_OUTPUT_DIR", RESUME}
        if isinstance(v := values.get(k), str) and v.strip()
    }
    if not all(map(os.path.isabs, named)):
        raise Problem(
            "A file or folder setting is a relative path, which cannot be checked from here. "
            "Set its full path in Fizgig."
        )
    folders = {folder} | {p for p in named if os.path.isdir(p)}
    return files_digest(sorted(folders), sorted(named - folders))


def complete_state(path):
    """Whether a saved state folder has the mark its last file leaves."""
    return os.path.isdir(path) and any(
        os.path.isfile(os.path.join(path, x)) for x in STATE_MARKERS
    )


def saved_epoch(row):
    """The epoch of the run's newest complete saved state, or None (upstream latest_state)."""
    wanted = re.compile(re.escape(str(row.get("lora"))) + r"-(\d{6})-state")
    since = (number(row.get("started_at")) or 0) - 2
    found, folder = [], str(row.get("output_dir") or "")
    if not os.path.isabs(folder):  # relative to Fizgig, not to this program
        return None
    try:
        for entry in os.scandir(folder):
            if m := wanted.fullmatch(entry.name):
                marks = [Path(entry.path, x) for x in STATE_MARKERS]
                times = [x.stat().st_mtime for x in marks if x.is_file()]
                if times and max(times) >= since:
                    found.append(int(m[1]))
    except OSError:
        return None
    return max(found, default=None)


def state_epoch(path):
    """The epoch in the name of a saved state folder or a fine-tune's checkpoint."""
    m = re.search(r"-(\d{6})(?:-state|\.safetensors)$", str(path))
    return int(m[1]) if m else None


def minutes(seconds):
    return max(1, round(seconds / 60))


def unknown_cost(reason):
    return dict(state="unknown", reason=reason)


def seconds_of(row):
    """How long a run trained in one go, or None: a resumed run's record spans its pause."""
    start, end = number(row.get("started_at")), number(row.get("ended_at"))
    if row.get("resumed_at") or start is None or end is None or end <= start:
        return None
    return end - start


def finished_like(rows, family, folder, values, free=COST_FREE):
    """[(record, seconds)] of finished runs on this folder whose settings differ in free only."""

    def recipe(v):
        return {
            k: x
            for k, x in v.items()
            if k not in free and not k.startswith("_") and x not in ("", None)
        }

    wanted = digest(recipe(values))
    return [
        (r, s)
        for r in rows
        if r.get("result") == "finished"
        and r.get("family") == family
        and same_path(r.get("image_folder"), folder)
        and isinstance(r.get("values"), dict)
        and digest(recipe(r["values"])) == wanted
        and (s := seconds_of(r))
    ]


def start_cost(rows, family, folder, values):
    """The time finished runs with the same settings on the same folder took."""
    took = [minutes(s) for _, s in finished_like(rows, family, folder, values)]
    if not took:
        return unknown_cost(
            "No finished run in Fizgig's history has these settings on this folder."
        )
    return dict(
        state="recorded",
        runs=len(took),
        minutes=[min(took), max(took)],
        basis="Finished runs with the same settings on this folder. Its pictures may have "
        "changed since.",
    )


def steps_only(row):
    """The training steps left at the speed Fizgig last showed, None when it is not recorded.
    Upstream _progress_dict() keeps the console's own figures, such as "2.92 s/it"."""
    progress = row.get("progress")
    if not isinstance(progress, dict):
        return None
    step, total = (number(progress.get(k)) for k in ("step", "total_steps"))
    speed = SPEED.fullmatch(str(progress.get("speed")))
    if step is None or total is None or total <= step or not speed:
        return None
    pace = float(speed[1])
    if not pace:
        return None
    seconds = (total - step) * (pace if speed[2] == "s/it" else 1 / pace)
    return dict(
        minutes=minutes(seconds),
        basis="Only the training steps left, at the last speed Fizgig recorded, which varies. "
        "Loading, previews and saves come on top.",
    )


def resume_cost(row):
    """The whole time is always unknown: how much of a run's time was one-time loading, which a
    resume does again, is not recorded. The training steps left are given apart."""
    steps = steps_only(row)
    return unknown_cost(
        "A resume loads the model again, and the run's record does not separate the time for "
        "loading and caching from the training."
    ) | (dict(steps_only=steps) if steps else {})
