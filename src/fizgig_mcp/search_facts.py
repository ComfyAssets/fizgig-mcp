"""The rules of a bounded search: what may vary, what it may cost and what its results say.

Pure functions, so budgets, ties and trade-offs are testable without Fizgig. Nothing here picks a
winner: a result is a set of trials the matched evidence supports, which may be empty.

Upstream facts, read at 56dfb585 only (web/server.py, web/oom.py, web/history.py,
families/loss_watch.py):

- POST /api/start trains the values in its body. It records them as last_run and remembers the
  LoRA name for the training folder, but leaves the saved training form alone.
- The start request's LORA_OUTPUT_DIR is used as it is (_plan) and made with its sample folder
  (_start_one). LoRA Royale numbers a folder's epochs only when it holds one run alone
  (lora_royale/scan.py scan_checkpoints), so each trial has a folder of its own.
- After running out of memory Fizgig may continue the run, or start a new record, about 15 seconds
  later, with the same or lighter settings. It then lists its tries in the record's "oom".
- Auto-recaption rewrites caption files in the training folder while a run trains.
"""

import json
import os
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .client import digest
from .face_scoring import Label
from .gpu_busy import Busy
from .jobs import Prompt, Seed
from .lifecycle_facts import COST_FREE, finished_like, minutes, start_cost, unknown_cost
from .recipe import RATE_TOLERANCE, figure
from .review_files import is_link
from .training_status import number

SEARCH = "search"
# Setting -> the fields of a LoRA file's record that may differ because of it. Only settings
# whose effect the file confirms can be searched.
SEARCHABLE = {
    "NETWORK_DIM": {"rank"},
    "NETWORK_ALPHA": {"alpha"},
    "LEARNING_RATE": {"learning_rate"},
    "ADAPTIVE_LR": {"adaptive_lr", "learning_rate"},
    "ADAPTIVE_LR_MIN": {"adaptive_lr", "learning_rate"},
    "ADAPTIVE_LR_MAX": {"adaptive_lr", "learning_rate"},
    "MAX_TRAIN_EPOCHS": {"epochs", "epoch", "steps", "max_steps"},
}
# Where blocks wait during training: upstream calls it memory only, with the same results. Its
# automatic choice can depend on the rank.
NO_EFFECT = frozenset({"memory.blocks_to_swap", "memory.send_only_swap"})
OUTPUT = "LORA_OUTPUT_DIR"
EPOCHS, RANK, ALPHA, SEED = "MAX_TRAIN_EPOCHS", "NETWORK_DIM", "NETWORK_ALPHA", "SEED"
MOST = {EPOCHS: 1000, RANK: 1024}  # a typing error must not become an endless run
MAX_TRIALS = 8
MAX_FAILURES = 2
# Seconds after its end in which a run is not judged yet. Fizgig lists no LoRA file written in the
# last 5 seconds, and may start a run that failed out of memory again after 15.
SETTLE = {"finished": 15, "failed": 60}
RENDERED = ("likeness_together", "likeness_alone", "bleed")  # full-quality tests
EPOCH_TESTS = ("triggered_likeness", "plain_likeness", "separation")  # compare_epochs
SKIPPED = "skipped by its role"

SearchHandle = Annotated[str, Field(pattern=r"^srch-[a-f0-9]{32}$")]


class Goal(BaseModel):
    """A score to improve, as compare_runs names it. subject: one person, else everyone."""

    model_config = ConfigDict(extra="forbid", strict=True)
    metric: Literal[RENDERED + EPOCH_TESTS]
    subject: Label | None = None


class Limit(Goal):
    """A score that may get worse than the baseline's by at most max_loss, in its own units."""

    max_loss: float = Field(ge=0, le=100, allow_inf_nan=False)


class Benchmark(BaseModel):
    """Every prompt with every seed."""

    model_config = ConfigDict(extra="forbid", strict=True)
    prompts: Annotated[list[Prompt], Field(min_length=1, max_length=8)]
    seeds: Annotated[list[Seed], Field(min_length=1, max_length=4)]


def output_parent(folder):
    """Where the folder that will hold a trial's own one really is."""
    return os.path.realpath(os.path.dirname(folder))


def check_unused(folder):
    """A trial's own output folder is new. Fizgig makes it when the run starts. Anything there
    only holds the trial back: nothing was sent, and it can be moved away."""
    try:
        unused = not is_link(folder) and not os.listdir(folder)
    except FileNotFoundError:
        return
    except OSError:
        unused = False
    if not unused:
        raise Busy(
            "A trial's own output folder is a link, cannot be read or already holds files. "
            "Move it away, then continue.",
            ["trial output folder"],
        )


def cells(benchmark):
    return {(p, s) for p in benchmark["prompts"] for s in benchmark["seeds"]}


# -- planning


def same_effect(launch, name):
    """A digest of what a launch would do, whatever its LoRA is called. With Adaptive LR the
    command still names the Learning Rate box, but the trainer starts between the two limits."""
    stages = [
        dict(s, cmd=without_rate(s["cmd"])) if s.get("name") == "Training" else s
        for s in launch["stages"]
    ]
    text = json.dumps([stages, launch.get("dataset_toml")], ensure_ascii=False)
    for own in (name, re.sub(r"[^A-Za-z0-9_.-]+", "_", name)):
        text = text.replace(own, "\0")
    return digest(text)


def without_rate(cmd):
    if "--adaptive_lr" not in cmd:
        return cmd
    return [
        x
        for flag, x in zip([None, *cmd], cmd, strict=False)
        if flag != "--learning_rate" and not str(x).startswith("--learning_rate=")
    ]


def trial_cost(rows, family, folder, values):
    """How long a trial may take, from finished runs only, or unknown."""
    exact = start_cost(rows, family, folder, values)
    if exact["state"] == "recorded":
        return exact
    epochs = figure(values.get(EPOCHS))
    runs = [
        (seconds, seconds / done)
        for row, seconds in finished_like(
            rows, family, folder, values, COST_FREE | set(SEARCHABLE)
        )
        if (done := figure(row["values"].get(EPOCHS))) and done > 0
    ]
    if not runs or not epochs:
        return unknown_cost(
            "No finished run on this folder differs only in the searched settings."
        )
    # A record does not separate loading from training. For a longer trial the truth lies
    # between a run that only loaded and one that only trained. Budgets use the upper end.
    return dict(
        state="estimated",
        runs=len(runs),
        minutes=[
            minutes(min(min(whole, pace * epochs) for whole, pace in runs)),
            minutes(max(pace for _, pace in runs) * epochs),
        ],
        basis="Finished runs on this folder that differ only in the searched settings. Their "
        "records do not separate one-time loading and caching from training. For a longer "
        "trial the upper end counts that loading for every epoch and the lower end only once; a "
        "shorter one can take longer than shown. Another rank can train at another pace.",
    )


def most_hours(cost):
    """The upper end of an estimate in hours, None when it is unknown."""
    return cost["minutes"][1] / 60 if cost["state"] != "unknown" else None


def hours_of(row, now):
    """Hours from a run's start to its end or now, pauses included. None: not recorded."""
    start, end = number(row.get("started_at")), number(row.get("ended_at"))
    if start is None:
        return None
    return max(0.0, (now if end is None else end) - start) / 3600


def over_budget(budget, used, now, deadline, cost):
    """Why no further trial may start, or None. used: GPU hours so far, None when unknown."""
    if now >= deadline:
        return "The wall-clock budget is used up."
    if used is None:
        return (
            "The GPU time used so far cannot be read, so the budget cannot be checked."
        )
    if used >= budget["gpu_hours"]:
        return "The GPU-hour budget is used up."
    needed = most_hours(cost)
    if needed is None:
        return None
    if used + needed > budget["gpu_hours"]:
        return "The next trial is estimated to exceed the GPU-hour budget."
    if now + needed * 3600 > deadline:
        return "The next trial is estimated to end after the wall-clock budget."
    return None


# -- one finished trial


def recipe_problems(will_run, seed, ran):
    """(differences, unconfirmed fields) of a LoRA file against its reviewed launch."""
    wrong, unconfirmed = [], []

    def compare(name, wanted, got, rate=False):
        wanted, got = figure(wanted), figure(got)
        if wanted is None or got is None:
            unconfirmed.append(name)
        elif abs(wanted - got) > (RATE_TOLERANCE * abs(wanted) if rate else 0):
            wrong.append(name)

    for name in ("rank", "alpha", "epochs"):
        compare(name, will_run.get(name), ran[name])
    compare("seed", seed, ran["seed"])
    wanted, got = will_run.get("adaptive_lr"), ran["adaptive_lr"]
    if got is None:
        unconfirmed.append("adaptive_lr")
    elif bool(wanted) != bool(got):
        wrong.append("adaptive_lr")
    elif wanted:
        for a, b in zip(wanted, got, strict=True):
            compare("adaptive_lr", a, b, rate=True)
    if not wanted:
        compare(
            "learning_rate", will_run.get("learning_rate"), ran["learning_rate"], True
        )
    if None not in (ran["epoch"], ran["epochs"]) and ran["epoch"] < ran["epochs"]:
        wrong.append("epoch")
    return list(dict.fromkeys(wrong)), list(dict.fromkeys(unconfirmed))


# -- comparing trials


def wanted_rows(goal, rows):
    return [
        r
        for r in rows
        if r["metric"] == goal["metric"]
        and goal.get("subject") in (None, r.get("subject"))
    ]


def gain(row):
    """The mean paired difference to the baseline, positive when the trial is better."""
    mean = row["difference"]["mean"]
    return mean if row["higher_is_better"] else -mean


def evidence_problems(found, changed, goals):
    """Why a comparison with the baseline is not matched evidence for these goals."""
    expected = NO_EFFECT.union(*(SEARCHABLE[k] for k in changed))
    problems = []
    if other := sorted(set(found["training_differences"]) - expected):
        problems.append(
            f"Something else differs in the training too: {', '.join(other)}."
        )
    if found["dataset"]["status"] == "different":
        problems.append("The training pictures or captions differ.")
    if found["test_differences"]:
        problems.append(
            f"The pictures were made or scored differently: {', '.join(found['test_differences'])}."
        )
    if left := {x["reason"] for x in found["unmatched"]} - {SKIPPED}:
        problems.append(f"Some pictures do not match: {', '.join(sorted(left))}.")
    for goal in goals:
        rows = wanted_rows(goal, found["metrics"])
        if not rows or any(
            not r.get("difference")
            or r["difference"].get("standard_deviation") is None
            or any(r["missing"].values())
            for r in rows
        ):
            problems.append(f"{goal['metric']} is not measured on every picture.")
    return list(dict.fromkeys(problems))


def standing(found, objectives, constraints):
    """(standing, broken limits) of one trial against the baseline on matched evidence."""
    broken = [
        dict(
            metric=limit["metric"],
            **({"subject": r["subject"]} if "subject" in r else {}),
            loss=round(-gain(r), 4),
            max_loss=limit["max_loss"],
        )
        for limit in constraints
        for r in wanted_rows(limit, found["metrics"])
        if -gain(r) > limit["max_loss"]
    ]
    favours = {
        r["favours"] for goal in objectives for r in wanted_rows(goal, found["metrics"])
    }
    if broken:
        return "breaks_a_limit", broken
    if {"current", "reference"} <= favours:
        return "trade_off", []
    if "current" in favours:
        return "supported", []
    return ("worse" if "reference" in favours else "no_clear_difference"), []


def beats(a, b):
    """1, -1 or 0 for each objective. Trials closer than the larger spread of their own
    differences to the baseline are not told apart."""
    signs = []
    for name in a:
        (x, xs), (y, ys) = a[name], b[name]
        if xs is None or ys is None:
            signs.append(0)
        else:
            signs.append(0 if abs(x - y) <= max(xs, ys) else 1 if x > y else -1)
    return signs


def best_supported(gains):
    """(trials no other supported trial beats, how they relate). gains: trial -> objective ->
    (mean gain, spread). One trial beats another when it leads somewhere and trails nowhere."""
    if len({frozenset(g) for g in gains.values()}) > 1:
        return [], "no_ranking"  # scores of other people
    signs = {(a, b): beats(gains[a], gains[b]) for a in gains for b in gains if a != b}
    best = [
        a
        for a in gains
        if not any(1 in signs[b, a] and -1 not in signs[b, a] for b in gains if b != a)
    ]
    if len(best) < 2:
        return best, "one_candidate" if best else "none"
    apart = any(any(signs[a, b]) for a in best for b in best if a != b)
    return best, "trade_off" if apart else "tie"
