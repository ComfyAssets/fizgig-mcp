"""get_stopping_advice: continue, evaluate, pause or stop a training, or not enough evidence.

judge() is pure, so the rules are testable without Fizgig. They are plain rules, not statistics:

* The training loss alone can ask for a pause or a stop only when it breaks (not a number, or far
  above its own best). A flat loss asks for an evaluation, because likeness can still improve.
* Fizgig has no loss on held-out pictures. The nearest is a saved epoch comparison: new prompts
  and seeds with and without the trigger word.
* Training previews never lead further than an evaluation: with the Turbo LoRA they understate
  likeness and can show bleed that full quality does not (preview_quality.py).
* Budgets are the person's own limits, so reaching one is a stop whatever the curves say.

Nothing here pauses, stops or starts a run.
"""

import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import takewhile
from pathlib import Path
from statistics import mean, stdev
from typing import Annotated, Literal

from pydantic import Field

from .analysis import normalize
from .catalog import Handle
from .client import Problem
from .dataset_drift import changed_during, dataset_drift, shown_drift
from .explain import explain
from .findings import finding, proposal
from .preview_quality import preview_quality
from .training import cached_epochs, comparable_epochs, read_cache
from .training_status import (
    DIVERGING,
    diverging_epochs,
    epoch_means,
    is_active,
    number,
    slot_record,
    untied_logs,
)

# A change of the mean below this many of its standard errors is scatter.
NOISE_LIMIT = 2
SMALL_DROP = 0.01  # a smaller share of the loss than this is no change
SCORE_DROP = 3.0  # points: averages of a few pictures move this much by themselves
MIN_SCENES = 2  # different prompts, not seeds of one
ENDED = "The run has ended, so there is nothing to pause or stop."


@dataclass(frozen=True)
class Limits:
    min_epochs: int = 10
    patience: int = 5
    min_scored_epochs: int = 3
    max_epochs: int | None = None
    max_hours: float | None = None

    @property
    def needed(self):
        """Two windows of patience are compared, so both must exist."""
        return max(self.min_epochs, 2 * self.patience)


# -- reading the curves


def loss_trend(means, patience):
    """The last patience epoch means against the patience before them. A change smaller than
    their own scatter, or than SMALL_DROP of the loss, is flat."""
    if len(means) < 2 * patience:
        return dict(direction=None, change=None, noise=None)
    before = [v for _, v in means[-2 * patience : -patience]]
    last = [v for _, v in means[-patience:]]
    try:
        change = mean(last) - mean(before)
        noise = math.hypot(stdev(before), stdev(last)) / math.sqrt(patience)
    except OverflowError:
        return dict(direction=None, change=None, noise=None)
    if not (math.isfinite(change) and math.isfinite(noise)):
        return dict(direction=None, change=None, noise=None)
    limit = max(NOISE_LIMIT * noise, SMALL_DROP * abs(mean(before)))
    direction = (
        "flat" if abs(change) <= limit else "falling" if change < 0 else "rising"
    )
    return dict(
        direction=direction, change=round(change, 6), noise=round(noise, 6)
    )  # fmt: skip


def broken_epochs(means):
    """How many of the latest epochs in a row are DIVERGING times the best one before them."""
    high = set(diverging_epochs(means))
    return len(list(takewhile(lambda m: m[0] in high, reversed(means))))


def nan_streak(nonfinite, means):
    """How many of the latest epochs in a row have a loss that is not a number."""
    last_good = max((e for e, _ in means), default=0)
    return sum(e > last_good for e in nonfinite)


def score_trend(series, minimum):
    """Best against latest epoch of a score where higher is better."""
    if len(series) < minimum:
        return None
    best = max(series, key=lambda p: (p[1], p[0]))
    last = series[-1]
    drop = best[1] - last[1]
    rise = last[1] - series[0][1]
    direction = (
        "declining"
        if drop >= SCORE_DROP
        else "rising"
        if rise >= SCORE_DROP
        else "flat"
    )
    return dict(
        direction=direction,
        best_epoch=best[0],
        last_epoch=last[0],
        drop=round(drop, 3),
    )


def epochs_lower(scene, best):
    """How many epochs the latest scores in a row span that are clearly below epoch best's."""
    top = dict(scene)[best]
    low = list(takewhile(lambda p: top - p[1] >= SCORE_DROP, reversed(scene)))
    return low[0][0] - low[-1][0] if low else 0


def scene_votes(scenes, best, last):
    """(scenes that lost, scenes that gained) from the best to the latest epoch."""
    changes = [dict(s)[last] - dict(s)[best] for s in scenes]
    return sum(c <= -SCORE_DROP for c in changes), sum(c >= SCORE_DROP for c in changes)


# -- the rules


class Judge:
    def __init__(self, ev, limits):
        self.ev, self.limits = ev, limits
        self.means = ev["means"]
        self.epoch = max([e for e, _ in self.means] + ev["nonfinite"], default=0)
        self.trend = loss_trend(self.means, limits.patience)
        self.found, self.missing = [], []
        self.votes = []  # (advice, signal) in order of precedence
        self.changed = ev["dataset"] == "changed"

    def note(self, signal, count, unit, against=(), vote=None, **strength):
        self.found.append(
            dict(
                signal=signal,
                strength=strength,
                evidence=dict(count=count, unit=unit),
                against=[a for a in against if a],
            )
        )
        if vote:
            self.votes.append((vote, signal))

    def broken(self):
        if self.ev["nonfinite_now"]:
            self.note(
                "loss_not_finite_now",
                1,
                "unfinished epochs",
                ["The epoch is not finished, so it counts for no other rule."],
                vote="evaluate",
            )
        nonfinite = self.ev["nonfinite"]
        if not nonfinite:
            return
        streak = nan_streak(nonfinite, self.means)
        self.note(
            "loss_not_finite",
            len(nonfinite),
            "epochs",
            ["Later epochs have a normal loss again."] if not streak else [],
            vote="stop" if streak >= 2 else "pause" if streak else None,
            latest_in_a_row=streak,
        )

    def budget(self):
        limits, hours = self.limits, self.ev["hours"]
        over = {}
        if limits.max_epochs and not self.epoch:
            self.missing.append(
                "Epoch budget: no finished epoch is recorded, so it was not used."
            )
        if limits.max_epochs and self.epoch >= limits.max_epochs:
            over["epochs"] = self.epoch
        if limits.max_hours and hours is None:
            self.missing.append(
                "Training time: a resumed, paused or undated run does not record how long it "
                "really trained, so the time budget was not used."
            )
        elif limits.max_hours and hours >= limits.max_hours:
            over["hours"] = round(hours, 2)
        if over:
            falling = self.trend["direction"] == "falling"
            self.note(
                "budget_reached",
                len(over),
                "limits",
                ["The loss is still falling, so more epochs may still help."]
                if falling
                else [],
                vote="stop",
                **over,
            )

    def divergence(self):
        """Votes only with enough epochs; the finding is listed either way."""
        count = broken_epochs(self.means)
        if not count:
            return
        enough = len(self.means) >= self.limits.needed
        spike = count == 1
        lasting = count >= self.limits.patience and not self.changed
        self.note(
            "loss_spike" if spike else "loss_diverging",
            count,
            "epochs",
            [
                "One epoch can jump by chance." if spike else None,
                "The pictures or captions changed during the run, which can also raise the "
                "loss."
                if self.changed
                else None,
            ],
            vote=None if spike or not enough else "stop" if lasting else "pause",
            times_the_best=DIVERGING,
        )

    def scores(self):
        minimum = self.limits.min_scored_epochs
        previews = score_trend(self.ev["previews"], minimum)
        if previews is None:
            self.missing.append(
                f"Training previews: {len(self.ev['previews'])} of at least {minimum} epochs "
                "have a comparable likeness score."
            )
        comparison = self.ev["comparison"]
        trend = comparison and score_trend(comparison["series"], minimum)
        if not trend:
            have = len(comparison["series"]) if comparison else 0
            self.missing.append(
                f"A saved epoch comparison: {have} of at least {minimum} scored epochs."
            )
        if trend:
            self.compared(trend, comparison["scenes"], previews)
        if previews and previews["direction"] == "declining":
            self.note(
                "previews_declining",
                len(self.ev["previews"]),
                "epochs",
                [
                    "Previews are quick pictures of a few training prompts and can look worse "
                    "than the LoRA is."
                ],
                vote="evaluate",
                **previews,
            )

    def compared(self, trend, scenes, previews):
        limits = self.limits
        lost, gained = scene_votes(scenes, trend["best_epoch"], trend["last_epoch"])
        opposite = {"rising", "declining"}
        against_previews = (
            previews and {previews["direction"], trend["direction"]} == opposite
        )
        if (lost and gained) or against_previews:
            self.note(
                "scores_conflict",
                len(scenes),
                "scenes",
                vote="evaluate",
                scenes_lower=lost,
                scenes_higher=gained,
                previews=previews["direction"] if previews else None,
                comparison=trend["direction"],
            )
            return
        if trend["direction"] != "declining":
            return
        # Spanning patience epochs takes at least two lower scores in a row.
        lasted = min(epochs_lower(s, trend["best_epoch"]) for s in scenes)
        lasting = lasted >= limits.patience
        current = self.epoch - trend["last_epoch"] < limits.patience
        broad = len(scenes) >= MIN_SCENES and lost == len(scenes)
        enough = len(self.means) >= limits.needed
        vote = "evaluate"
        if lasting and current and broad and enough:
            falling = self.trend["direction"] == "falling"
            vote = "pause" if falling or self.changed else "stop"
        self.note(
            "comparison_declining",
            len(scenes),
            "scenes",
            [
                "The saved comparison does not say whether it used the speed-up add-on, and a "
                "score does not judge how a picture looks.",
                None
                if lasting
                else "The lower scores have not lasted long enough to rule out scatter.",
                None if current else "The run has trained on since that comparison.",
                None if broad else "Not every scene got worse, or there is only one.",
            ],
            vote=vote,
            scenes_lower=lost,
            epochs_lower_in_every_scene=lasted,
            **trend,
        )

    def curve(self):
        have, needed = len(self.means), self.limits.needed
        if have < needed:
            self.missing.append(
                f"Loss by epoch: {have} of at least {needed} finished epochs."
            )
            return
        direction = self.trend["direction"]
        self.note(
            f"loss_{direction}",
            2 * self.limits.patience,
            "epochs",
            [
                "The training loss says little about likeness: pictures can still get better "
                "while it is flat."
                if direction == "flat"
                else "A falling training loss can also mean that the pictures are being "
                "memorised."
                if direction == "falling"
                else "A small rise can come from a changed learning rate."
            ],
            vote="continue" if direction == "falling" else "evaluate",
            change=self.trend["change"],
            noise=self.trend["noise"],
        )
        if self.ev["trainer_plateau"] and direction != "falling":
            self.note("trainer_plateau", 1, "reports", vote="evaluate")

    def result(self):
        self.broken()
        self.budget()
        self.divergence()
        self.scores()
        self.curve()
        if self.changed:
            self.note(
                "dataset_changed",
                1,
                "checks",
                ["A corrected caption or picture can be an improvement."],
            )
        # Every rule votes. A conflict between scores outranks what those scores say alone.
        rank = ("budget_reached", "loss_not_finite", "loss_diverging", "scores_conflict",
                "comparison_declining", "previews_declining", "loss_not_finite_now")  # fmt: skip
        votes = sorted(
            self.votes, key=lambda v: rank.index(v[1]) if v[1] in rank else len(rank)
        )
        advice, signal = votes[0] if votes else ("insufficient_evidence", None)
        if advice in ("pause", "stop", "continue") and not self.ev["active"]:
            advice = "evaluate"
        return dict(
            advice=advice,
            decided_by=signal,
            findings=self.found,
            missing=self.missing,
        )


def judge(ev, limits):
    """{advice, decided_by, findings, missing} for one run's evidence:
    active, means [[epoch, loss]] and nonfinite [epoch] of finished epochs, nonfinite_now, previews [[epoch, points]], comparison
    {series, scenes} or None, hours or None, dataset (changed during the run, unchanged or
    unknown) and trainer_plateau."""
    return Judge(ev, limits).result()


class StoppingAdvice:
    """Workbench mixin: advice on when to stop a training (read-only)."""

    def get_stopping_advice(
        self,
        run: Handle | Literal["live"] = "live",
        min_epochs: Annotated[int, Field(ge=3, le=1000)] = 10,
        patience: Annotated[int, Field(ge=2, le=100)] = 5,
        min_scored_epochs: Annotated[int, Field(ge=2, le=50)] = 3,
        max_epochs: Annotated[int, Field(ge=1, le=100000)] | None = None,
        max_hours: Annotated[float, Field(gt=0, le=10000, allow_inf_nan=False)]
        | None = None,
    ):
        """Advice for one training run (a run handle, default the live one): continue, evaluate, pause, stop or insufficient_evidence. Advice only: it never pauses, stops or starts anything, and a person decides. It weighs the loss by epoch, saved epoch comparisons (compare_epochs), training previews and whether the dataset changed during the run. min_epochs and patience (epochs compared with as many before them, and how long a decline must last) set the least evidence; min_scored_epochs the same for likeness scores; max_epochs and max_hours are an optional budget, and reaching it advises stop. A flat loss or falling previews only lead to evaluate, because previews with the Turbo LoRA understate likeness. Each finding has a stable finding_id, signal, strength, evidence count and what speaks against it. missing lists what is unknown. An ended run is only ever told to evaluate."""
        limits = Limits(min_epochs, patience, min_scored_epochs, max_epochs, max_hours)
        runs = self.api("runs")["runs"]
        record, live = self.signal_record(run, runs=runs)
        if not record:
            return self.advice_reply(
                None, live, judge(no_evidence(), limits), limits, {}, None
            )
        key = self.run_handle(record)
        status = self.run_status()
        live_now = slot_record(status, runs) is record and is_active(status)
        active = live_now or record.get("result") == "paused"
        extra = []
        means, nonfinite, now = self.own_loss(
            record, runs, extra, live_status=status if live_now else None
        )
        images, _ = self.loss_rows(record, runs)
        drift = self.run_drift(record, images)
        previews, quality = self.preview_series(key, record)
        comparison = self.comparison_series(key)
        ev = dict(
            active=active,
            means=means,
            nonfinite=nonfinite,
            nonfinite_now=now,
            previews=previews,
            comparison=comparison,
            hours=trained_hours(record),
            dataset="changed" if changed_during(drift) else drift["status"],
            trainer_plateau="plateau" in self.logged_events(record, runs),
        )
        out = judge(ev, limits)
        out["missing"] = extra + out["missing"]
        used = dict(
            loss=dict(
                epochs=len(ev["means"]),
                last_epoch=ev["means"][-1][0] if ev["means"] else None,
                **loss_trend(ev["means"], patience),
            ),
            previews=dict(epochs=[e for e, _ in previews], preview_quality=quality),
            comparison=dict(
                experiment_id=comparison["experiment_id"],
                pairs=comparison["pairs"],
                epochs=[e for e, _ in comparison["series"]],
                scenes=len(comparison["scenes"]),
            )
            if comparison
            else None,
            hours=None if ev["hours"] is None else round(ev["hours"], 2),
        )
        return self.advice_reply(key, active, out, limits, used, shown_drift(drift))

    @staticmethod
    def advice_reply(run, live, out, limits, used, drift):
        findings = [
            finding(
                "training",
                f["signal"],
                dict(scope="run", run=run),
                count=f["evidence"]["count"],
                unit=f["evidence"]["unit"],
                strength=f["strength"],
                against=f["against"],
                proposal=proposal("none"),
            )
            for f in out["findings"]
        ]
        return dict(
            run=run,
            live=live,
            advice=out["advice"],
            decided_by=out["decided_by"],
            **explain(f"advice:{out['advice']}"),
            state_note=None if live or run is None else ENDED,
            findings=findings,
            missing=out["missing"],
            evidence=used,
            dataset_drift=drift,
            thresholds=dict(
                asdict(limits),
                epochs_needed=limits.needed,
                diverging_times_best=DIVERGING,
                score_drop_points=SCORE_DROP,
            ),
            acted=False,
        )

    def own_loss(self, record, runs, extra, *, live_status=None):
        """(means and non-finite epochs of finished epochs, whether the epoch now in progress has
        no finite loss); nothing when the log may be another run's."""
        if why := untied_logs(record, runs)["step"]:
            extra.append(why)
            return [], [], False
        # Read before the log, so an epoch that ends in between still counts as unfinished.
        now = live_status
        if now is None and record.get("result") in ("running", "unknown"):
            status = self.run_status()
            if slot_record(status, runs) is record and is_active(status):
                now = status
        means, nonfinite = epoch_means(self.api("runs/loss", id=record["id"]))
        if now is None or now.get("state") == "paused":
            return means, nonfinite, False
        going = number((now.get("progress") or {}).get("epoch"))
        if going is None:
            going = max([e for e, _ in means] + nonfinite, default=0)
        return (
            [m for m in means if m[0] < going],
            [e for e in nonfinite if e < going],
            any(e >= going for e in nonfinite),
        )

    def logged_events(self, record, runs):
        from .training_log import log_events

        return log_events(record, runs).get("events") or {}

    def run_drift(self, record, images):
        try:
            _, folder = self.dataset(self.run_handle(record))
        except Problem as e:
            return dict(status="unknown", reason=str(e))
        return dataset_drift(folder, record, images)

    def preview_series(self, run, record):
        """([[epoch, points]] on the same prompts and seeds, the previews' quality block)."""
        quality = preview_quality(record)
        try:
            items = self.list_checkpoints(run=run)["items"]
            refs = self.gallery_paths(items[0]["checkpoint"]) if items else []
            root = self.root(run, None)[0]
            data = read_cache(root, record, refs) if len(refs) == 3 else None
            if data:
                data["scores"] = this_runs(data.get("scores"), root / "sample", record)
            rows = cached_epochs(data, root, record) if data else []
        except (Problem, OSError, ValueError, TypeError, KeyError, AttributeError):
            rows = []
        series = [
            [r["epoch"], r["likeness"]]
            for r in comparable_epochs(rows)
            if r["epoch"] > 0
        ]
        return series, quality

    def comparison_series(self, run):
        """The newest intact epoch comparison of this run with every score present."""
        listed = self.list_experiments(
            run=run, operation="royale", state="complete", limit=5
        )
        for item in listed["experiments"]:
            try:
                record = self.get_experiment(item["experiment_id"])
                result, votes, _ = self.replayed(record)
                if result["damaged_snapshots"]:
                    continue
                series, scenes, pairs = usable_scores(record, result, votes)
            except (Problem, ValueError, TypeError, KeyError, IndexError):
                continue
            whole = [v for part in (series, *scenes) for _, v in part]
            if scenes and None not in whole:
                return dict(
                    experiment_id=item["experiment_id"],
                    pairs=pairs,
                    series=sorted(series),
                    scenes=[sorted(s) for s in scenes],
                )
        return None


def usable_scores(record, result, votes):
    """(aggregate series, one series per different prompt, pair numbers) of the pairs that
    get_epoch_results counts: those a person accepted, else every single-person pair."""
    chosen = result
    if votes:
        chosen = result["reviewed"] or dict(pairs=[], scores=[])
    single = [s for s in result["scenes"] if s["scene"] != "company"]
    if votes:
        single = [s for s in single if s["pair"] in chosen["pairs"]]
    cases = record["plan"]["cases"]
    prompts = defaultdict(list)
    for scene in single:
        first = 2 * (scene["pair"] - 1)
        words = tuple(normalize(c["prompt"]) for c in cases[first : first + 2])
        prompts[words].append({s["epoch"]: s["separation"] for s in scene["scores"]})
    scenes = [
        [
            [e, None if None in (v := [s[e] for s in seeds]) else mean(v)]
            for e in seeds[0]
        ]
        for seeds in prompts.values()
    ]
    series = [[s["epoch"], s["separation"]] for s in chosen["scores"]]
    return series, scenes, [s["pair"] for s in single]


def this_runs(scores, folder, record):
    """The preview scores whose picture was made after the run started: an earlier run with the
    same name leaves its previews in the same folder."""
    started = number(record.get("started_at"))
    if started is None:
        return {}
    kept = {}
    for name, score in (scores or {}).items():
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or name in ("", ".", "..")
        ):
            continue
        p = folder / name
        try:
            if not p.is_symlink() and p.is_file() and p.stat().st_mtime >= started:
                kept[name] = score
        except OSError:
            continue
    return kept


def no_evidence():
    return dict(
        active=False,
        means=[],
        nonfinite=[],
        nonfinite_now=False,
        previews=[],
        comparison=None,
        hours=None,
        dataset="unknown",
        trainer_plateau=False,
    )


def trained_hours(record):
    """Hours from start to end or now; None for a run that was paused or resumed in between."""
    started = number(record.get("started_at"))
    if started is None or record.get("resumed_at") or record.get("result") == "paused":
        return None
    ended = number(record.get("ended_at")) or time.time()
    return max(0.0, ended - started) / 3600
