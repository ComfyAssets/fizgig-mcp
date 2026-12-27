"""Pass rules of the trigger test. Pure functions over verified scores and image verdicts."""

import math
from statistics import mean
from typing import Literal

Stage = Literal["early", "late"]

MARGIN = 5  # points around a bleed limit that two seeds cannot settle
LIFT_LIMIT = 10  # points the LoRA may add to a prompt without the trigger
SEPARATION = {"early": 25, "late": 40}
FOLLOW_SHARE = 7 / 8
MIN_JUDGED = 6
VARIETY_WARNING = 0.10  # proposal, not calibrated: warns and never gates


def separation_limit(stage):
    return SEPARATION[stage]


def criteria(stage, purpose):
    """The rules one candidate is judged by, saved with the plan and the result."""
    return dict(
        stage=stage,
        purpose=purpose,
        plain_lift_max=LIFT_LIMIT,
        separation_min=separation_limit(stage),
        margin=MARGIN,
        likeness="every seed at or above the training photos' p25"
        if purpose == "accept"
        else "reported, not judged before acceptance",
        follow_share=FOLLOW_SHARE,
        min_judged_images=MIN_JUDGED,
        overfitting_gates=stage == "late" or purpose == "accept",
        variety_warning=VARIETY_WARNING,
        judged_by="person" if purpose == "accept" else "person or AI",
    )


def judge(values, limit, *, above, margin):
    """Every seed must clear the limit. Inside the margin nothing is settled."""
    gaps = [
        None
        if v is None or not math.isfinite(v)
        else (v - limit if above else limit - v)
        for v in values
    ]
    known = [g for g in gaps if g is not None]
    if any(g < -margin for g in known):
        return "fail"
    if not gaps or None in gaps:
        return "unavailable"
    return (
        "pass"
        if all((g >= 0 if margin == 0 else g > margin) for g in known)
        else "inconclusive"
    )


def following(rows):
    """Prompt following over flexibility images. An image counts only if the base follows too."""
    usable = [r for r in rows if r["base"] == "follows"]
    pending = [r for r in rows if "unreviewed" in (r["verdict"], r["base"])]
    count = {
        v: sum(r["verdict"] == v for r in usable)
        for v in ("follows", "misses", "unclear")
    }
    required = math.ceil(FOLLOW_SHARE * len(usable))
    scenes = {}
    for r in usable:
        scenes.setdefault(r["scene"], []).append(r["verdict"])
    failed = sorted(s for s, v in scenes.items() if len(v) > 1 and set(v) == {"misses"})
    enough = len(usable) >= MIN_JUDGED
    if pending or not rows:
        status = "not_judged"
    elif enough and (failed or count["misses"] > len(usable) - required):
        status = "fail"
    elif enough and count["follows"] >= required:
        status = "pass"
    else:
        status = "inconclusive"
    return dict(
        status=status,
        judged=len(usable),
        required=required,
        left_out=len(rows) - len(usable) - sum(r["base"] == "unreviewed" for r in rows),
        failed_scenes=failed,
        **count,
    )


def overall(gates, missing=()):
    """(verdict, gates still open). One failed gate fails; anything missing rules out a pass."""
    unsettled = sorted(k for k, v in gates.items() if v not in ("pass", "fail"))
    if "fail" in gates.values():
        return "fail", unsettled
    settled = gates and not unsettled and not missing
    return ("pass" if settled else "inconclusive"), unsettled


def epochs_ordered(candidates):
    """Earlier and later mean something only between two numbered epochs of one run."""
    runs = {c["run"] for c in candidates}
    epochs = [c["epoch"] for c in candidates]
    return (
        len(runs) == 1
        and None not in (*runs, *epochs)
        and len(set(epochs)) == len(epochs)
    )


def within_spread(a, b):
    """Is every same-scene, same-seed difference inside that scene's seed-to-seed spread?

    Scenes differ in likeness by themselves, so they are never pooled."""

    def spread(row, scene):
        values = [v for (s, _), v in row.items() if s == scene]
        return max(values) - min(values)

    return a.keys() == b.keys() and all(
        round(abs(a[spot] - b[spot]), 3)
        <= round(max(spread(a, spot[0]), spread(b, spot[0])), 3)
        for spot in a
    )


def choose_epoch(rows, *, comparable, ordered):
    """Highest mean likeness among candidates that do not fail.

    Each row's likeness is {(scene, seed): points}. If two epochs of one run (ordered) are too
    close to separate, the earlier one wins. Other candidates have no such rule."""
    none = dict(candidate=None, epoch=None, provisional=True)
    if not comparable:
        return dict(
            none, reason="References or face models differ, so likeness cannot rank."
        )

    def scored(row):
        return bool(row["likeness"]) and None not in row["likeness"].values()

    open_rows = [r for r in rows if r["verdict"] != "fail" and scored(r)]
    if not open_rows:
        return dict(none, reason="No scored candidate is left after the failed ones.")
    best = max(open_rows, key=lambda r: mean(r["likeness"].values()))
    close = [r for r in open_rows if within_spread(r["likeness"], best["likeness"])]
    chosen = min(close, key=lambda r: r["epoch"]) if ordered else best
    tied = len(close) > 1 and not ordered
    unsettled = any(
        not r["complete"] or (r["verdict"] != "fail" and not scored(r))
        for r in rows
        if r is not chosen
    )
    reason = (
        "Highest mean triggered likeness, but within seed-to-seed spread, so the two are not separated."
        if tied
        else "Highest mean triggered likeness among candidates that did not fail."
        if chosen is best
        else "Likeness is within seed-to-seed spread, so the earlier epoch carries less overfitting risk."
    )
    if unsettled:
        reason += " The other checkpoint is unfinished or has no complete scores."
    return dict(
        candidate=chosen["candidate"],
        epoch=chosen["epoch"],
        provisional=chosen["verdict"] != "pass" or tied or unsettled,
        reason=reason,
    )
