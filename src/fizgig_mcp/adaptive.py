"""One held-out Studio comparison per development sweep, never a launch loop."""

import json
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .client import Problem, Uncertain, digest
from .evidence import audit_sweep
from .history import filters
from .jobs import check
from .store import StorageError
from .studio import shared_embedder
from .suites import trigger_for

SEEDS = [36109, 53731]
SCENE = "a person facing the camera in a teal sweater at a pottery workshop, eye-level portrait in soft daylight"
RENDERS = 2 * 2 * len(SEEDS)
CONTROLS = (
    "checkpoint",
    "source_sha256",
    "family",
    "render_settings",
    "model_choices",
    "sampler",
    "fast",
    "turbo",
    "baseline",
    "width",
    "height",
    "references",
)


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    remaining_renders: int = Field(ge=0, le=10000)
    total_seconds: int = Field(ge=0, le=86400)
    elapsed_seconds: int = Field(ge=0, le=86400)
    seconds_per_render: int = Field(
        ge=1, le=3600, description="Estimate including amortized load and scoring time."
    )
    remaining_storage_mb: int = Field(ge=0, le=1048576)
    min_gain: float = Field(default=1, gt=0, le=100, allow_inf_nan=False)


FollowUp = Budget | Literal["assess"]


def costs(plan, budget):
    needed = RENDERS * plan["width"] * plan["height"] * 4
    seconds = RENDERS * budget.seconds_per_render
    remaining = max(0, budget.total_seconds - budget.elapsed_seconds)
    return dict(
        **budget.model_dump(),
        estimated_seconds=seconds,
        remaining_seconds=remaining,
        estimated_bytes=needed,
        renders=RENDERS,
        renders_after_previewed_run=budget.remaining_renders - RENDERS,
        fits=budget.remaining_renders >= RENDERS
        and remaining >= seconds
        and budget.remaining_storage_mb * 1024**2 >= needed,
    )


def choose(report, maximum_loss, minimum_gain):
    """Require usable matched controls and a meaningful gain on each seed."""
    if report["state"] != "complete":
        return None, "incomplete_or_ambiguous"
    if not report["ranking_available"]:
        return None, "unverified_evidence"
    if any(None in (s["likeness_delta"], s["bleed_delta"]) for s in report["scores"]):
        return None, "missing_measurements"
    targets = report["visual_review"]["targets"]
    if not targets or not all(t["included"] for t in targets):
        if any(t["status"] == "exclude" for t in targets):
            return None, "visual_exclusion"
        return None, "visual_review_required"
    if len(report["reviewed"]["seeds"]) < 2:
        return None, "insufficient_seeds"
    candidates = []
    for s in report["reviewed"]["scores"]:
        if not s["overrides"] or all(v == 0 for v in s["overrides"].values()):
            continue
        roles = s["by_role"]
        plain = {x["seed"]: x["like_points"] for x in roles["class"]}
        gains = [
            round(x["like_points"] - plain[x["seed"]], 4) for x in roles["trigger"]
        ]
        if (
            max(plain.values()) >= 0
            or min(gains) < minimum_gain
            or any(x["like_points"] < -maximum_loss for x in roles["trigger"])
        ):
            continue
        candidates.append(
            dict(
                variant=s["variant"],
                overrides=s["overrides"],
                worst_gain=min(gains),
                mean_gain=round(s["likeness_delta"] - s["bleed_delta"], 4),
            )
        )
    if not candidates:
        return None, "keep_original"
    candidates.sort(key=lambda c: (c["worst_gain"], c["mean_gain"]), reverse=True)
    if len(candidates) > 1 and all(
        candidates[0][k] == candidates[1][k] for k in ("worst_gain", "mean_gain")
    ):
        return None, "ambiguous_tie"
    return candidates[0], None


def model(record):
    return shared_embedder([row["metrics"] for row in record["pairs"]])


def same_controls(a, b):
    return all(a.get(k) is not None and a[k] == b.get(k) for k in CONTROLS)


def previous(store, checkpoint):
    """Look for any use of the reserved controls, including interrupted submissions."""
    where, params = filters(None, checkpoint, None, None)
    where += """ AND EXISTS (
        SELECT 1 FROM json_each(e.body,'$.plan.cases') c
        WHERE CASE WHEN c.type='object' THEN
        json_extract(c.value,'$.seed') IN (?,?)
        OR instr(lower(json_extract(c.value,'$.prompt')),?) > 0 END
    )"""
    rows, _, _ = store.experiments(where, [*params, *SEEDS, SCENE.lower()], None, 1)
    if rows:
        return rows[0][2]


def check_window(plan, remaining=RENDERS):
    if config := plan.get("adaptive"):
        check(
            time.time() + remaining * config["seconds_per_render"]
            <= config["deadline"],
            "Adaptive time budget exhausted. Keep verified results.",
        )


def validate_preview(w, plan):
    """Called at preview and again under the existing worker lock before submission."""
    config = plan["adaptive"]
    parent = w.sweep_record(config["parent"])
    check(
        plan["training_references"]
        and digest(parent) == config["parent_digest"]
        and same_controls(parent["plan"], plan),
        "Parent or render controls changed.",
    )
    check(
        w.score_experiment(config["parent"])["ranking_available"],
        "Parent evidence unavailable.",
    )
    check(
        not previous(w.store, plan["checkpoint"]),
        "Reserved controls already used. Inspect history.",
    )
    check_window(plan)


class InvalidDecision(Problem):
    """A missing, foreign or malformed decision pointer or row. Storage errors stay distinct."""


def stored(store, key):
    """Parse one row, or None when absent. Any unreadable body is invalid."""
    found = store.raw(key)
    if found is None:
        return None
    try:
        return dict(value=json.loads(found[0]))
    except (TypeError, ValueError, RecursionError):
        raise InvalidDecision("Invalid decision record.") from None


def save_decision(store, decision):
    entry = dict(decision, recorded_unix=int(time.time()))
    key = store.handle("decision", entry)
    store.put("latest-" + entry["experiment_id"][4:], dict(decision_id=key))
    return dict(entry, decision_id=key)


def load_decision(store, experiment_id, key):
    invalid = InvalidDecision("Invalid decision record.")
    if not isinstance(key, str) or not key.startswith("decision-"):
        raise invalid
    found = stored(store, key)
    entry = found and found["value"]
    if not (
        isinstance(entry, dict)
        and entry.get("experiment_id") == experiment_id
        and "decision-" + digest(entry)[:24] == key
    ):
        raise invalid
    return dict(entry, decision_id=key)


def last_decision(store, experiment_id):
    """None when no decision was saved. A present but malformed pointer is invalid."""
    found = stored(store, "latest-" + experiment_id[4:])
    if found is None:
        return None
    link = found["value"]
    if not isinstance(link, dict) or not isinstance(link.get("decision_id"), str):
        raise InvalidDecision("Invalid decision record.")
    return load_decision(store, experiment_id, link["decision_id"])


def recover_decision(store, experiment_id):
    """For plain reads: a broken record never hides the raw ranking.
    Submission keeps the strict last_decision check. Storage errors propagate."""
    try:
        return last_decision(store, experiment_id)
    except InvalidDecision:
        return dict(status="invalid")


def confirmation_matches(w, record):
    plan = record["plan"]
    config = plan["adaptive"]
    try:
        parent = w.sweep_record(config["parent"])
        decision = load_decision(
            w.store, config["parent"], record["development_decision"]
        )
        audited, damaged, _ = audit_sweep(w.store, parent, config["parent"])
        return (
            decision.get("action") == "preview"
            and digest(parent) == config["parent_digest"] == decision["evidence_digest"]
            and decision["plan_id"].replace("plan-", "exp-", 1)
            == record["experiment_id"]
            and decision["candidate"]["overrides"] == config["overrides"]
            and decision["max_likeness_loss"] == config["max_loss"]
            and decision["min_gain"] == config["min_gain"]
            and same_controls(parent["plan"], plan)
            and model(parent) == model(record)
            and w.ranking_available(audited, damaged)
            and plan["variants"] == {"A": config["overrides"]}
            and plan["seeds"] == SEEDS
            and digest(plan["cases"]) == config["cases_digest"]
        )
    except StorageError:
        # An unreadable store says nothing about the match; never record a mismatch.
        raise
    except (Problem, AttributeError, KeyError, TypeError, ValueError):
        return False


def follow_up(w, record, report, request, loss):
    plan = record["plan"]
    exp = report["experiment_id"]
    config = plan.get("adaptive")
    assessing = request == "assess"
    check(
        assessing == bool(config),
        "Use a budget on development sweeps and assess on their held-out sweeps.",
    )
    budget = None if assessing else Budget.model_validate(request)
    gain = config["min_gain"] if assessing else budget.min_gain
    loss = config["max_loss"] if assessing else loss
    result = dict(
        experiment_id=exp,
        parent_experiment=config["parent"] if assessing else exp,
        objective="Increase triggered minus plain similarity on each seed while reducing plain similarity.",
        min_gain=gain,
        max_likeness_loss=loss,
        stage="confirmation" if assessing else "development",
        evidence_digest=digest(record),
        review_digest=digest(report["visual_review"]["visual_reviews"]),
    )

    def stop(reason):
        return save_decision(w.store, dict(result, action="stop", reason=reason))

    try:
        return evaluate(w, record, report, result, stop, budget)
    except Exception:
        # Never leave an earlier preview submittable after a failed re-evaluation.
        stop("preview_failed")
        raise


def evaluate(w, record, report, result, stop, budget):
    started = time.time()
    plan = record["plan"]
    exp, loss, gain = (
        result[k] for k in ("experiment_id", "max_likeness_loss", "min_gain")
    )
    assessing = budget is None
    if not assessing:
        result["budget"] = costs(plan, budget)
        if not result["budget"]["fits"]:
            return stop("budget_exhausted")
    candidate, reason = choose(report, loss, gain)
    if reason:
        return stop(reason)
    result["candidate"] = candidate
    if (
        not plan.get("training_references")
        or not isinstance(plan.get("references"), list)
        or not all(isinstance(key, str) for key in plan["references"])
        or len(plan["references"]) != 3
        or len(set(plan["references"])) != 3
        or any(plan.get(k) is None for k in CONTROLS)
        or any(x["metrics"].get("reference_count") != 3 for x in record["pairs"])
    ):
        return stop("missing_controls")
    if assessing:
        if not confirmation_matches(w, record):
            return stop("confirmation_mismatch")
        result["development_decision"] = record["development_decision"]
        return stop("confirmed_on_holdout")
    prior = previous(w.store, plan["checkpoint"])
    if prior:
        result["prior_experiment"] = prior
        return stop("reserved_controls_already_used")
    proposal = dict(
        hypothesis="The selected block change reduces bleed without exceeding the likeness ceiling on a fresh scene.",
        information_gain="Test whether separation gains persist outside the development prompts on two new matched seeds.",
        warning="Preview only. An in-flight render may overrun the time estimate. Inspect both grids before assessment.",
    )
    try:
        trigger = trigger_for(w.api, w.resolve(plan["checkpoint"]), {})
        if (
            trigger.casefold() in SCENE.casefold()
            or trigger.casefold() not in plan["trigger_prompt"].casefold()
            or trigger.casefold() in plan["class_prompt"].casefold()
        ):
            return stop("trigger_mismatch")
        prompts = {"trigger": f"{trigger}, {SCENE}", "class": SCENE}
        cases = [
            dict(seed=seed, variant="A", role=role, prompt=prompt)
            for seed in SEEDS
            for role, prompt in prompts.items()
        ]
        follow = dict(
            parent=exp,
            parent_digest=digest(record),
            cases_digest=digest(cases),
            overrides=candidate["overrides"],
            max_loss=loss,
            min_gain=gain,
            deadline=started + result["budget"]["remaining_seconds"],
            seconds_per_render=budget.seconds_per_render,
        )
        args = dict(
            operation="sweep",
            checkpoint=plan["checkpoint"],
            references=plan["references"],
            width=plan["width"],
            height=plan["height"],
            seeds=SEEDS,
            variants={"A": candidate["overrides"]},
            trigger_prompt=prompts["trigger"],
            class_prompt=SCENE,
            cases=cases,
            adaptive=follow,
        )
        preview = w.preview(args)
    except StorageError:
        raise
    except Problem as exc:
        # Persist a fixed reason only. The message is returned, never stored.
        reason = (
            "upstream_uncertain" if isinstance(exc, Uncertain) else "preview_failed"
        )
        return dict(stop(reason), detail=str(exc))
    if preview["busy"]:
        return stop("worker_busy")
    # A new dict: stop() closes over result, which must never carry preview fields.
    preview_decision = dict(
        result,
        **proposal,
        action="preview",
        plan_id=preview["plan_id"],
        expires_unix=min(
            preview["expires_unix"],
            int(follow["deadline"] - result["budget"]["estimated_seconds"]),
        ),
        deadline_unix=follow["deadline"],
        stop_conditions=[
            "time or storage limit",
            "worker contention",
            "changed controls or evidence",
            "ambiguous submission",
            "unsuitable visual evidence",
            "insufficient per-seed gain or excessive likeness loss",
        ],
        enabled=preview["enabled"],
        upstream_warning=preview.get("upstream_warning"),
        effects=preview["effects"],
        seeds=SEEDS,
        scene=SCENE,
        checkpoint=plan["checkpoint"],
        width=plan["width"],
        height=plan["height"],
    )
    return save_decision(w.store, preview_decision)
