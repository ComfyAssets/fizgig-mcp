"""Validate saved sweep rows before using them as matched evidence."""

import math
import re
from collections import defaultdict

from .client import Problem, digest
from .studio_compare import checkpoint_plan


def pair_issue(store, owner, plan, case, row):
    handle = row.get("pair")
    if not isinstance(handle, str) or not re.fullmatch(r"pair-[0-9a-f]{24}", handle):
        return "invalid_handle", []
    try:
        pair = store.get("pair", handle, optional=True)
    except (ValueError, Problem):
        return "unreadable_pair", []
    if not isinstance(pair, dict):
        return "missing_pair", []
    if pair.get("experiment_id") != owner:
        return "wrong_owner", []
    if pair.get("case") != case:
        return "case_mismatch", []
    settings = pair.get("settings")
    expected = {
        k: v for k, v in plan.items() if k not in ("cases", "block_ids", "variants")
    }
    expected["overrides"] = plan["variants"][case["variant"]]
    if settings != expected:
        return "settings_mismatch", []
    metrics = row.get("metrics")
    if not isinstance(metrics, dict) or metrics != pair.get("metrics"):
        return "metrics_mismatch", []
    for metric in ("like", "clip", "grid", "texture", "sat"):
        measurement = metrics.get(metric, {})
        if not isinstance(measurement, dict):
            return "invalid_metrics", []
        for field in ("baseline", "tweaked", "delta"):
            value = measurement.get(field)
            if value is not None and (
                type(value) not in (float, int) or not math.isfinite(value)
            ):
                return "invalid_metrics", []
    hashes = pair.get("sha256")
    if (
        not isinstance(hashes, list)
        or len(hashes) != 2
        or not all(
            isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes
        )
    ):
        return "invalid_snapshots", []
    if handle != "pair-" + digest(pair)[:24]:
        return "pair_digest_mismatch", []
    return None, hashes


def sweep_cases(record):
    plan = record["plan"]
    expected = {
        (label, seed, role): dict(
            variant=label, seed=seed, role=role, prompt=plan[role + "_prompt"]
        )
        for label in plan["variants"]
        for seed in plan["seeds"]
        for role in ("trigger", "class")
    }
    issues = []
    cases = plan.get("cases", list(expected.values()))
    if (
        not expected
        or len(expected) != 2 * len(plan["variants"]) * len(plan["seeds"])
        or not isinstance(cases, list)
        or len(cases) != len(expected)
        or any(case not in cases for case in expected.values())
    ):
        issues.append(dict(reason="invalid_plan_cases"))
    rows = record.get("pairs")
    if not isinstance(rows, list):
        issues.append(dict(reason="invalid_pairs"))
        rows = []
    complete = record["state"] == "complete"
    if complete and (
        record.get("completed") != len(expected) or record.get("total") != len(expected)
    ):
        issues.append(dict(reason="invalid_counts"))
    groups = defaultdict(list)
    for row in rows:
        if (
            isinstance(row, dict)
            and isinstance(row.get("variant"), str)
            and type(row.get("seed")) is int
            and isinstance(row.get("role"), str)
        ):
            key = row["variant"], row["seed"], row["role"]
            if key in expected:
                groups[key].append(row)
                continue
        issues.append(dict(reason="unexpected_case"))
    unique = []
    for key, case in expected.items():
        group = groups[key]
        if not group and not complete:
            continue
        if len(group) != 1:
            reason = "duplicate_case" if group else "missing_case"
        elif group[0].get("prompt") != case["prompt"]:
            reason = "case_mismatch"
        else:
            unique.append((case, group[0]))
            continue
        issues.append(dict(reason=reason, variant=key[0], seed=key[1], role=key[2]))
    return unique, issues


def audit_sweep(store, record, owner):
    unique, issues = sweep_cases(record)
    if record.get("experiment_id") != owner:
        issues.append(dict(reason="wrong_experiment"))
    clean, snapshots, panes = [], set(), {}
    baselines = {}
    for case, row in unique:
        reason, hashes = pair_issue(store, owner, record["plan"], case, row)
        if not reason:
            snapshots.update(hashes)
            control = case["seed"], case["role"]
            if baselines.setdefault(control, hashes[0]) != hashes[0]:
                reason = "baseline_mismatch"
        if reason:
            issues.append(
                dict(
                    reason=reason,
                    variant=case["variant"],
                    seed=case["seed"],
                    role=case["role"],
                )
            )
        else:
            clean.append(row)
            panes[row["pair"]] = hashes
    return (
        dict(record, experiment_id=owner, pairs=clean, evidence_issues=issues),
        store.damaged(snapshots),
        panes,
    )


def audit_trigger(store, record):
    """Verified rows of a trigger test by case, problems by scene, and each pair's snapshots.

    A bad row only withholds its own scene; the caller decides what the rest supports."""
    plan, owner = record["plan"], record["experiment_id"]
    keys = ("candidate", "scene", "seed", "role", "variant")
    expected = {tuple(case[k] for k in keys): case for case in plan["cases"]}
    rows, issues, hashes, baselines = {}, [], {}, {}
    for row in record["pairs"]:
        place = tuple(row.get(k) for k in keys)
        case = expected.get(place)
        reason, found = "unexpected_case", []
        if case and place not in rows:
            view = checkpoint_plan(plan, case["candidate"])
            reason, found = pair_issue(store, owner, view, case, row)
            if not reason and baselines.setdefault(place[:4], found[0]) != found[0]:
                reason = "baseline_mismatch"
        if reason:
            issues.append(
                dict(
                    reason=reason,
                    cell=place[:2],
                    **dict(zip(keys, place, strict=True)),
                )
            )
            continue
        rows[place] = row
        hashes[row["pair"]] = found
    return rows, issues, hashes
