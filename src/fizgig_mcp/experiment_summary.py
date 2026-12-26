"""Conservative outcomes for one checkpoint. Do not pool unlike measurements."""

import re

from .evaluation import exclusion
from .explain import explain
from .preview_quality import FULL_QUALITY


def studio_tests(scores, config=None):
    """Summarize matched seeds without exporting user prompts or block names."""
    tests = []
    max_loss = (config or {}).get("max_loss", 3)
    min_gain = (config or {}).get("min_gain", 0)
    for score in scores:
        label = score["variant"]
        if not re.fullmatch("[A-E]", label) or not any(score["overrides"].values()):
            continue
        reason = exclusion(score, True, max_loss)
        if None in (score["likeness_delta"], score["bleed_delta"]):
            continue
        roles = score["by_role"]
        plain = {x["seed"]: x["like_points"] for x in roles["class"]}
        gains = [
            round(x["like_points"] - plain[x["seed"]], 4) for x in roles["trigger"]
        ]
        if not reason and min(gains) <= 0:
            reason = "Separation did not improve on every seed"
        if not reason and min(gains) < min_gain:
            reason = "Below the planned minimum separation gain"
        tests.append(
            dict(
                variant=label,
                seeds=len(gains),
                max_loss=max_loss,
                min_gain=min_gain,
                worst_gain=min(gains),
                mean_gain=round(score["likeness_delta"] - score["bleed_delta"], 4),
                failure=reason,
            )
        )
    return tests


def summarize(obs, next_check, *, saved_only=False):
    """Report outcomes only on resolved visual reviews with usable measurements."""
    worked, failed, pending, gaps, signals = [], [], [], [], []
    excluded = []
    rows = obs["experiments"]
    profile = obs["profile"]
    if profile["status"] == "measured":
        signals.append(
            dict(
                source="profiler",
                finding="Full removal estimate only. Partial strengths need a matched test.",
                best_gain=profile["best_removal_separation_change"],
                groups=profile["measured_groups"],
                **explain("signal:profile"),
            )
        )
    elif profile["status"] == "saved":
        signals.append(
            dict(
                source="profiler",
                experiment_id=profile["experiment_id"],
                finding="Saved rendered profile. Current report parity was not checked.",
                groups=profile["groups"],
                **explain("signal:saved_profile"),
            )
        )
    else:
        gaps.append("No verified rendered profile in scope.")
    if not saved_only:
        calibration = obs["calibration"]["training_range"]
        if calibration:
            signals.append(
                dict(
                    source="training",
                    finding="In-sample reference distribution.",
                    median=calibration["median"],
                    scored=calibration["scored"],
                    unscored=calibration["unscored"],
                    **explain("signal:training", median=calibration["median"]),
                )
            )
        trend = obs["calibration"]["trend"]
        if trend:
            finding = "Run-wide triggered likeness change. Trigger control is a separate test."
            unsettled = trend.get("needs_full_quality_check", True)
            if unsettled:
                finding = f"{FULL_QUALITY} {finding}"
            signals.append(
                dict(
                    source="previews",
                    finding=finding,
                    **trend,
                    **explain("signal:previews", conclusive=not unsettled),
                )
            )
        if not obs["sample_prompts"]["matched_controls"]:
            gaps.append(
                "No matched trigger and plain text pair in the recorded previews."
            )
    for op, label in (("royale", "Royale"), ("sweep", "Studio")):
        if not any(r["operation"] == op for r in rows):
            gaps.append(f"No {label} comparison found for this checkpoint.")
    for row in rows:
        src = dict(experiment_id=row["experiment_id"], source=row["operation"])
        status = row["status"]
        if row.get("review"):
            src.update(
                review_source=row["review_source"],
                excluded_targets=len(row["review"]["exclude"]),
            )
        if status == "excluded":
            excluded.append(dict(**src, **explain("status:excluded")))
            continue
        if status != "reviewed":
            item = dict(**src, status=status)
            if status == "measured":
                item["status"] = "unreviewed"
                if row["operation"] == "royale":
                    item["raw_separation"] = row["raw_separation"]
                else:
                    item["raw_best_gain"] = row["best_mean_separation_change"]
                    item["raw_failures"] = [
                        {k: x[k] for k in ("variant", "failure", "max_loss")}
                        for x in row["raw_tests"]
                        if x["failure"]
                    ]
            if row.get("review"):
                item["unresolved"] = sum(
                    len(row["review"][k])
                    for k in ("unreviewed", "disputed", "uncertain")
                )
            if row.get("pending_flags", row.get("flagged_pairs")):
                item["flagged_pairs"] = row.get("pending_flags", row["flagged_pairs"])
            pending.append(dict(**item, **explain(f"status:{item['status']}")))
            continue
        if row["operation"] == "royale":
            src.update(
                reviewed_separation=row["reviewed_separation"],
                accepted_pairs=row["review"]["accept"],
            )
            for key, container, kind, description in (
                (
                    "positive_scenes",
                    worked,
                    "worked:royale",
                    "Triggered likeness exceeded plain likeness.",
                ),
                (
                    "negative_scenes",
                    failed,
                    "failed:royale_negative",
                    "Plain likeness exceeded triggered likeness.",
                ),
                (
                    "tied_scenes",
                    failed,
                    "failed:royale_tied",
                    "The trigger made no measured difference.",
                ),
            ):
                if row[key]:
                    container.append(
                        dict(
                            **src,
                            finding=description,
                            scenes=row[key],
                            epoch=row["epoch"],
                            **explain(kind),
                        )
                    )
        else:
            src["held_out"] = row["held_out"]
            if not row["studio_tests"]:
                pending.append(
                    dict(
                        **src,
                        status="diagnostic_only",
                        **explain("status:diagnostic_only"),
                    )
                )
            for test in row["studio_tests"]:
                if test["seeds"] < 2:
                    pending.append(
                        dict(
                            **src,
                            status="needs_second_seed",
                            variant=test["variant"],
                            **explain("status:needs_second_seed"),
                        )
                    )
                elif test["failure"]:
                    failed.append(
                        dict(**src, **test, **explain(f"sweep:{test['failure']}"))
                    )
                else:
                    worked.append(
                        dict(
                            **src,
                            **test,
                            finding="Bleed decreased and separation improved on every matched seed within the loss ceiling.",
                            **explain("worked:studio"),
                        )
                    )
    if not any(
        r.get("held_out")
        and r["status"] == "reviewed"
        and len(r.get("reviewed_seeds", [])) >= 2
        for r in rows
    ):
        gaps.append("No reviewed two-seed Studio holdout in the selected history.")
    verdict = (
        "mixed"
        if worked and failed
        else "positive_on_reviewed_tests"
        if worked
        else "no_reviewed_gain"
        if failed
        else "insufficient_evidence"
    )
    return dict(
        verdict=verdict,
        **explain(f"summary:{verdict}"),
        scope="saved_only" if saved_only else "current_gallery",
        worked=worked,
        failed=failed,
        unresolved=pending,
        excluded=excluded,
        untested=gaps,
        signals=signals,
        next_check=next_check,
    )
