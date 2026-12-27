"""Read-only, checkpoint-scoped observations. Never return source text or images."""

import hashlib
import json
import math
import re
from pathlib import Path

from .adaptive import confirmation_matches
from .analysis import normalize, removal, report_context, validate
from .caption_audit import advisor_summary
from .caption_policy import UNKNOWN as UNKNOWN_POLICY
from .catalog import report_path, sha, sidecar, stamp
from .client import Problem
from .evaluation import exclusion
from .experiment_summary import studio_tests, summarize
from .explain import explain
from .preview_quality import (
    FULL_QUALITY,
    needs_full_quality,
    preview_quality,
    unknown_quality,
)
from .review import StaleReview, recalled, stale
from .royale import reviewed_summary
from .studio import shared_embedder
from .suites import snapshots
from .training import (
    EXTENSIONS,
    cached_epochs,
    comparable_epochs,
    read_cache,
    sample_prompts,
    training_range,
    trigger_word,
)

UNAVAILABLE = (
    Problem,
    OSError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    OverflowError,
)


def caption_counts(folder, pattern):
    """Only inspect bounded, regular UTF-8 sidecars next to eligible images."""
    if (
        not folder.is_absolute()
        or folder.resolve() != folder
        or folder == Path(folder.anchor)
    ):
        return None
    counts = dict(
        images=0,
        missing=0,
        empty=0,
        unreadable=0,
        nonempty=0,
        with_trigger=0 if pattern else None,
    )
    unique = set()
    for image in folder.iterdir():
        if (
            image.suffix.lower() not in EXTENSIONS
            or image.stem.lower().endswith("-masklabel")
            or image.is_symlink()
            or not image.is_file()
        ):
            continue
        counts["images"] += 1
        if counts["images"] > 5000:
            return None
        caption = image.with_suffix(".txt")
        try:
            if caption.is_symlink():
                counts["unreadable"] += 1
                continue
            if not caption.exists():
                counts["missing"] += 1
                continue
            if not caption.is_file() or caption.stat().st_size > 65536:
                counts["unreadable"] += 1
                continue
            text = caption.read_text(encoding="utf-8-sig").strip()
        except (UnicodeError, OSError):
            counts["unreadable"] += 1
            continue
        if not text:
            counts["empty"] += 1
            continue
        counts["nonempty"] += 1
        unique.add(hashlib.sha256(" ".join(text.casefold().split()).encode()).digest())
        if pattern and pattern.search(text):
            counts["with_trigger"] += 1
    return dict(**counts, distinct_nonempty=len(unique))


def prompt_counts(prompts, pattern):
    triggered = set()
    plain = set()
    for text in prompts:
        if pattern and pattern.search(text):
            triggered.add(normalize(pattern.sub("", text)))
        else:
            plain.add(normalize(text))
    return dict(
        total=len(prompts),
        distinct=len({normalize(p) for p in prompts}),
        triggered=sum(bool(pattern.search(p)) for p in prompts) if pattern else None,
        distinct_scenes=len((triggered | plain) - {""}) if pattern else None,
        matched_controls=len((triggered & plain) - {""}) if pattern else None,
    )


def cache_summary(root, current, folder, refs):
    quality = preview_quality(current)
    result = dict(
        reference_count=len(refs),
        training_range=None,
        trend=None,
        preview_quality=quality,
    )
    if len(refs) != 3:
        return result
    try:
        data = read_cache(root, current, refs)
        if not data:
            return result
        result["training_range"] = training_range(data, folder)
        epochs = [e for e in cached_epochs(data, root, current) if e["epoch"] > 0]
        matched = comparable_epochs(epochs)
        result["excluded_epochs"] = len(epochs) - len(matched)
        if len(matched) >= 2:
            first, last = matched[0], matched[-1]
            result["trend"] = dict(
                first_epoch=first["epoch"],
                last_epoch=last["epoch"],
                epochs=len(matched),
                matched_cells=len(first["conditions"]),
                triggered_change=round(last["likeness"] - first["likeness"], 3),
                needs_full_quality_check=needs_full_quality(quality),
            )
    except UNAVAILABLE:
        pass
    return result


def profile_summary(w, path, family, trigger, *, digest_hex=None):
    report = report_path(w.api, path, family)
    profile = sidecar(report, path, family, digest_hex=digest_hex)
    if not profile:
        return dict(status="absent")
    context, parity = report_context(report, path, profile, digest_hex=digest_hex)
    gain = profile.get("gain") or {}
    result = dict(
        status="limited",
        kind=profile["profile_kind"],
        parity=parity["status"],
        groups=len(profile["groups"]),
    )
    if (
        profile["profile_kind"] != "rendered"
        or parity["status"] != "matched"
        or validate(context, gain, trigger)
    ):
        return result
    margins = []
    for g in profile["groups"]:
        like, plain = (removal(g, gain, k) for k in ("trigger", "class"))
        if None not in (like, plain) and math.isfinite(like - plain):
            margins.append(round(like - plain, 3))
    if margins:
        result.update(
            status="measured",
            measured_groups=len(margins),
            best_removal_separation_change=max(margins),
        )
    return result


def review_progress(result):
    targets = [
        t for t in result["visual_review"]["targets"] if t.get("scene") != "company"
    ]
    return {
        status: [t["pair"] for t in targets if t["status"] == status]
        for status in ("accept", "exclude", "uncertain", "disputed", "unreviewed")
    }


def reviewed_status(progress, score):
    if any(progress[k] for k in ("uncertain", "disputed", "unreviewed")):
        return "review_required"
    if not progress["accept"]:
        return "excluded"
    return "reviewed" if score is not None else "inconclusive"


def royale_observation(w, r, checkpoint, fingerprint, votes):
    p = r["plan"]
    batches = r["batches"]
    candidates = p["candidates"]
    epochs = [c["epoch"] for c in candidates]
    selected = [
        c
        for c in candidates
        if c["checkpoint"] == checkpoint and c["sha256"] == fingerprint
    ]
    if (
        len(selected) != 1
        or len(set(epochs)) != len(epochs)
        or not all(type(e) is int and e > 0 for e in epochs)
        or not 2 <= len(batches) <= 6
        or len(batches) % 2
        or not len(batches) == len(p["cases"]) == r["completed"] == r["total"]
        or not shared_embedder(batches)
    ):
        return dict(status="unverified")
    for case, batch in zip(p["cases"], batches, strict=True):
        if (
            not {"prompt", "seed", "role"} <= case.keys()
            or any(batch.get(k) != v for k, v in case.items())
            or [x["epoch"] for x in batch["images"]] != epochs
            or any(
                not re.fullmatch("[0-9a-f]{64}", x["sha256"])
                or (
                    x["points"] is not None
                    and (
                        type(x["points"]) not in (int, float)
                        or not -100 <= x["points"] <= 100
                    )
                )
                for x in batch["images"]
            )
        ):
            return dict(status="unverified")
    if w.store.damaged(snapshots(r)):
        return dict(status="damaged")
    result = reviewed_summary(r, 0, votes)
    epoch = selected[0]["epoch"]
    score = next(x for x in result["scores"] if x["epoch"] == epoch)
    flags = [
        s["pair"]
        for s in result["scenes"]
        if s["review_flags"] and s["scene"] != "company"
    ]
    details = {}
    included = None
    if votes:
        progress = review_progress(result)
        included = progress["accept"]
        reviewed = result["reviewed"]
        value = (
            next(x for x in reviewed["scores"] if x["epoch"] == epoch)["separation"]
            if reviewed
            else None
        )
        details = dict(
            review=progress,
            reviewed_separation=value,
            pending_flags=[i for i in flags if i not in included + progress["exclude"]],
        )
    deltas = [
        x["separation"]
        for s in result["scenes"]
        if s["scene"] != "company" and (included is None or s["pair"] in included)
        for x in s["scores"]
        if x["epoch"] == epoch and x["separation"] is not None
    ]
    return dict(
        status=reviewed_status(progress, value)
        if votes
        else (
            "review_required" if flags or score["separation"] is None else "measured"
        ),
        **details,
        epoch=epoch,
        flagged_pairs=flags,
        raw_separation=score["separation"],
        scene_reversal=bool(deltas and min(deltas) < 0 < max(deltas)),
        positive_scenes=sum(v > 0 for v in deltas),
        negative_scenes=sum(v < 0 for v in deltas),
        tied_scenes=sum(v == 0 for v in deltas),
    )


def studio_observation(w, r, fingerprint, votes):
    if r["plan"]["source_sha256"] != fingerprint:
        return dict(status="unverified")
    report = w._score_record(r, r["experiment_id"], None, votes, replay=True)
    if not report["ranking_available"]:
        return dict(status="unverified")

    def gains(scores):
        return [
            round(s["likeness_delta"] - s["bleed_delta"], 4)
            for s in scores
            if not exclusion(s, True) and any(s["overrides"].values())
        ]

    config = r["plan"].get("adaptive")
    if config and not confirmation_matches(w, r):
        return dict(status="confirmation_mismatch")
    raw = gains(report["scores"])
    result = dict(
        status="measured",
        variants=len(report["scores"]),
        raw_tests=studio_tests(report["scores"], config),
        seeds=len(r["plan"]["seeds"]),
        rankable_non_diagnostic=len(raw),
        best_mean_separation_change=max(raw, default=None),
    )
    if any(None in (s["likeness_delta"], s["bleed_delta"]) for s in report["scores"]):
        result["status"] = "review_required"
    if votes:
        progress = review_progress(report)
        reviewed = report["reviewed"]
        matched = reviewed["scores"] if reviewed else []
        valid = matched and all(
            None not in (s["likeness_delta"], s["bleed_delta"]) for s in matched
        )
        result.update(
            review=progress,
            reviewed_seeds=reviewed["seeds"] if reviewed else [],
            studio_tests=studio_tests(matched, config),
            held_out=bool(r["plan"].get("adaptive")),
            reviewed_best_mean_separation_change=max(gains(matched), default=None),
            status=reviewed_status(progress, True if valid else None),
        )
    return result


def observe(w, r, operation, checkpoint, fingerprint, votes):
    """One experiment's checkpoint-scoped observation, or nothing off-checkpoint."""
    if operation == "royale":
        return royale_observation(w, r, checkpoint, fingerprint, votes)
    if r["plan"].get("checkpoint") == checkpoint:  # a settings plan has none
        return studio_observation(w, r, fingerprint, votes)
    return {}


def same_stamps(saved, current):
    """Same references in any order. Stamps are compared exactly, as multisets."""

    def key(x):
        return json.dumps(x, sort_keys=True)

    return sorted(saved, key=key) == sorted(current, key=key)


def saved_refs_match(w, record):
    """Verify the original files without assuming they are still selected."""
    plan = record["plan"]
    refs = plan["references"]
    if len(refs) != 3 or len(set(refs)) != 3:
        return False
    paths = set()
    for key in refs:
        ref = w.store.get("ref", key)
        path = Path(ref["path"])
        if (
            ref.get("checkpoint") != plan["checkpoint"]
            or not path.is_absolute()
            or path.resolve() != path
            or not path.is_file()
            or stamp(path) != ref["stamp"]
        ):
            return False
        paths.add(path)
    return len(paths) == 3


def evidence(w, checkpoint, path, refs, overrides, controls=None, *, fingerprint=None):
    pending = dict(overrides or {})
    rows = []
    for operation in ("royale", "sweep"):
        page = w.list_experiments(checkpoint=checkpoint, operation=operation, limit=4)
        for item in page["experiments"]:
            key = item["experiment_id"]
            if not key:
                continue
            row = dict(experiment_id=key, operation=operation, status="unverified")
            rows.append(row)
            try:
                r = w.get_experiment(key)
                if r["experiment_id"] != key or r["state"] != "complete":
                    row.update(status="incomplete")
                    continue
                matched = (
                    saved_refs_match(w, r)
                    if refs is None
                    else len(refs) == 3
                    and same_stamps(w.reference_stamps(r), [stamp(p) for p in refs])
                )
                if not matched:
                    row.update(status="reference_mismatch")
                    continue
                fingerprint = fingerprint or sha(path)
                votes, memory = recalled(w.store, r, pending.get(key))
                row["review_source"] = memory["status"]
                try:
                    observed = observe(w, r, operation, checkpoint, fingerprint, votes)
                except StaleReview:
                    if memory["status"] != "saved":
                        raise
                    votes, memory = stale(memory)
                    row["review_source"] = memory["status"]
                    observed = observe(w, r, operation, checkpoint, fingerprint, votes)
                row.update(observed)
                if "review" in row:
                    pending.pop(key, None)
                if memory["status"] == "stale" and row["status"] == "measured":
                    row["status"] = "review_required"
                if (
                    controls is not None
                    and operation == "sweep"
                    and row["status"] in ("measured", "reviewed")
                ):
                    controls.add(w, r, row)
            except UNAVAILABLE:
                continue
    if pending:
        raise Problem(
            "Unknown, stale or invalid reviews. Use current targets from this checkpoint’s recent verified experiments."
        )
    return rows


def interpret(obs):
    """Explain contrasts without comparing absolute scores across experiments."""
    rows = obs["experiments"]
    findings = []

    def note(kind, text, sources, conclusive=True):
        findings.append(
            dict(
                finding=text,
                experiment_ids=[r["experiment_id"] for r in sources],
                **explain(f"finding:{kind}", conclusive=conclusive),
            )
        )

    trend = obs["calibration"]["trend"]
    negative = [
        r
        for r in rows
        if r.get("negative_scenes", 0) > 0 and r["status"] in ("measured", "reviewed")
    ]
    if negative and trend and trend["triggered_change"] > 0:
        text = "Triggered preview likeness rose across the run. In at least one usable Royale scene this checkpoint still scored higher without the trigger. The preview trend cannot establish reliable trigger control."
        if trend.get("needs_full_quality_check", True):
            note(
                "preview_rose_plain_higher",
                f"{FULL_QUALITY} {text}",
                negative,
                conclusive=False,
            )
            findings[-1]["status"] = "needs_full_quality_check"
        else:
            note("preview_rose_plain_higher", text, negative)
    elif negative:
        note(
            "plain_higher",
            "At least one usable Royale scene scored higher without the trigger. Verify the subject visually before interpreting this as leakage.",
            negative,
        )
    if obs["profile"]["status"] == "measured":
        sweeps = [
            r
            for r in rows
            if r["operation"] == "sweep" and r["status"] in ("measured", "reviewed")
        ]
        if sweeps:
            note(
                "profile_vs_studio",
                "Profiler estimates describe full block removal. Studio measures the tested settings directly. Neither identifies a training caption as the cause.",
                sweeps,
            )
    if not findings:
        note(
            "no_cause",
            "The available measurements do not isolate a training cause. Keep the training configuration unchanged pending a controlled check.",
            [],
        )
    return findings


def next_check(obs, *, saved_only=False):
    """Select one check. A signal alone cannot establish a training cause."""
    captions = obs["captions"]
    prompts = obs["sample_prompts"]
    rows = obs["experiments"]

    def check(kind, hypothesis, test, criterion, row=None):
        return dict(
            hypothesis=hypothesis,
            **explain(f"check:{kind}"),
            next_check=dict(
                test=test,
                criterion=criterion,
                experiment_ids=[row["experiment_id"]] if row else [],
                additional_renders=0,
            ),
        )

    for row in rows:
        if row.get("review_source") == "stale":
            return check(
                "stale_review",
                "The saved decisions no longer match the evidence.",
                "Refresh the evidence IDs and inspect the current images.",
                "Apply only decisions verified against the current targets.",
                row,
            )
        progress = row.get("review")
        if progress and row["status"] != "review_required":
            continue
        if progress and (progress["disputed"] or progress["uncertain"]):
            return check(
                "disputed_review",
                "Visual judgments are disputed or uncertain.",
                "Reconcile the disputed or uncertain targets in the review list.",
                "Keep unresolved targets out of the reviewed result.",
                row,
            )
        flags = row.get("pending_flags", row.get("flagged_pairs"))
        if flags:
            pairs = ", ".join(map(str, flags))
            label = "pair" if len(flags) == 1 else "pairs"
            return check(
                "flagged_pairs",
                "A crop or extra subject could distort the raw separation.",
                f"Inspect both Royale grids for {label} {pairs}. Recompute with only visually accepted pairs using get_epoch_results.",
                "If reviewed separation changes sign, the raw direction is unreliable. A flag alone does not justify exclusion.",
                row,
            )
        if progress:
            return check(
                "unreviewed_rest",
                "The remaining unreviewed images may change the conclusion.",
                "Inspect only the unreviewed targets in the review list.",
                "Compare the accepted evidence with the raw result after resolving those targets.",
                row,
            )
        if row["status"] == "review_required" or row.get("scene_reversal"):
            return check(
                "conflicting_scenes",
                "Framing or subject selection may account for inconsistent scores.",
                "Inspect both roles in the saved grids and review the flagged or conflicting pairs.",
                "If the sign still changes across usable scenes, the result remains scene-dependent.",
                row,
            )
    if saved_only:
        candidate = next((r for r in rows if r["status"] == "measured"), None)
        if candidate:
            return check(
                "raw_unreviewed",
                "Raw measurements may include unsuitable subjects.",
                "Inspect the unreviewed comparison grids for both roles.",
                "Only matched, usable subjects support a reviewed result.",
                candidate,
            )
        return check(
            "gallery_offline",
            "The current gallery may differ from the saved references.",
            "Repeat the advisor check with Fizgig connected.",
            "If the reference stamps differ, keep those comparisons separate.",
        )
    if captions and (
        captions["missing"] or captions["empty"] or captions["unreadable"]
    ):
        return check(
            "caption_files",
            "Some training images may lack usable sidecar captions.",
            "Check the run’s actual caption source and extension against the image inventory.",
            "If captions came from another source, the sidecar gaps do not establish missing labels.",
        )
    audit = obs.get("caption_audit", {})
    imported = audit.get("review_import", {}).get("status")
    if imported and imported != "verified":
        return check(
            "caption_review_unverified",
            "The requested caption review could not be verified.",
            "Check the local run mapping and refresh stale private verdicts.",
            "Use only verdicts bound to current images and captions.",
        )
    if imported and audit.get("conclusion") == "repeatable_issue":
        return check(
            "caption_issue",
            audit["finding"],
            audit["check"]["test"],
            audit["check"]["criterion"],
        )
    if obs["calibration"]["reference_count"] != 3:
        return check(
            "references",
            "Incomplete reference selection may explain missing identity scores.",
            "Inspect the existing Samples gallery selection.",
            "Check whether three distinct current training references are present.",
        )
    if (
        captions
        and captions["nonempty"]
        and captions["with_trigger"] != captions["nonempty"]
        and captions["with_trigger"] is not None
    ):
        return check(
            "trigger_coverage",
            "Trigger coverage may differ across training examples.",
            "Check whether preprocessing adds the trigger to captions that lack it.",
            "Consistent final trigger placement rules out this explanation.",
        )
    if not prompts["total"] or prompts["triggered"] is None:
        return check(
            "prompts_missing",
            "Run history may be missing the preview text or trigger.",
            "Compare the saved run history with the original preview configuration.",
            "Without both values, preview measurements cannot be assigned to trigger and control prompts.",
        )
    if not prompts["matched_controls"]:
        return check(
            "no_matched_prompts",
            "Scene differences may explain high scores on plain previews.",
            "Compare the existing preview prompts after removing only the trigger, then check their seeds.",
            "If the scene or seed differs, do not attribute the score difference to the trigger.",
        )
    measured = [r for r in rows if r["status"] == "measured"]
    if measured:
        row = measured[0]
        return check(
            "carryover",
            "A numeric gain may coincide with unwanted visual carryover.",
            "Compare the existing matched images for clothing, hairstyle and prompt adherence.",
            "Reject a gain that disappears on visually usable pairs or depends on an unintended subject.",
            row,
        )
    if not obs["calibration"]["trend"]:
        return check(
            "no_trend",
            "The saved preview scores may lack matched measurements.",
            "Check the Samples gallery for the same triggered prompt and seed at two epochs.",
            "If either measurement is missing, the change cannot be estimated.",
        )
    return check(
        "single_cell",
        "Preview trends may reflect a single prompt or seed.",
        "Inspect per-seed measurements in review_sample_prompts without advisor mode.",
        "Opposing trends across matched cells would contradict a consistent checkpoint effect.",
    )


def block_advice(w, checkpoint, *, digest_hex=None):
    """Checked block suggestions, or none without a readable profile."""
    try:
        return w._recommend_adjustments(checkpoint, digest_hex=digest_hex)["checks"]
    except UNAVAILABLE:
        return []


def advise(
    w,
    checkpoint,
    run,
    root,
    current,
    overrides=None,
    caption_reviews=False,
    controls=None,
):
    from .review_import import reviewed_audit

    path = w.resolve(checkpoint)
    folder = Path(current.get("image_folder") or "")
    values = current.get("values") or {}
    trigger = trigger_word(values.get("CAPTION_TRIGGER_WORD"))
    pattern = (
        re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
        if trigger
        else None
    )
    prompts = sample_prompts(values)
    try:
        captions = caption_counts(folder, pattern)
    except OSError:
        captions = None
    try:
        refs = w.gallery_paths(checkpoint)
    except UNAVAILABLE:
        refs = []
    fingerprint = sha(path)
    try:
        profile = profile_summary(
            w, path, current["family"], trigger, digest_hex=fingerprint
        )
    except UNAVAILABLE:
        profile = dict(status="unverified")
    observations = dict(
        captions=captions,
        caption_audit=reviewed_audit(run, folder, trigger, values)
        if caption_reviews
        else advisor_summary(folder, trigger, values),
        sample_prompts=prompt_counts(prompts, pattern),
        calibration=cache_summary(root, current, folder, refs),
        profile=profile,
        experiments=evidence(
            w, checkpoint, path, refs, overrides, controls, fingerprint=fingerprint
        ),
    )
    caveats = [
        "Current top-level .txt sidecars may differ from captions actually used during training.",
        "Preview files cannot verify historical checkpoint bytes. Training similarity is in-sample.",
        "Profiler removal, Studio changes and raw Royale separation use different controls. Do not pool them.",
    ]
    if not observations["sample_prompts"]["matched_controls"]:
        caveats.append(
            "No matched trigger and plain preview text was established. Scene differences can confound trigger effects."
        )
    if not captions or not captions["images"]:
        caveats.append("Caption coverage could not be established.")
    if not observations["calibration"]["training_range"]:
        caveats.append("No current matching training distribution was verified.")
    if profile["status"] == "limited":
        caveats.append(
            "The profile lacks verified multi-seed removal evidence with matched controls and report parity."
        )
    if profile["status"] == "measured":
        caveats.append("The profile does not identify its original scoring photos.")
    if not observations["calibration"]["trend"]:
        caveats.append("No comparable full-strength preview trend was verified.")
    if needs_full_quality(observations["calibration"]["preview_quality"]):
        caveats.append(observations["calibration"]["preview_quality"]["note"])
    if any(
        row["status"] not in ("measured", "reviewed")
        for row in observations["experiments"]
    ):
        caveats.append(
            "Unverified or flagged comparisons cannot support a training change."
        )
    action = next_check(observations)
    return dict(
        checkpoint=checkpoint,
        run=run,
        experiment_summary=summarize(observations, action["next_check"]),
        observations=observations,
        confounds=caveats,
        interpretation=interpret(observations),
        recommendation_checks=block_advice(w, checkpoint, digest_hex=fingerprint),
        training_change=None,
        **action,
    )


def saved_advisor(w, checkpoint, run, path, overrides, controls=None):
    """Use only local experiment records, source files and verified snapshots."""
    profile = dict(status="unavailable")
    for operation in ("thorough", "quick"):
        page = w.list_experiments(
            checkpoint=checkpoint, operation=operation, state="complete", limit=1
        )
        if not page["experiments"]:
            continue
        key = page["experiments"][0]["experiment_id"]
        try:
            r = w.get_experiment(key)
            p = r["plan"]
            if (
                r["experiment_id"] == key
                and p["checkpoint"] == checkpoint
                and p["source_sha256"] == sha(path)
                and r["profile"]["profile_kind"] == "rendered"
                and saved_refs_match(w, r)
            ):
                profile = dict(
                    status="saved",
                    experiment_id=key,
                    groups=len(r["profile"]["groups"]),
                )
                break
        except UNAVAILABLE:
            continue
    obs = dict(
        captions=None,
        caption_audit=dict(
            status="unknown", visual_accuracy="unknown", policy=dict(UNKNOWN_POLICY)
        ),
        sample_prompts=None,
        calibration=dict(
            trend=None, training_range=None, preview_quality=unknown_quality()
        ),
        profile=profile,
        experiments=evidence(w, checkpoint, path, None, overrides, controls),
    )
    action = next_check(obs, saved_only=True)
    return dict(
        checkpoint=checkpoint,
        run=run,
        observations=obs,
        experiment_summary=summarize(obs, action["next_check"], saved_only=True),
        confounds=[
            "Local snapshots only. Current gallery selection, caption coverage, preview trends and report parity are unknown.",
            "Each comparison uses its own saved references. Do not pool scores across experiments.",
        ],
        interpretation=interpret(obs),
        training_change=None,
        **action,
    )
