"""Compare a strength sweep on one checkpoint with a matched sweep on another.

Pure functions over two stored sweep records, so the matching rules are testable
without a Fizgig. Within-checkpoint deltas come first; the difference between
checkpoints is reported only for matched variant and seed cells. Nothing here
contacts Fizgig or launches work: an inconclusive comparison gets a text proposal.
"""

from .client import digest
from .evaluation import average, exclusion, variant_score
from .evaluation import face_model as embedder
from .evidence import sweep_cases
from .explain import explain
from .replay import fingerprint

DIAGNOSTIC = "Diagnostic, not an unloaded base model."
SIDES = ("current", "reference")

# Fields that must agree for likeness numbers from two sweeps to be comparable.
# None of them is legitimately None in a sweep, so None means unknown.
SETTINGS = (
    ("family", "Model families"),
    ("model_choices", "Model choices"),
    ("render_settings", "Render settings"),
    ("sampler", "Samplers"),
    ("fast", "Fast mode"),
    ("turbo", "Turbo"),
    ("baseline", "Baselines"),
)


def normalized(changes):
    """Block strengths as floats; + 0.0 folds -0.0 into 0.0."""
    return {k: float(v) + 0.0 for k, v in changes.items()}


def describe(changes):
    """Name a variant by its changes, never by its label."""
    if not changes:
        return "no changes"
    values = sorted(set(normalized(changes).values()))
    n = len(changes)
    blocks = f"{n} block" + ("s" if n != 1 else "")
    if len(values) == 1:
        return f"{values[0]:g} on {blocks}"
    return f"{values[0]:g}–{values[-1]:g} on {blocks}"


def change_key(changes):
    return digest(normalized(changes))


def is_diagnostic(changes):
    return bool(changes) and all(v == 0 for v in changes.values())


def refusals(side, record, damaged):
    reasons = []
    if record["plan"].get("operation") != "sweep":
        reasons.append(f"The {side} experiment is not a sweep.")
    if record["state"] != "complete":
        reasons.append(f"The {side} sweep is {record['state']}, not complete.")
    issues = record.get("evidence_issues")
    if issues is None and not reasons:
        _, issues = sweep_cases(record)
    for issue in issues or []:
        reasons.append(
            f"The {side} sweep failed evidence validation ({issue['reason']})."
        )
    if damaged:
        reasons.append(
            f"The {side} sweep has {damaged} missing or corrupt snapshot(s)."
        )
    return reasons


def same_checkpoint(a, b):
    return a["checkpoint"] == b["checkpoint"] or (
        a.get("source_sha256") is not None
        and a.get("source_sha256") == b.get("source_sha256")
    )


def valid_stamp(stamp):
    return (
        isinstance(stamp, list | tuple)
        and len(stamp) > 0
        and all(isinstance(v, int) and not isinstance(v, bool) for v in stamp)
    )


def side_mismatches(side, record):
    """Problems with one sweep's own record; that side must be re-run."""
    p = record["plan"]
    found = []
    if not embedder(record):
        found.append(f"Unknown or mixed face models in the {side} sweep")
    training = p.get("training_references")
    if training is None:
        found.append(
            f"Training references of the {side} sweep unknown in a legacy record"
        )
    elif not training:
        found.append(
            f"The {side} sweep is not scored on its run's three training photos"
        )
    for key, name in SETTINGS:
        if p.get(key) is None:
            found.append(f"{name} of the {side} sweep unknown in a legacy record")
    labels = [label for label, c in p["variants"].items() if not c]
    if labels:
        found.append(
            f"The {side} sweep has variant(s) {', '.join(labels)} with no changes"
        )
    keys = [change_key(c) for c in p["variants"].values()]
    if len(set(keys)) != len(keys):
        found.append(f"The {side} sweep has variants with identical changes")
    return found


def photo_mismatches(a, b, photos):
    """Compare training photo stamps when both sides claim the training policy."""
    if photos is None or not (
        a.get("training_references") and b.get("training_references")
    ):
        return [], []
    if callable(photos):
        photos = photos()
    stale = [
        side
        for side, found in zip(SIDES, photos, strict=True)
        if len(found) != 3 or not all(map(valid_stamp, found))
    ]
    if stale:
        return [
            f"Training photos of the {side} sweep unverifiable" for side in stale
        ], stale
    if sorted(map(tuple, photos[0])) != sorted(map(tuple, photos[1])):
        return ["Training reference photos differ between the runs"], []
    return [], []


def shared_mismatches(a, b, current, reference):
    """Differences between the sweeps that make likeness differences meaningless."""
    found = []
    for role in ("trigger", "class"):
        if a[role + "_prompt"] != b[role + "_prompt"]:
            found.append(f"{role.title()} prompts differ")
    if sorted(a["seeds"]) != sorted(b["seeds"]):
        found.append("Seeds differ")
    if (a["width"], a["height"]) != (b["width"], b["height"]):
        found.append("Image sizes differ")
    for key, name in SETTINGS:
        if None not in (a.get(key), b.get(key)) and a[key] != b[key]:
            found.append(f"{name} differ")
    left, right = embedder(current), embedder(reference)
    if left and right and left != right:
        found.append("Different face models")
    return found


def match_variants(a, b):
    """Pair variants by their changes, independent of label and order.

    Duplicates are reported as blocking by side_mismatches; here the first
    label with a given change set wins, so nothing is silently overwritten."""
    theirs, ours = {}, {}
    for label, c in b["variants"].items():
        theirs.setdefault(change_key(c), label)
    for label, c in a["variants"].items():
        ours.setdefault(change_key(c), label)
    matched = [
        (label, theirs[change_key(c)], c)
        for label, c in a["variants"].items()
        if change_key(c) in theirs
    ]
    missing = [
        f"Variant {label} ({describe(c)}) missing in reference"
        for label, c in a["variants"].items()
        if change_key(c) not in theirs
    ] + [
        f"Reference variant {label} ({describe(c)}) missing in current"
        for label, c in b["variants"].items()
        if change_key(c) not in ours
    ]
    return matched, missing


def ranking_available(record):
    """rank_variants' gate for a complete, undamaged sweep, when no store is at
    hand to infer a legacy record's training policy (Evaluation.ranking_available)."""
    return bool(record["plan"].get("training_references")) and bool(embedder(record))


def per_seed(record, label, changes, available):
    """Within-checkpoint deltas for one variant, by seed, and rank_variants'
    exclusion reason at its default likeness-loss ceiling. Missing stays null."""
    p = record["plan"]
    rows = [x for x in record["pairs"] if x["variant"] == label]
    s = variant_score(label, changes, rows, p["seeds"])
    by_seed = {}
    for seed in p["seeds"]:
        like = next(
            (x["like_points"] for x in s["by_role"]["trigger"] if x["seed"] == seed),
            None,
        )
        plain = next(
            (x["like_points"] for x in s["by_role"]["class"] if x["seed"] == seed),
            None,
        )
        by_seed[seed] = dict(
            likeness=like,
            plain=plain,
            separation=None if None in (like, plain) else round(like - plain, 4),
        )
    return by_seed, exclusion(s, available)


def summarize(cells):
    return {
        k: average([c[k] for c in cells.values()]) if cells else None
        for k in ("likeness", "plain", "separation")
    }


def difference(ours, theirs):
    return {
        k: None if None in (ours[k], theirs[k]) else round(ours[k] - theirs[k], 4)
        for k in ("likeness", "plain", "separation")
    }


def variant_rows(current, reference, matched, available):
    seeds = sorted(set(current["plan"]["seeds"]) & set(reference["plan"]["seeds"]))
    within, between, missing = [], [], []
    for label, ref_label, changes in matched:
        ours, ours_excluded = per_seed(current, label, changes, available[0])
        theirs, theirs_excluded = per_seed(reference, ref_label, changes, available[1])
        head = dict(
            variant=label, reference_variant=ref_label, changes=describe(changes)
        )
        if is_diagnostic(changes):
            head["note"] = DIAGNOSTIC
        within.append(
            dict(
                **head,
                current=dict(
                    by_seed=ours, mean=summarize(ours), excluded=ours_excluded
                ),
                reference=dict(
                    by_seed=theirs, mean=summarize(theirs), excluded=theirs_excluded
                ),
            )
        )
        cells = {seed: difference(ours[seed], theirs[seed]) for seed in seeds}
        for seed in seeds:
            for side, data in (("current", ours), ("reference", theirs)):
                gaps = [k for k in ("likeness", "plain") if data[seed][k] is None]
                if gaps:
                    missing.append(
                        f"Variant {label} seed {seed}: no {' or '.join(gaps)} score in {side}"
                    )
        between.append(dict(**head, by_seed=cells, mean=summarize(cells)))
    return within, between, missing


def proposal(current, reference, rerun):
    """A text-only matched plan. rerun names the side(s) whose sweep must run again."""
    a, b = current["plan"], reference["plan"]
    # The healthy side is the template; re-running current copies the reference.
    source, name = (b, "reference") if rerun == ["current"] else (a, "current")
    variants = "; ".join(describe(c) for c in source["variants"].values())
    if rerun == ["current"]:
        target = f"Re-run the current sweep: preview sweep_blocks on checkpoint {a['checkpoint']}"
        match = "the reference sweep's"
    elif rerun == ["reference"]:
        target = f"Re-run the reference sweep: preview sweep_blocks on checkpoint {b['checkpoint']}"
        match = "the current sweep's"
    else:
        target = (
            "Re-run both sweeps: preview sweep_blocks on checkpoints "
            f"{a['checkpoint']} and {b['checkpoint']}"
        )
        match = "each other's"
    return (
        f"{target} with the {name} sweep's trigger and class prompts (fingerprints "
        f"{fingerprint(source['trigger_prompt'])['sha256']} and "
        f"{fingerprint(source['class_prompt'])['sha256']}), seeds "
        f"{sorted(source['seeds'])}, {source['width']}x{source['height']}, the "
        "run's three training photos and the same "
        f"variants ({variants}). Check that the previews' model_choices and "
        f"render_settings equal {match} before running. Nothing was launched."
    )


def compare_sweeps(
    current,
    reference,
    damaged_current=0,
    damaged_reference=0,
    photos=None,
    available=None,
):
    """Return the cross_checkpoint block for two stored sweep records.

    photos, when given, holds each side's training reference stamps, or is a
    callable returning them; it is called only after neither side is refused.
    available, when given, is each side's rank_variants gate from
    Evaluation.ranking_available; without it a legacy record counts as unverified.
    Reference handles differ per checkpoint by design; the photo files should not."""
    reasons = refusals("current", current, damaged_current) + refusals(
        "reference", reference, damaged_reference
    )
    if not reasons and same_checkpoint(current["plan"], reference["plan"]):
        reasons.append("Both sweeps use the same checkpoint.")
    if reasons:
        return dict(
            reference_experiment=reference.get("experiment_id"),
            verdict="refused",
            **explain("cross:refused"),
            refused=list(dict.fromkeys(reasons)),
            evidence_issues={
                side: r["evidence_issues"]
                for side, r in zip(SIDES, (current, reference), strict=True)
                if r.get("evidence_issues")
            },
        )
    a, b = current["plan"], reference["plan"]
    blocking, rerun = [], []
    for side, record in zip(SIDES, (current, reference), strict=True):
        found = side_mismatches(side, record)
        blocking += found
        if found:
            rerun.append(side)
    found, stale = photo_mismatches(a, b, photos)
    blocking += found
    rerun = [side for side in SIDES if side in rerun or side in stale]
    shared = shared_mismatches(a, b, current, reference)
    blocking += shared
    matched, named = match_variants(a, b)
    if not matched:
        blocking.append("No variant matches by block IDs and strengths")
    if shared or not matched or not rerun:
        rerun = [side for side in SIDES if side in rerun or side == "reference"]
    if available is None:
        available = (ranking_available(current), ranking_available(reference))
    within, between, missing = variant_rows(current, reference, matched, available)
    verdict = "inconclusive" if blocking else "comparable"
    result = dict(
        reference_experiment=reference.get("experiment_id"),
        reference_checkpoint=b["checkpoint"],
        verdict=verdict,
        **explain(f"cross:{verdict}"),
        mismatches=blocking + named,
        prompts={
            role: fingerprint(a[role + "_prompt"]) for role in ("trigger", "class")
        },
        seeds=sorted(set(a["seeds"]) & set(b["seeds"])),
        within_checkpoint=within,
        between_checkpoints=between if not blocking else [],
        missing_scores=missing,
        units="Within: tweaked minus original on that checkpoint, in likeness points; "
        "excluded is rank_variants' reason at its default likeness-loss ceiling, or null. "
        "Between: current minus reference for the same variant and seed. "
        "Separation is likeness minus plain. Missing scores stay null and withhold the mean.",
    )
    if blocking:
        result["proposal"] = proposal(current, reference, rerun)
    return result
