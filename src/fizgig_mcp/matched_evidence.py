"""Two LoRAs on matched evidence: what differs between them, and scores of the same cells only.

Pure functions, so the rules are testable without Fizgig, ComfyUI or face models. A side is
{training, dataset, render, evaluation, cells}. A cell is one prompt with one seed:
{key, prompt, label, seed, role, state, metrics, flags}, where key is (prompt digest, seed) and
metrics maps (metric, subject or None) to a score or None. None always means unknown, never equal.
Differences are described, never explained: a cause cannot be read from two finished runs.
"""

import math
from collections import Counter
from statistics import mean, median, stdev

from .explain import explain

SIDES = ("current", "reference")
RATE_TOLERANCE = 1e-4
ROUNDED = frozenset({"learning_rate"})  # older files keep six digits of it
NOT_SET, NOT_USED = "not set", "not used"
# The only fields whose text is repeated: short words from Fizgig, ComfyUI or this MCP.
SAFE_TEXT = frozenset(
    "network optimizer base_precision family face_model suite comfyui_version "
    "comfyui_commit comfyui_changes resolution".split()
)
MAX_UNMATCHED = 50
MIN_PAIRS = 2  # one pair has no spread and says nothing about direction
# metric -> whether a higher score is wanted
METRICS = {
    "likeness_together": True,
    "likeness_alone": True,
    "bleed": False,
    "triggered_likeness": True,
    "plain_likeness": False,
    "separation": True,
}
# Compared, and reported as different without either side's value.
PRIVATE = frozenset(
    {
        "trigger_words",
        "isolation_triggers",
        "base_model",
        "negative",
        "workflow",
        "model_settings",
        "scoring_photos",
    }
)
# Scores measured another way cannot be subtracted.
SCORING = frozenset({"face_model", "match", "borderline", "scoring_photos"})
# A field that follows from another changed one is not a second variable.
FOLLOWS = {
    "steps": {"epoch", "epochs", "dataset", "batch", "gradient_accumulation"},
    "max_steps": {"epochs", "dataset", "batch", "gradient_accumulation"},
    "regularisation_images": {"regularisation"},
    "rank": {"network"},
    "alpha": {"network"},
    "lokr_factor": {"network"},
    "isolation_triggers": {"trigger_words"},
}


# -- settings


def equal(name, a, b):
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if name in ROUNDED and all(isinstance(x, int | float) for x in (a, b)):
        return math.isclose(a, b, rel_tol=RATE_TOLERANCE)
    return a == b


def shown(name, value):
    """A value fit for a reply: numbers and switches, and text only from a known safe field."""
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str) and (name in SAFE_TEXT or value in (NOT_SET, NOT_USED)):
        return value
    if isinstance(value, list) and all(type(x) in (int, float) for x in value):
        return value
    return "not shown"


def compare_fields(current, reference):
    """{matched, different, unknown}. None, or a field only one side has, is unknown."""
    result: dict = dict(matched=[], different=[], unknown=[])
    for name in dict.fromkeys([*current, *reference]):
        a, b = current.get(name), reference.get(name)
        if a is None or b is None:
            result["unknown"].append(name)
        elif equal(name, a, b):
            result["matched"].append(name)
        elif name in PRIVATE:
            result["different"].append(dict(field=name, values="not shown"))
        else:
            result["different"].append(
                dict(field=name, current=shown(name, a), reference=shown(name, b))
            )
    return result


def changed_variables(training, dataset):
    """The training settings that differ, without those that only follow from another one."""
    names = [x["field"] for x in training["different"]]
    if dataset["status"] == "different":
        names.append("dataset")
    return [n for n in names if not FOLLOWS.get(n, set()) & set(names)]


# -- the dataset


def compare_datasets(current, reference):
    """Each side is {pictures: {sha: (caption sha, mask sha)}, copies, reasons}; pictures None:
    unreadable. copies: files that repeat a picture and so are not counted in pictures.

    The files are today's. reasons say why they may not be what the run trained on; with any,
    equal or different files prove nothing about the training and the status is unknown."""
    result: dict = dict(status="unknown")
    for side, data in zip(SIDES, (current, reference), strict=True):
        result[side] = dict(
            pictures=None if data["pictures"] is None else len(data["pictures"]),
            fingerprint=data.get("fingerprint"),
            identical_copies=data.get("copies"),
            unverified=next(iter(data["reasons"]), None),
            unverified_reasons=list(data["reasons"]),
        )
    a, b = current["pictures"], reference["pictures"]
    if a is None or b is None:
        return result
    shared = a.keys() & b.keys()
    result.update(
        shared_pictures=len(shared),
        captions_changed=sum(a[k][0] != b[k][0] for k in shared),
        masks_changed=sum(a[k][1] != b[k][1] for k in shared),
    )
    if not (current["reasons"] or reference["reasons"]):
        result["status"] = "same" if a == b else "different"
    return result


# -- cells


def pair_cells(current, reference):
    """(matched [(cell, cell)], unmatched rows). Only finished, intact pictures of the same
    prompt, seed and expected role are matched."""
    ours_by_key = {}
    for c in current:
        ours_by_key.setdefault(c["key"], []).append(c)
    theirs_by_key = {}
    for c in reference:
        theirs_by_key.setdefault(c["key"], []).append(c)
    matched, unmatched = [], []

    def leave(side, cell, reason):
        unmatched.append(
            dict(
                side=side,
                prompt=cell["prompt"],
                label=cell["label"],
                seed=cell["seed"],
                reason=reason,
            )
        )

    dup_current = {k for k, rows in ours_by_key.items() if len(rows) > 1}
    dup_reference = {k for k, rows in theirs_by_key.items() if len(rows) > 1}
    for side, cells, others in (
        ("current", current, theirs_by_key),
        ("reference", reference, ours_by_key),
    ):
        prompts = {key[0] for key in others}
        for cell in cells:
            if cell["key"] in dup_current:
                leave(side, cell, "duplicate prompt and seed in current")
            elif cell["key"] in dup_reference:
                leave(side, cell, "duplicate prompt and seed in reference")
            elif cell["key"] not in others:
                known = cell["key"][0] in prompts
                leave(
                    side,
                    cell,
                    "seed not in the other test"
                    if known
                    else "prompt not in the other test",
                )
    for cell in current:
        key = cell["key"]
        if key in dup_current | dup_reference:
            continue
        other_rows = theirs_by_key.get(key)
        if not other_rows:
            continue
        other = other_rows[0]
        reason = pair_problem(cell, other)
        if reason:
            leave("both", cell, reason)
        else:
            matched.append((cell, other))
    return matched, unmatched


def pair_problem(cell, other):
    for side, c in zip(SIDES, (cell, other), strict=True):
        if c["state"] != "ok":
            return f"{c['state']} in {side}"
    if cell["role"] != other["role"]:
        return "expected people differ"
    if cell["role"] is None:
        return "expected people unknown"
    if cell["role"] == "skip":
        return "skipped by its role"
    return None


def counts(cells):
    states = Counter(c["state"] for c in cells)
    return dict(
        planned=len(cells),
        finished=states["ok"] + states["damaged"],
        damaged=states["damaged"],
    )


# -- statistics


def spread(values):
    """Middle and dispersion of one side, or of the paired differences."""
    return dict(
        mean=round(mean(values), 4),
        median=round(median(values), 4),
        standard_deviation=round(stdev(values), 4) if len(values) > 1 else None,
        min=round(min(values), 4),
        max=round(max(values), 4),
    )


def favoured(gains):
    """Which side the paired differences lean to; gains are positive when current is better.
    A mean no larger than the differences' own spread is not called for either side."""
    if len(gains) < MIN_PAIRS:
        return "too_few_pairs"
    if not any(gains):
        return "tied"
    if abs(mean(gains)) <= stdev(gains) or mean(gains) * median(gains) <= 0:
        return "unclear"
    return "current" if mean(gains) > 0 else "reference"


def metric_row(name, subject, pairs, comparable):
    """One metric over the matched cells that expect it. Pairs with a missing score are counted
    and left out on both sides, so both sides always describe the same prompts and seeds."""
    higher = METRICS[name]
    whole = [(a, b) for a, b in pairs if None not in (a, b)]
    row = dict(
        metric=name,
        **({} if subject is None else dict(subject=subject)),
        higher_is_better=higher,
        pairs=len(whole),
        missing=dict(
            current=sum(a is None for a, _ in pairs),
            reference=sum(b is None for _, b in pairs),
        ),
    )
    if not whole:
        return dict(row, favours="unknown")
    row.update(
        {
            side: spread(v)
            for side, v in zip(SIDES, zip(*whole, strict=True), strict=True)
        }
    )
    if not comparable:
        return dict(row, difference=None, favours="unknown")
    differences = [round(a - b, 4) for a, b in whole]
    gains = differences if higher else [-d for d in differences]
    return dict(
        row,
        difference=spread(differences),
        better=dict(
            current=sum(g > 0 for g in gains),
            reference=sum(g < 0 for g in gains),
            tied=sum(g == 0 for g in gains),
        ),
        favours=favoured(gains),
    )


def metric_rows(matched, comparable):
    pairs = {}
    for a, b in matched:
        for key in dict.fromkeys([*a["metrics"], *b["metrics"]]):
            pairs.setdefault(key, []).append(
                (a["metrics"].get(key), b["metrics"].get(key))
            )
    order = list(METRICS)
    return [
        metric_row(name, subject, pairs[name, subject], comparable)
        for name, subject in sorted(
            pairs, key=lambda k: (order.index(k[0]), k[1] or "")
        )
    ]


def flag_rows(matched):
    found = {}
    for pair in matched:
        for side, cell in zip(SIDES, pair, strict=True):
            for flag in cell["flags"]:
                found.setdefault(flag, dict.fromkeys(SIDES, 0))[side] += 1
    return found


def trade_offs(rows):
    def named(*wanted):
        return [
            {k: r[k] for k in ("metric", "subject") if k in r}
            for r in rows
            if r["favours"] in wanted
        ]

    current, reference = named("current"), named("reference")
    return dict(
        present=bool(current and reference),
        current_better=current,
        reference_better=reference,
        unsettled=named("unclear", "tied", "too_few_pairs", "unknown"),
    )


# -- the comparison


def verdict(rows, matched, changed, uncontrolled):
    if not matched:
        return explain("runs:no_matched_pictures") | dict(verdict="no_matched_pictures")
    if not any(r.get("difference") for r in rows):
        return explain("runs:not_scored") | dict(verdict="not_scored")
    if len(changed) == 1 and not uncontrolled:
        return explain("runs:one_recorded_difference") | dict(
            verdict="one_recorded_difference"
        )
    return explain("runs:observed_difference") | dict(verdict="observed_difference")


def compare_evidence(current, reference):
    """The whole reply for two sides, see the module text for their shape."""
    parts = {
        name: compare_fields(current[name], reference[name])
        for name in ("training", "render", "evaluation")
    }
    dataset = compare_datasets(current["dataset"], reference["dataset"])
    matched, unmatched = pair_cells(current["cells"], reference["cells"])
    evaluation = parts["evaluation"]
    comparable = not SCORING & {
        *evaluation["unknown"],
        *(x["field"] for x in evaluation["different"]),
    }
    rows = metric_rows(matched, comparable)
    changed = changed_variables(parts["training"], dataset)
    unknown = [f"{part}: {n}" for part, x in parts.items() for n in x["unknown"]]
    if dataset["status"] == "unknown":
        unknown.append("dataset")
    render_changes = [
        f"{part}: {x['field']}"
        for part in ("render", "evaluation")
        for x in parts[part]["different"]
    ]
    return dict(
        verdict(rows, matched, changed, render_changes or unknown),
        training_differences=changed,
        test_differences=render_changes,
        unknown=unknown,
        **parts,
        dataset=dataset,
        samples=dict(
            current=counts(current["cells"]),
            reference=counts(reference["cells"]),
            matched=len(matched),
            matched_prompts=len({a["key"][0] for a, _ in matched}),
            matched_seeds=len({a["key"][1] for a, _ in matched}),
            unmatched=len(unmatched),
        ),
        unmatched=unmatched[:MAX_UNMATCHED],
        scores_comparable=comparable,
        metrics=rows,
        flags=flag_rows(matched),
        trade_offs=trade_offs(rows),
    )
