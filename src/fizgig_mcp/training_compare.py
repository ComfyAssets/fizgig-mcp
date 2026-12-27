"""Descriptive comparisons. No pooling across galleries, prompts or checkpoints."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

from .caption_files import collect, eligible, preprocessing, safe_folder
from .crosscheck import SETTINGS
from .evaluation import face_model
from .explain import explain
from .training import finite


def valid_measurement(cell):
    a, b, d = cell.get("baseline"), cell.get("tweaked"), cell.get("delta")
    return (
        finite(a) and finite(b) and finite(d) and math.isclose(b - a, d, abs_tol=1e-7)
    )


def render_controls(record):
    """Everything crosscheck requires to agree before scores are comparable; None if any is unknown."""
    plan = record["plan"]
    fields = ("width", "height", *(key for key, _ in SETTINGS))
    found = {key: plan.get(key) for key in fields} | dict(embedder=face_model(record))
    return None if None in found.values() else found


def diagnostic_rows(record, seeds, group=lambda name, value: None):
    """Call only after successful sweep verification. Zeroing a subset isn't unloading.

    group(name, value) numbers the exact set of zeroed blocks; without it the number is None.
    """
    plan = record["plan"]
    rows = []
    for label, changes in plan["variants"].items():
        if not changes or not all(
            type(v) in (int, float) and v == 0 for v in changes.values()
        ):
            continue
        cells = {
            (p["seed"], p["role"]): p["metrics"].get("like", {})
            for p in record["pairs"]
            if p["variant"] == label
        }
        for seed in seeds:
            trigger, plain = [
                cells.get((seed, role), {}) for role in ("trigger", "class")
            ]

            if not valid_measurement(trigger) or not valid_measurement(plain):
                continue
            t, p, z = trigger["baseline"], plain["baseline"], plain["tweaked"]
            rows.append(
                dict(
                    seed=seed,
                    variant=label,
                    zeroed_blocks=len(changes),
                    zeroed_blocks_group=group("zeroed", sorted(changes)),
                    triggered=round(100 * t, 3),
                    plain=round(100 * p, 3),
                    separation=round(100 * (t - p), 3),
                    plain_lift=round(100 * (p - z), 3),
                )
            )
    return rows


def trigger_of(run):
    value = (run.get("values") or {}).get("CAPTION_TRIGGER_WORD")
    if isinstance(value, str):
        value = value.strip().rstrip(",").strip()
        if value and value.casefold() != "trigger_word":
            return value
    return None


def settings(run):
    values = run.get("values") or {}
    pre = preprocessing(values)
    scope = pre["scope"]
    dop, reg = scope["dop"], scope["regularisation"]
    subject = values.get("FAMILY_DOP_CLASS")
    dop_trigger = values.get("FAMILY_DOP_TRIGGER")
    explicit = isinstance(dop_trigger, str) and dop_trigger.strip()
    if dop is False:
        state = "off"
    elif reg is True:
        state = "regularisation_selected"
    elif dop is True and reg is False and isinstance(subject, str):
        state = (
            "configured"
            if subject.strip() and (explicit or trigger_of(run))
            else "incomplete"
        )
    else:
        state = "unknown"
    return dict(
        dop_requested=dop,
        dop_setup=state,
        regularisation_requested=reg,
        auto_recaption=pre["auto_recaption"],
        caption_source=pre["caption_source"],
    )


def captions(run):
    folder = Path(run.get("image_folder") or "")
    if not safe_folder(folder) or preprocessing(run.get("values"))["extension"] not in (
        "unknown",
        ".txt",
    ):
        return None
    entries = eligible(folder)
    if not entries:
        return None
    _, items, _ = collect(entries, True)
    counts = Counter(x["image_hash"] for x in items)
    trigger = trigger_of(run)
    pattern = (
        re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)") if trigger else None
    )
    result = {}
    for item in items:
        key, text = item["image_hash"], item["text"]
        if key and counts[key] == 1 and text:
            parts = pattern.split(text) if pattern else []
            result[key] = (
                hashlib.sha256(text.encode()).digest(),
                tuple(hashlib.sha256(p.encode()).digest() for p in parts)
                if len(parts) > 1
                else None,
            )
    return len(entries), result


def caption_changes(current, reference):
    try:
        a = captions(current)
        same_dir = (
            a is not None
            and current.get("image_folder")
            and reference.get("image_folder")
            and os.path.realpath(current["image_folder"])
            == os.path.realpath(reference["image_folder"])
            and preprocessing(current.get("values"))["extension"]
            == preprocessing(reference.get("values"))["extension"]
            and current.get("trigger") == reference.get("trigger")
        )
        b = a if same_dir else captions(reference)
    except (OSError, ValueError, TypeError):
        return None
    if not a or not b:
        return None
    left, right = a[1], b[1]
    common = left.keys() & right.keys()
    changed = [k for k in common if left[k][0] != right[k][0]]
    return dict(
        matched_images=len(common),
        current_unmatched=a[0] - len(common),
        reference_unmatched=b[0] - len(common),
        changed=len(changed),
        trigger_only=sum(
            left[k][1] is not None and left[k][1] == right[k][1] for k in changed
        ),
    )


class Controls:
    """Response-local group numbers. Only verified rows enter the comparison."""

    def __init__(self):
        self.groups = {}
        self.rows = {}

    def group(self, name, value):
        if value is None:
            return None
        mapping = self.groups.setdefault(name, {})
        return mapping.setdefault(json.dumps(value, sort_keys=True), len(mapping) + 1)

    def add(self, w, record, row):
        plan = record["plan"]
        seeds = row.get("reviewed_seeds", plan["seeds"])
        self.rows[row["experiment_id"]] = dict(
            plain_prompt_group=self.group("plain", plan["class_prompt"]),
            trigger_prompt_group=self.group("trigger", plan["trigger_prompt"]),
            reference_files_group=self.group(
                "files", sorted(w.reference_stamps(record))
            ),
            render_settings_group=self.group("render", render_controls(record)),
            diagnostics=diagnostic_rows(record, seeds, self.group),
        )


def side(result, run, controls):
    obs = result["observations"]
    rows = []
    for r in obs["experiments"]:
        if r["operation"] != "sweep":
            continue
        row = dict(experiment_id=r["experiment_id"], status=r["status"])
        if r["status"] in ("measured", "reviewed"):
            row.update(controls.rows.get(r["experiment_id"], {}))
        rows.append(row)
    return dict(
        checkpoint=result["checkpoint"],
        run=result["run"],
        settings=settings(run) if run else None,
        sweeps=rows,
        training_range=obs["calibration"]["training_range"],
    )


def compare(result, reference, current, other, controls):
    connected = current is not None and other is not None
    a, b = (trigger_of(current), trigger_of(other)) if connected else (None, None)
    return dict(
        current=side(result, current, controls),
        reference=side(reference, other, controls),
        trigger_changed=a != b if a and b else None,
        current_sidecars=caption_changes(current, other) if connected else None,
        **explain("compare:runs"),
        groups="Equal numbers within one field mean identical prompt text, reference file stamps, render controls or zeroed blocks within this response. Render controls cover image size, family, model choices, render settings, sampler, fast and turbo modes, baseline and face model; null means one is unknown. Copied photos can have different file stamps.",
        interpretation="Descriptive only. Current sidecars and requested settings cannot prove what trained. Prompts, seeds, references and settings may differ. Do not subtract across runs or infer a cause.",
        units="Per seed, similarity points. Separation is triggered minus plain. Plain lift is original minus zeroed blocks on the plain prompt. A zeroed variant is a diagnostic. Measured rows are unreviewed. Missing scores are omitted.",
    )
