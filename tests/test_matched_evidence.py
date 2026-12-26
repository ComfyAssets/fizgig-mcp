"""The matching rules of compare_runs on made-up cells, and the offline example in docs/."""

import json
import runpy
from pathlib import Path

import pytest

from fizgig_mcp.matched_evidence import (
    compare_datasets,
    compare_evidence,
    compare_fields,
    favoured,
)

EXAMPLES = Path(__file__).parents[1] / "docs" / "examples"
SCORING = dict(face_model="adaface", match=0.42, borderline=0.36)
KEEP = object()


def cell(prompt, seed, value, role="both", state="ok", other=0.6, metric=None):
    kind = metric or ("bleed" if role == "none" else "likeness_together")
    return dict(
        key=(prompt, seed),
        prompt=prompt,
        label=None,
        seed=seed,
        role=role,
        state=state,
        metrics={(kind, "A"): value, (kind, "B"): other},
        flags=[],
    )


def side(cells, dataset=KEEP, evaluation=None, render=None, **training):
    files = dict(pictures={"p": ("c", None)}, fingerprint="f", reasons=[])
    return dict(
        training=dict(
            dict(rank=8, epoch=40, steps=400, ema=0, seed=123456), **training
        ),
        dataset=files if dataset is KEEP else dataset,
        render=dict(width=1024) | (render or {}),
        evaluation=SCORING | (evaluation or {}),
        cells=cells,
    )


def pairs(values, start=1, **kw):
    return [cell("P1", start + n, v, **kw) for n, v in enumerate(values)]


def metric(result, name="likeness_together", subject="A"):
    return next(
        m for m in result["metrics"] if (m["metric"], m.get("subject")) == (name, subject)
    )  # fmt: skip


def test_the_documented_example_is_reproducible():
    example = runpy.run_path(str(EXAMPLES / "matched_comparison.py"))["example"]
    saved = json.loads((EXAMPLES / "matched_comparison.json").read_text("utf-8"))
    assert json.loads(json.dumps(example())) == saved
    assert saved["samples"]["matched"] == 5 and saved["trade_offs"]["present"]


def test_only_matched_cells_are_averaged_with_unequal_sample_counts():
    a = side([*pairs([0.5, 0.7]), cell("P2", 1, 0.0), cell("P1", 9, 0.0)])
    b = side(pairs([0.4, 0.5]), rank=16)
    out = compare_evidence(a, b)
    row = metric(out)
    assert row["pairs"] == 2 and row["current"]["mean"] == 0.6
    assert row["difference"]["mean"] == 0.15
    assert row["difference"]["standard_deviation"] == 0.0707
    samples = out["samples"]
    assert (samples["current"]["planned"], samples["reference"]["planned"]) == (4, 2)
    assert (samples["matched"], samples["unmatched"]) == (2, 2)
    assert {x["reason"] for x in out["unmatched"]} == {
        "prompt not in the other test",
        "seed not in the other test",
    }


def test_missing_faces_leave_the_pair_on_both_sides():
    out = compare_evidence(side(pairs([None, 0.6, 0.6])), side(pairs([0.9, 0.5, None])))
    row = metric(out)
    assert row["pairs"] == 1 and row["missing"] == dict(current=1, reference=1)
    assert row["current"]["mean"] == 0.6 and row["reference"]["mean"] == 0.5
    assert row["favours"] == "too_few_pairs"
    assert metric(out, subject="B")["pairs"] == 3


def test_all_scores_missing_is_unknown_not_equal():
    out = compare_evidence(
        side(pairs([None, None], other=None)), side(pairs([0.5, 0.5]))
    )
    assert out["verdict"] == "not_scored"
    assert {m["favours"] for m in out["metrics"]} == {"unknown"}


def test_exact_ties_favour_nobody():
    out = compare_evidence(side(pairs([0.5, 0.7])), side(pairs([0.5, 0.7]), rank=16))
    row = metric(out)
    assert row["favours"] == "tied"
    assert row["better"] == dict(current=0, reference=0, tied=2)
    assert not out["trade_offs"]["present"]


@pytest.mark.parametrize(
    ("gains", "expected"),
    [
        ([0.1], "too_few_pairs"),
        ([0.0, 0.0], "tied"),
        ([0.1, 0.12], "current"),
        ([-0.1, -0.12], "reference"),
        ([0.1, -0.1], "unclear"),
        ([0.2, 0.0], "unclear"),  # no larger than its own spread
        ([0.3, -0.05, -0.05], "unclear"),
    ],
)
def test_a_direction_needs_more_than_the_spread(gains, expected):
    assert favoured(gains) == expected


def test_lower_bleed_is_better_and_a_trade_off_is_shown():
    a = [*pairs([0.5, 0.52]), *pairs([0.1, 0.12], start=5, role="none")]
    b = [*pairs([0.7, 0.71]), *pairs([0.4, 0.41], start=5, role="none")]
    out = compare_evidence(side(a), side(b, rank=16))
    assert metric(out)["favours"] == "reference"
    assert metric(out, "bleed")["favours"] == "current"
    assert out["trade_offs"]["present"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(state="damaged"), "damaged in reference"),
        (dict(state="not finished"), "not finished in reference"),
        (dict(role="none"), "expected people differ"),
    ],
)
def test_damaged_unfinished_and_other_roles_are_not_matched(change, reason):
    b = [cell("P1", 1, 0.5, **change), cell("P1", 2, 0.5)]
    out = compare_evidence(side(pairs([0.5, 0.5])), side(b))
    assert out["samples"]["matched"] == 1
    assert [x["reason"] for x in out["unmatched"]] == [reason]


@pytest.mark.parametrize(
    ("role", "reason"),
    [(None, "expected people unknown"), ("skip", "skipped by its role")],
)
def test_unknown_and_skipped_roles_are_not_scored(role, reason):
    out = compare_evidence(side(pairs([0.5], role=role)), side(pairs([0.5], role=role)))
    assert out["verdict"] == "no_matched_pictures"
    assert out["unmatched"][0]["reason"] == reason


# -- what may be claimed


def claim(**changes):
    b = side(pairs([0.4, 0.42]), **changes)
    return compare_evidence(side(pairs([0.6, 0.63])), b)


def test_one_recorded_change_is_still_an_observed_difference():
    out = claim(rank=16)
    assert out["verdict"] == "one_recorded_difference"
    assert out["training_differences"] == ["rank"] and out["unknown"] == []
    assert "observed difference" in out["meaning"] and "by chance" in out["meaning"]


@pytest.mark.parametrize(
    "changes",
    [
        dict(),  # nothing recorded differs
        dict(rank=16, epoch=50),
        dict(rank=16, seed=123457),  # next to the other run's seed
        dict(rank=16, ema=None),  # one more setting is unknown
        dict(rank=16, render=dict(width=768)),
        dict(rank=16, render=dict(width=None)),
        dict(rank=16, evaluation=dict(crop_margin=0.6)),
        dict(rank=16, dataset=dict(pictures=None, reasons=["gone"])),
        dict(
            rank=16, dataset=dict(pictures={"q": (None, None)}, reasons=[])
        ),
    ],
)  # fmt: skip
def test_anything_else_that_differs_or_is_unknown_forbids_a_cause(changes):
    out = claim(**changes)
    assert out["verdict"] == "observed_difference"
    assert "does not show what caused" in out["meaning"]


def test_steps_follow_from_the_epoch():
    assert claim(epoch=50, steps=500)["training_differences"] == ["epoch"]
    assert claim(steps=500)["training_differences"] == ["steps"]


@pytest.mark.parametrize("value", ["other", None])
def test_scores_from_other_or_unknown_face_models_are_not_subtracted(value):
    out = claim(evaluation=dict(face_model=value))
    assert out["scores_comparable"] is False and out["verdict"] == "not_scored"
    row = metric(out)
    assert row["difference"] is None and row["favours"] == "unknown"
    assert row["current"]["mean"] == 0.615  # each side alone stays readable


def test_fields_unknown_on_either_side_are_never_matched():
    out = compare_fields(
        dict(a=None, b=1, learning_rate=2e-4, negative="private", e=True, f=None),
        dict(a=None, b=2, learning_rate=2.00000001e-4, negative="words", e=1.5, g=3),
    )
    assert out["matched"] == ["learning_rate"] and out["unknown"] == ["a", "f", "g"]
    assert [x["field"] for x in out["different"]] == ["b", "negative", "e"]
    assert "private" not in json.dumps(out)


def test_only_the_rounded_learning_rate_has_a_tolerance():
    a = dict(learning_rate=2e-4, seed=123456, steps=1000000, on=True, rate=2e-4)
    b = dict(
        learning_rate=2.00000001e-4,
        seed=123457,
        steps=1000001,
        on=1,
        rate=2.00000001e-4,
    )
    out = compare_fields(a, b)
    assert out["matched"] == ["learning_rate"]
    assert [x["field"] for x in out["different"]] == ["seed", "steps", "on", "rate"]


def test_text_values_are_shown_only_for_known_safe_fields():
    out = compare_fields(
        dict(
            {"UNETLoader#1.unet_name": "private-a.safetensors"}, optimizer="adamw8bit"
        ),
        dict({"UNETLoader#1.unet_name": "private-b.safetensors"}, optimizer="prodigy"),
    )
    assert "private" not in json.dumps(out) and "prodigy" in json.dumps(out)
    assert len(out["different"]) == 2


def test_edited_datasets_are_unknown_even_when_todays_files_agree():
    files = {"p": ("c", None), "q": ("d", "m")}
    whole = dict(pictures=files, fingerprint="f", reasons=[])
    assert compare_datasets(whole, whole)["status"] == "same"
    edited = dict(whole, reasons=["1 file(s) changed after training started"])
    assert compare_datasets(whole, edited)["status"] == "unknown"
    other = dict(whole, pictures={"p": ("x", None), "r": (None, None)})
    out = compare_datasets(whole, other)
    assert out["status"] == "different"
    assert (out["shared_pictures"], out["captions_changed"]) == (1, 1)
