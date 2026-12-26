"""Pure two-subject scoring logic. Synthetic similarities only; no face models."""

import pytest

from fizgig_mcp.two_subject import (
    THRESHOLDS,
    aggregate,
    parse_preview,
    prompt_role,
    score_image,
)

T = dict(THRESHOLDS)


def test_two_faces_take_the_best_distinct_assignment():
    # Face 0 is A, face 1 is B; the greedy pick for A alone would also be face 0.
    row = score_image("both", [[0.70, 0.10], [0.20, 0.65]], T)
    assert row == dict(role="both", faces=2, scores=[0.70, 0.65], flags=[])
    assert aggregate([row], ["A", "B"], T).keys() == {"images", "both", "none"}


def test_assignment_maximises_the_sum_not_the_first_subject():
    # Greedy A would take face 0 (0.60) and leave B with face 1 (0.05): sum 0.65.
    # Best: A face 1 (0.55), B face 0 (0.58): sum 1.13.
    row = score_image("both", [[0.60, 0.58], [0.55, 0.05]], T)
    assert row["scores"] == [0.55, 0.58]


def test_swap_flag_when_the_face_for_a_matches_b_better():
    # Only distinct assignment with a high sum puts A on a face that looks like B.
    faces = [[0.30, 0.70], [0.45, 0.75], [0.10, 0.10]]
    row = score_image("both", faces, T)
    assert "swap" in row["flags"]


def test_no_swap_inside_the_margin():
    faces = [[0.50, 0.51], [0.10, 0.60]]
    row = score_image("both", faces, T)
    assert "swap" not in row["flags"]


def test_blend_flag_when_one_face_matches_both():
    row = score_image("both", [[0.60, 0.50], [0.10, 0.70]], T)
    assert "blend" in row["flags"]


def test_one_face_scores_only_the_subject_it_resembles():
    row = score_image("both", [[0.20, 0.66]], T)
    assert row["scores"] == [None, 0.66]
    assert row["flags"] == ["one_face"]


def test_no_face():
    row = score_image("both", [], T)
    assert row["scores"] == [None, None] and row["flags"] == ["no_face"]


def test_no_trigger_image_reports_max_similarity_as_bleed():
    row = score_image("none", [[0.80, 0.10], [0.20, 0.30]], T)
    assert row["bleed"] == [0.80, 0.30]
    assert row["flags"] == ["bleed"]


def test_no_trigger_image_without_bleed():
    row = score_image("none", [[0.10, 0.20]], T)
    assert row["bleed"] == [0.10, 0.20] and row["flags"] == []


def test_invalid_similarities_are_rejected():
    for faces in ([[0.1]], [[0.1, "x"]], [[0.1, float("nan")]], [[2.0, 0.1]], "x"):
        with pytest.raises(ValueError):
            score_image("both", faces, T)


def test_aggregate_means_medians_and_flag_counts():
    rows = [
        score_image("both", [[0.70, 0.10], [0.20, 0.60]], T),
        score_image("both", [[0.50, 0.10], [0.20, 0.40]], T),
        score_image("both", [[0.30, 0.66]], T),
        score_image("none", [[0.80, 0.10]], T),
        score_image("none", [[0.10, 0.20]], T),
    ]
    agg = aggregate(rows, ["A", "B"], T)
    assert agg["images"] == 5
    assert agg["both"]["images"] == 3
    assert agg["both"]["A"]["mean"] == 0.6 and agg["both"]["A"]["scored"] == 2
    assert agg["both"]["B"]["median"] == 0.6 and agg["both"]["B"]["scored"] == 3
    assert agg["both"]["A"]["at_or_above_match"] == 2
    assert agg["both"]["faces"] == {"0": 0, "1": 1, "2": 2, "3+": 0}
    assert agg["both"]["flags"]["one_face"] == 1
    assert agg["none"]["images"] == 2
    assert agg["none"]["A"]["max"] == 0.8
    assert agg["none"]["A"]["at_or_above_match"] == 1
    assert agg["none"]["flags"]["bleed"] == 1


def test_aggregate_empty_groups_are_none():
    agg = aggregate([], ["A", "B"], T)
    assert agg["images"] == 0 and agg["both"] is None and agg["none"] is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("run_e000035_02_20261219084202_1236.png", (35, 2, 1236)),
        ("run_e000001_00_20261219084202_1234_s100.png", (1, 0, 1234)),
        ("run_e000001_00_20261219084202_1234.webp", (1, 0, 1234)),
    ],
)
def test_parse_preview_names(name, expected):
    assert parse_preview(name, "run") == expected


@pytest.mark.parametrize(
    "name",
    [
        "run_e000001_00_20261219084202_1234_s050.png",  # partial strength
        "other_e000001_00_20261219084202_1234.png",
        "run_e1_00_20261219084202_1234.png",
        "run_e000001_0_20261219084202_1234.png",
        "run_e000001_00_20261219084202_1234.txt",
        "likeness_run.json",
        "run-v2_e000001_00_20261219084202_1234.png",
    ],
)
def test_parse_preview_rejects_other_files(name):
    assert parse_preview(name, "run") is None


def test_parse_preview_escapes_the_run_name():
    assert parse_preview("a.b_e000001_00_1_2.png", "a.b") == (1, 0, 2)
    assert parse_preview("axb_e000001_00_1_2.png", "a.b") is None


@pytest.mark.parametrize(
    ("prompt", "role"),
    [
        ("photo of a couple, aaa1sans, a man, and bbb2sans, a woman", "both"),
        ("photo of a man and a woman", "none"),
        ("photo of aaa1sans alone", "one"),
        ("AAA1SANSman and Bbb2sanswoman", "both"),
        ("xaaa1sans and bbb2sans", "one"),
    ],
)
def test_prompt_role_from_triggers(prompt, role):
    assert prompt_role(prompt, ["aaa1sans", "bbb2sans"]) == role


def test_prompt_role_without_triggers_is_unknown():
    assert prompt_role("anything", ["", "bbb2sans"]) is None
