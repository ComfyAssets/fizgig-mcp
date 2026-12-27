"""recommend_adjustments and advisor mode check each suggestion against the report."""

import json
import sqlite3

import pytest
from coach_fake import coach_lab

from fizgig_mcp.recommend import quiet_claim

GAIN = {"trigger": 0.6, "class": 0.4}


def group(label, blocks, verdict, alone, left_out):
    keys = ("trigger", "class")
    return dict(
        label=label,
        blocks=blocks,
        verdict=verdict,
        alone=dict(zip(keys, alone, strict=True)),
        left_out=dict(zip(keys, left_out, strict=True)),
    )


ADVISED = group("Block 0-1", ["b0", "b1"], "bleed", (0.2, 0.5), (0.39, 0.02))
CARRIER = group("Block 2-5", ["b2", "b3", "b4", "b5"], "both", (0.6, 0.5), (0.3, 0.75))
SINGLES = [
    ("b0", 0.2, 0.0),
    ("b1", 0.2, 0.0),
    ("b2", 0.2, 0.0),
    ("b3", 0.03, 0.81),
    ("b4", 0.02, 0.66),
    ("b5", 0.04, 0.38),
]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return coach_lab(tmp_path, monkeypatch)


def checks(w, ck, source):
    found = w.recommend_adjustments(ck)["checks"]
    return [c for c in found if source in c["sources"]]


def test_profiler_advice_is_contradicted_by_its_own_left_out_numbers(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    (found,) = checks(w, ck, "profiler")
    assert found["blocks"] == ["b0", "b1"] and found["label"] == "contradicted"
    assert found["alone_bleed_percent"] == 50 and found["bleed_cut_percent"] == 2
    assert found["test"] is None  # nothing to confirm
    assert not f.posts


def test_single_blocks_support_a_combination_that_was_never_measured(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    (found,) = checks(w, ck, "single_blocks")
    assert found["blocks"] == ["b3", "b4", "b5"] and found["label"] == "supported"
    assert [b["bleed_cut_percent"] for b in found["by_block"]] == [81, 66, 38]
    assert found["combination_measured"] is False
    assert found["test"]["tool"] == "plan_trigger_test"
    assert found["test"]["renders"] == 16
    assert found["test"]["arguments"]["hypothesis"].startswith("hyp-")


def test_single_blocks_stay_uncertain_when_their_group_shows_no_bleed_cut(lab):
    f, w, (ck, _) = lab
    quiet = dict(CARRIER, left_out={"trigger": 0.05, "class": 0.03})
    f.profile_report([ADVISED, quiet], GAIN, SINGLES)
    (found,) = checks(w, ck, "single_blocks")
    assert found["label"] == "uncertain" and "group" in found["reason"]


def test_one_seed_or_a_report_mismatch_makes_every_label_uncertain(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    text = f.report.read_text(encoding="utf-8")
    for old, new in (("2 seed(s)", "1 seed(s)"), ('"big">4', '"big">5')):
        f.report.write_text(text.replace(old, new), encoding="utf-8")
        found = w.recommend_adjustments(ck)["checks"]
        assert found and {c["label"] for c in found} == {"uncertain"}


def test_a_mismatched_report_creates_no_hypotheses(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    text = f.report.read_text(encoding="utf-8")
    f.report.write_text(text.replace('"big">4', '"big">5'), encoding="utf-8")
    found = w.recommend_adjustments(ck)["checks"]
    assert found and all(c["test"] is None for c in found)
    with sqlite3.connect(w.store.database) as db:
        query = "SELECT count(*) FROM records WHERE id LIKE 'hyp-%'"
        assert db.execute(query).fetchone() == (0,)


def test_about_the_same_counts_at_its_worst_and_shows_the_floor(lab):
    f, w, (ck, _) = lab
    # 35% of 10 points is 3.5, but up to 10% of 60 likeness points may be lost.
    weak = dict(CARRIER, left_out={"trigger": 0.05, "class": 0.35})
    f.profile_report(
        [weak], {"trigger": 0.6, "class": 0.1}, [("b3", 0.09, 0.35), ("b5", 0.0, 0.8)]
    )
    assert checks(w, ck, "single_blocks") == []
    f.profile_report([weak], GAIN, [("b3", 0.09, 0.35), ("b5", -0.2, 0.38)])
    by_block = [c["by_block"] for c in checks(w, ck, "single_blocks")]
    assert by_block == [
        [
            dict(
                block="b5",
                bleed_cut_percent=38,
                likeness_loss_percent=-20,
                likeness_loss_range_percent=[-20, -20],
                net_points_floor=27.2,
            )
        ],
        [
            dict(
                block="b3",
                bleed_cut_percent=35,
                likeness_loss_percent=None,
                likeness_loss_range_percent=[-10, 10],
                net_points_floor=8,
            )
        ],
    ]


def test_one_block_alone_reports_its_own_measurement(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, [("b3", -0.2, 0.81)])
    (found,) = checks(w, ck, "single_blocks")
    assert found["combination_measured"] and "never measured" not in found["reason"]
    assert found["bleed_cut_percent"] == 81 and found["likeness_loss_percent"] == -20
    saved = w.load_hypothesis(found["test"]["arguments"]["hypothesis"])
    assert saved["predicted"] == dict(
        bleed_cut_percent=81,
        likeness_loss_percent=-20,
        likeness_loss_range_percent=[-20, -20],
    )


@pytest.mark.parametrize(
    ("singles", "edit", "status"),
    [
        (SINGLES, None, "read"),
        (SINGLES, ("Without Block 4", "Minus Block 4"), "unavailable"),
        ([], ("Each block left out", "Something else"), "not_measured"),
    ],
)
def test_single_block_data_status_is_reported(lab, singles, edit, status):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, singles)
    if edit:
        f.report.write_text(
            f.report.read_text(encoding="utf-8").replace(*edit), encoding="utf-8"
        )
    result = w.recommend_adjustments(ck)
    assert result["single_block_data"] == status
    offered = any("single_blocks" in c["sources"] for c in result["checks"])
    assert offered == (status == "read")


def test_unverified_report_offers_no_single_block_claims(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES, verified=False)
    assert not checks(w, ck, "single_blocks")


def test_quiet_groups_are_checked_for_hidden_likeness_loss(lab):
    f, w, (ck, _) = lab
    quiet = dict(ADVISED, verdict="quiet", left_out={"trigger": 0.25, "class": 0.0})
    f.profile_report([quiet, CARRIER], GAIN)
    (found,) = checks(w, ck, "profiler")
    assert found["claim"] == "no_visible_effect" and found["label"] == "contradicted"


def test_variants_are_not_offered_for_contradicted_blocks(lab):
    f, w, (ck, _) = lab
    # Good in points because bleed is large, yet it would cost half of the likeness.
    costly = dict(ADVISED, left_out={"trigger": 0.5, "class": 0.3})
    f.profile_report([costly], {"trigger": 0.2, "class": 0.8})
    result = w.recommend_adjustments(ck)
    assert result["candidates"]
    assert result["variants"] == [] and result["checks"][0]["label"] == "contradicted"


def test_single_blocks_do_not_bring_back_a_contradicted_group(lab):
    f, w, (ck, _) = lab
    # Each block looks fine alone, but leaving out both costs half of the likeness.
    costly = dict(ADVISED, left_out={"trigger": 0.5, "class": 0.3})
    singles = [("b0", 0.02, 0.6), ("b1", 0.02, 0.6)]
    f.profile_report([costly], {"trigger": 0.2, "class": 0.8}, singles)
    result = w.recommend_adjustments(ck)
    labels = [c["label"] for c in result["checks"] if c["blocks"] == ["b0", "b1"]]
    assert "contradicted" in labels and len(labels) == 2
    assert result["variants"] == []


def test_advisor_mode_carries_the_same_checks(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    expected = w.recommend_adjustments(ck)["checks"]
    advised = w.review_sample_prompts(ck, advisor=True)
    assert advised["recommendation_checks"] == expected
    assert str(f.root) not in json.dumps(advised)


def test_advisor_mode_without_a_profile_has_no_checks(lab):
    _, w, (ck, _) = lab
    assert w.review_sample_prompts(ck, advisor=True)["recommendation_checks"] == []


@pytest.mark.parametrize(
    ("change", "like", "label"),
    [(0.03, 0.01, "supported"), (0.3, 0.01, "uncertain"), (0.03, None, "uncertain")],
)
def test_quiet_advice_is_supported_only_when_nothing_changes(change, like, label):
    group = dict(left_out={"trigger": dict(change=change, score=like)})
    left = {"trigger": like, "class": 0.0}
    assert quiet_claim(group, left, [])["label"] == label
    assert quiet_claim(group, left, ["Single seed."])["label"] == "uncertain"
