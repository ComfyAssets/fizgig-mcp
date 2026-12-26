"""Cross-checkpoint strength comparison through score_experiment(reference_experiment=…).

The current sweep runs through the fake Fizgig; the reference sweep is the same
record stored again as if it had run on another checkpoint, then altered per case.
"""

import copy
import json
import uuid

import pytest
from test_workbench import finish, lab, save_synthetic_sweep, sweep  # noqa: F401  (lab is a fixture)

from fizgig_mcp.client import Problem
from fizgig_mcp.crosscheck import DIAGNOSTIC, compare_sweeps

OTHER_CHECKPOINT = "ckpt-" + "1" * 24


@pytest.fixture
def sweeps(lab):  # noqa: F811
    f, w, ck = lab
    (f.root / "dataset").mkdir()
    for i in range(3):
        pic = f.root / "dataset" / f"{i}.png"
        pic.write_bytes(b"training")
        f.gallery.append(str(pic))
    w.enabled.add("sweep")
    r = finish(w, sweep(w, ck)["plan_id"])
    assert r["state"] == "complete"
    return f, w, r


def other_checkpoint(r, scale=0.5):
    """The same sweep as if run on another checkpoint, with weaker effects."""
    ref = copy.deepcopy(r)
    ref["plan"].update(checkpoint=OTHER_CHECKPOINT, source_sha256="f" * 64)
    for row in ref["pairs"]:
        like = row["metrics"]["like"]
        like["delta"] = like["delta"] * scale
    return ref


def store(w, record):
    key = "exp-" + uuid.uuid4().hex
    if record["plan"]["operation"] == "sweep" and record["state"] == "complete":
        save_synthetic_sweep(w, copy.deepcopy(record), key)
    else:
        w.store.put(key, dict(record, experiment_id=key))
    return key


def cross(w, r, ref):
    return w.score_experiment(r["experiment_id"], store(w, ref))["cross_checkpoint"]


def variant(block, name):
    return next(x for x in block if x["variant"] == name)


def test_matched_sweeps_compare_within_then_between(sweeps):
    f, w, r = sweeps
    posts = len(f.posts)
    plain = w.score_experiment(r["experiment_id"])
    assert "cross_checkpoint" not in plain
    full = w.score_experiment(r["experiment_id"], store(w, other_checkpoint(r)))
    c = full["cross_checkpoint"]
    assert {k: v for k, v in full.items() if k != "cross_checkpoint"} == plain
    assert c["verdict"] == "comparable" and c["mismatches"] == []
    assert c["seeds"] == [101, 102] and not c["missing_scores"]
    a = variant(c["within_checkpoint"], "A")
    assert a["changes"] == "0.9 on 1 block" and "note" not in a
    assert a["current"]["by_seed"][101] == dict(
        likeness=-1.0, plain=-4.0, separation=3.0
    )
    assert a["reference"]["by_seed"][101] == dict(
        likeness=-0.5, plain=-2.0, separation=1.5
    )
    between = variant(c["between_checkpoints"], "B")
    assert between["by_seed"][102] == dict(likeness=-1.0, plain=-4.0, separation=3.0)
    assert between["mean"] == dict(likeness=-1.0, plain=-4.0, separation=3.0)
    assert "proposal" not in c
    text = json.dumps(c)
    assert "token person" not in text and '"person"' not in text
    assert c["prompts"]["trigger"]["length"] == len("token person")
    assert len(f.posts) == posts


def test_changed_seeds_are_inconclusive_with_a_proposal(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["seeds"] = [101, 103]
    for row in ref["pairs"]:
        if row["seed"] == 102:
            row["seed"] = 103
    posts = len(f.posts)
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive" and "Seeds differ" in c["mismatches"]
    assert c["between_checkpoints"] == [] and c["seeds"] == [101]
    assert OTHER_CHECKPOINT in c["proposal"] and "[101, 102]" in c["proposal"]
    assert "Nothing was launched" in c["proposal"]
    assert "token person" not in c["proposal"]
    assert len(f.posts) == posts


def test_missing_score_stays_null_and_withholds_the_mean(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    row = next(
        x
        for x in ref["pairs"]
        if (x["variant"], x["seed"], x["role"]) == ("A", 101, "class")
    )
    row["metrics"]["like"]["delta"] = None
    c = cross(w, r, ref)
    assert c["verdict"] == "comparable"
    cell = variant(c["between_checkpoints"], "A")
    assert cell["by_seed"][101] == dict(likeness=-0.5, plain=None, separation=None)
    assert cell["by_seed"][102]["plain"] == -2.0
    assert cell["mean"] == dict(likeness=-0.5, plain=None, separation=None)
    assert variant(c["within_checkpoint"], "A")["reference"]["mean"]["plain"] is None
    assert c["missing_scores"] == ["Variant A seed 101: no plain score in reference"]


def test_reordered_variants_match_by_changes(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    relabel = {"A": "C", "B": "A", "C": "B"}
    ref["plan"]["variants"] = {
        relabel[k]: v for k, v in reversed(ref["plan"]["variants"].items())
    }
    for row in ref["pairs"]:
        row["variant"] = relabel[row["variant"]]
    c = cross(w, r, ref)
    assert c["verdict"] == "comparable" and c["mismatches"] == []
    a = variant(c["between_checkpoints"], "A")
    assert a["reference_variant"] == "C"
    assert a["by_seed"][101] == dict(likeness=-0.5, plain=-2.0, separation=1.5)


def test_missing_variant_is_named(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    del ref["plan"]["variants"]["C"]
    ref["pairs"] = [x for x in ref["pairs"] if x["variant"] != "C"]
    c = cross(w, r, ref)
    assert c["verdict"] == "comparable"
    assert c["mismatches"] == ["Variant C (0.5 on 1 block) missing in reference"]
    assert [x["variant"] for x in c["between_checkpoints"]] == ["A", "B"]


@pytest.mark.parametrize(
    "field, value, message",
    [
        (
            "model_choices",
            dict(render_choice="full", follow_ck="", follow_look="", follow_turbo=""),
            "Model choices differ",
        ),
        ("render_settings", "0" * 64, "Render settings differ"),
        ("width", 512, "Image sizes differ"),
        ("class_prompt", "woman", "Class prompts differ"),
    ],
)
def test_settings_drift_is_inconclusive(sweeps, field, value, message):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"][field] = value
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive" and message in c["mismatches"]
    assert c["between_checkpoints"] == [] and "proposal" in c
    assert c["within_checkpoint"]
    assert "woman" not in json.dumps(c)


def test_legacy_record_without_settings_is_inconclusive(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    del ref["plan"]["render_settings"]
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive"
    assert (
        "Render settings of the reference sweep unknown in a legacy record"
        in c["mismatches"]
    )
    assert c["proposal"].startswith("Re-run the reference sweep")


def test_different_face_model_is_inconclusive(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    for row in ref["pairs"]:
        row["metrics"]["embedder"] = "other"
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive"
    assert "Different face models" in c["mismatches"]


def test_reference_policy_and_photos(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["training_references"] = False
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive"
    assert (
        "The reference sweep is not scored on its run's three training photos"
        in c["mismatches"]
    )
    assert "Training reference photos differ between the runs" not in c["mismatches"]
    stamps = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 6], [1, 2, 3, 4, 7]]
    c = compare_sweeps(
        dict(r, experiment_id="exp-x"),
        dict(other_checkpoint(r), experiment_id="exp-y"),
        photos=(stamps, stamps[:2] + [[9, 9, 9, 9, 9]]),
    )
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    assert c["mismatches"] == ["Training reference photos differ between the runs"]
    assert "proposal" in c


def test_incomplete_and_damaged_reference_are_refused(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["state"] = "partial"
    c = cross(w, r, ref)
    assert c["verdict"] == "refused"
    assert c["refused"] == ["The reference sweep is partial, not complete."]
    assert "between_checkpoints" not in c
    ref = other_checkpoint(r)
    pair = w.store.get("pair", ref["pairs"][0]["pair"])
    broken = "pair-" + uuid.uuid4().hex[:24]
    w.store.put(broken, dict(pair, sha256=[pair["sha256"][0], "0" * 64]))
    ref["pairs"][0]["pair"] = broken
    c = cross(w, r, ref)
    assert c["verdict"] == "refused"
    assert c["refused"] == ["The reference sweep has 1 missing or corrupt snapshot(s)."]


def test_same_checkpoint_and_non_sweep_are_refused(sweeps):
    f, w, r = sweeps
    exp = r["experiment_id"]
    c = w.score_experiment(exp, exp)["cross_checkpoint"]
    assert c["refused"] == ["Both sweeps use the same checkpoint."]
    renamed = copy.deepcopy(r)
    renamed["plan"]["checkpoint"] = OTHER_CHECKPOINT
    assert cross(w, r, renamed)["refused"] == ["Both sweeps use the same checkpoint."]
    studio = other_checkpoint(r)
    studio["plan"]["operation"] = "studio"
    assert cross(w, r, studio)["refused"] == [
        "The reference experiment is not a sweep."
    ]


def test_zero_strength_variant_is_labeled_diagnostic(sweeps):
    f, w, r = sweeps
    current = copy.deepcopy(r)
    current["plan"]["variants"]["C"] = {"a": 0.0}
    ref = other_checkpoint(current)
    c = compare_sweeps(current, dict(ref, experiment_id="exp-y"))
    assert c["verdict"] == "comparable"
    zero = variant(c["within_checkpoint"], "C")
    assert zero["note"] == DIAGNOSTIC and zero["changes"] == "0 on 1 block"
    assert variant(c["between_checkpoints"], "C")["note"] == DIAGNOSTIC
    assert "note" not in variant(c["within_checkpoint"], "A")


def with_variants(record, variants):
    """The record with new change sets under the existing labels A, B and C."""
    out = copy.deepcopy(record)
    out["plan"]["variants"] = variants
    return out


def direct(current, reference, **kw):
    return compare_sweeps(
        dict(current, experiment_id="exp-x"),
        dict(reference, experiment_id="exp-y"),
        **kw,
    )


def test_key_order_int_float_and_signed_zero_match(sweeps):
    f, w, r = sweeps
    current = with_variants(
        r, {"A": {"a": 1}, "B": {"a": 0.8, "b": 0.5}, "C": {"a": 0}}
    )
    ref = with_variants(
        other_checkpoint(r),
        {"A": {"a": 1.0}, "B": {"b": 0.5, "a": 0.8}, "C": {"a": -0.0}},
    )
    c = direct(current, ref)
    assert c["verdict"] == "comparable" and c["mismatches"] == []
    assert [x["reference_variant"] for x in c["between_checkpoints"]] == ["A", "B", "C"]
    assert variant(c["within_checkpoint"], "B")["changes"] == "0.5–0.8 on 2 blocks"
    zero = variant(c["within_checkpoint"], "C")
    assert zero["note"] == DIAGNOSTIC and zero["changes"] == "0 on 1 block"


def test_same_strength_on_other_blocks_does_not_match(sweeps):
    f, w, r = sweeps
    ref = with_variants(
        other_checkpoint(r), {"A": {"b": 0.9}, "B": {"b": 0.8}, "C": {"b": 0.5}}
    )
    c = direct(r, ref)
    assert c["verdict"] == "inconclusive"
    assert "No variant matches by block IDs and strengths" in c["mismatches"]
    assert "Variant A (0.9 on 1 block) missing in reference" in c["mismatches"]
    assert "Reference variant A (0.9 on 1 block) missing in current" in c["mismatches"]
    assert c["within_checkpoint"] == [] and c["between_checkpoints"] == []
    assert "proposal" in c


def test_extra_reference_variant_is_named(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["variants"]["D"] = {"a": 0.7}
    ref["pairs"] += [
        dict(row, variant="D") for row in ref["pairs"] if row["variant"] == "A"
    ]
    c = cross(w, r, ref)
    assert c["verdict"] == "comparable"
    assert c["mismatches"] == [
        "Reference variant D (0.7 on 1 block) missing in current"
    ]
    assert len(c["between_checkpoints"]) == 3


@pytest.mark.parametrize("side", ["current", "reference"])
def test_duplicate_change_sets_are_blocking(sweeps, side):
    f, w, r = sweeps
    twins = {"A": {"a": 0.9}, "B": {"a": 0.8}, "C": {"a": 0.8}}
    current, ref = r, other_checkpoint(r)
    if side == "current":
        current = with_variants(r, twins)
    else:
        ref = with_variants(ref, twins)
    c = direct(current, ref)
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    assert f"The {side} sweep has variants with identical changes" in c["mismatches"]


def test_sweep_blocks_folds_signed_zero(sweeps):
    f, w, r = sweeps
    ck = r["plan"]["checkpoint"]
    with pytest.raises(Problem, match="distinct"):
        w.sweep_blocks(
            ck, "token person", "person", [101], [{"a": 0.0}, {"a": -0.0}], 256, 256
        )


def test_empty_variant_is_guarded(sweeps):
    f, w, r = sweeps
    current = with_variants(r, {"A": {"a": 0.9}, "B": {"a": 0.8}, "C": {}})
    c = direct(current, other_checkpoint(r))
    assert c["verdict"] == "inconclusive"
    assert "The current sweep has variant(s) C with no changes" in c["mismatches"]
    assert "Variant C (no changes) missing in reference" in c["mismatches"]
    assert all("note" not in x for x in c["within_checkpoint"])


@pytest.mark.parametrize(
    "sides, start",
    [
        (["reference"], "Re-run the reference sweep"),
        (["current"], "Re-run the current sweep"),
        (["current", "reference"], "Re-run both sweeps"),
    ],
)
def test_explicit_null_settings_are_unknown(sweeps, sides, start):
    f, w, r = sweeps
    records = dict(current=copy.deepcopy(r), reference=other_checkpoint(r))
    for side in sides:
        records[side]["plan"]["render_settings"] = None
        records[side]["plan"]["model_choices"] = None
    c = direct(records["current"], records["reference"])
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    for side in sides:
        assert (
            f"Render settings of the {side} sweep unknown in a legacy record"
            in (c["mismatches"])
        )
    assert not any("differ" in m for m in c["mismatches"])
    assert c["proposal"].startswith(start)
    if sides == ["current"]:
        assert r["plan"]["checkpoint"] in c["proposal"]


def test_legacy_training_references_are_unknown(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    del ref["plan"]["training_references"]
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive"
    assert (
        "Training references of the reference sweep unknown in a legacy record"
        in c["mismatches"]
    )
    assert not any("three training photos" in m for m in c["mismatches"])


def stored_refs(w, r, stamps):
    keys = []
    for h, s in zip(r["plan"]["references"], stamps, strict=True):
        body = dict(w.store.get("ref", h))
        if s is ...:
            body.pop("stamp", None)
        else:
            body["stamp"] = s
        key = "ref-" + uuid.uuid4().hex[:24]
        w.store.put(key, body)
        keys.append(key)
    return keys


def test_different_training_photos_are_blocking(sweeps):
    f, w, r = sweeps
    assert len(r["plan"]["references"]) == 3
    ref = other_checkpoint(r)
    ref["plan"]["references"] = stored_refs(w, r, [[9, 9, 9, 9, i] for i in range(3)])
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    assert c["mismatches"] == ["Training reference photos differ between the runs"]
    assert c["proposal"].startswith("Re-run the reference sweep")


@pytest.mark.parametrize("bad", [..., None, "stamp", [], [True, 1], {"a": 1}])
def test_unverifiable_training_photos_are_blocking(sweeps, bad):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    good = [w.store.get("ref", h)["stamp"] for h in r["plan"]["references"]]
    ref["plan"]["references"] = stored_refs(w, r, [bad, *good[1:]])
    c = cross(w, r, ref)
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    assert c["mismatches"] == ["Training photos of the reference sweep unverifiable"]


def test_unknown_reference_handles_never_raise(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["references"] = ["ref-" + "0" * 24, "ckpt-" + "0" * 24, 7]
    c = cross(w, r, ref)
    assert c["mismatches"] == ["Training photos of the reference sweep unverifiable"]
    ref["state"] = "partial"
    assert cross(w, r, ref)["verdict"] == "refused"


def test_photo_stamps_read_only_after_refusals(sweeps):
    f, w, r = sweeps
    calls = []
    ref = dict(other_checkpoint(r), state="failed")
    c = direct(r, ref, photos=lambda: calls.append(1) or ([], []))
    assert c["verdict"] == "refused" and calls == []


def test_photo_check_skipped_when_a_side_fails_the_policy(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["training_references"] = False
    c = direct(r, ref, photos=lambda: pytest.fail("stamps read"))
    assert c["mismatches"] == [
        "The reference sweep is not scored on its run's three training photos"
    ]


@pytest.mark.parametrize("kind", ["ckpt", "pair", "plan", "ref"])
def test_wrong_handle_kinds_raise(sweeps, kind):
    f, w, r = sweeps
    with pytest.raises(Problem, match="Wrong handle type"):
        w.score_experiment(r["experiment_id"], f"{kind}-" + "0" * 24)


def test_unknown_experiment_handle_raises(sweeps):
    f, w, r = sweeps
    with pytest.raises(Problem, match="Unknown handle"):
        w.score_experiment(r["experiment_id"], "exp-" + "0" * 24)


def test_royale_reference_is_refused(sweeps):
    f, w, r = sweeps
    royale = dict(plan=dict(operation="royale"), state="complete", pairs=[])
    c = w.score_experiment(r["experiment_id"], store(w, royale))["cross_checkpoint"]
    assert c["verdict"] == "refused"
    assert c["refused"] == ["The reference experiment is not a sweep."]


def test_incomplete_and_damaged_current_are_refused(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    c = direct(dict(r, state="partial"), ref)
    assert c["refused"] == ["The current sweep is partial, not complete."]
    c = direct(r, ref, damaged_current=2)
    assert c["refused"] == ["The current sweep has 2 missing or corrupt snapshot(s)."]


def test_output_holds_no_state_path(sweeps):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["seeds"] = [101, 103]
    text = json.dumps(cross(w, r, ref))
    assert str(w.store.root) not in text and str(f.root) not in text
    assert "dataset" not in text and ".png" not in text


def test_within_carries_rank_variants_exclusions(sweeps):
    f, w, r = sweeps
    c = cross(w, r, other_checkpoint(r))
    excluded = w.rank_variants(r["experiment_id"])["excluded"]
    for row in c["within_checkpoint"]:
        assert row["current"]["excluded"] == excluded.get(row["variant"])
        assert "excluded" in row["reference"]
    ref = other_checkpoint(r)
    for row in ref["pairs"]:
        row["metrics"]["like"]["delta"] = -0.1
    c = cross(w, r, ref)
    assert {x["reference"]["excluded"] for x in c["within_checkpoint"]} == {
        "Exceeded likeness loss limit"
    }


def legacy(w, r, checkpoint):
    """r as a legacy record: no training_references, three refs scoped to checkpoint."""
    out = copy.deepcopy(r)
    del out["plan"]["training_references"]
    keys = []
    for h in r["plan"]["references"]:
        key = "ref-" + uuid.uuid4().hex[:24]
        w.store.put(key, dict(w.store.get("ref", h), checkpoint=checkpoint))
        keys.append(key)
    out["plan"]["references"] = keys
    return out


def test_legacy_sweeps_carry_rank_variants_exclusions(sweeps):
    f, w, r = sweeps
    current = store(w, legacy(w, r, r["plan"]["checkpoint"]))
    ref = legacy(w, other_checkpoint(r), OTHER_CHECKPOINT)
    for row in ref["pairs"]:
        row["metrics"]["like"]["delta"] = -0.1
    reference = store(w, ref)
    report = w.score_experiment(current, reference)
    assert report["ranking_available"]
    c = report["cross_checkpoint"]
    assert c["verdict"] == "inconclusive"
    ours = w.rank_variants(current)["excluded"]
    theirs = w.rank_variants(reference)["excluded"]
    assert "Unverified sweep" not in ours.values() and len(ours) < 3
    assert set(theirs.values()) == {"Exceeded likeness loss limit"}
    for row in c["within_checkpoint"]:
        assert row["current"]["excluded"] == ours.get(row["variant"])
        assert row["reference"]["excluded"] == theirs.get(row["reference_variant"])


def test_storeless_compare_treats_legacy_as_unverified(sweeps):
    f, w, r = sweeps
    current = copy.deepcopy(r)
    del current["plan"]["training_references"]
    c = direct(current, other_checkpoint(r))
    assert {x["current"]["excluded"] for x in c["within_checkpoint"]} == {
        "Unverified sweep"
    }


@pytest.mark.parametrize(
    "refs",
    [
        ["ref-" + "0" * 24, "ckpt-" + "0" * 24, 7],
        [None, {"a": 1}, "ref-" + "0" * 24],
        ["ref-" + "0" * 24],
    ],
)
def test_legacy_current_with_bad_refs_never_raises(sweeps, refs):
    f, w, r = sweeps
    current = copy.deepcopy(r)
    del current["plan"]["training_references"]
    current["plan"]["references"] = refs
    key = store(w, current)
    report = w.score_experiment(key, store(w, other_checkpoint(r)))
    assert not report["ranking_available"]
    assert (
        "Identity ranking requires the run's three training photos."
        in (report["warnings"])
    )
    c = report["cross_checkpoint"]
    assert c["verdict"] == "inconclusive"
    assert {x["current"]["excluded"] for x in c["within_checkpoint"]} == {
        "Unverified sweep"
    }


@pytest.mark.parametrize("state", ["partial", "failed"])
def test_incomplete_reference_with_missing_pair_is_refused(sweeps, state):
    f, w, r = sweeps
    ref = dict(other_checkpoint(r), state=state)
    ref["pairs"][0]["pair"] = "pair-" + "0" * 24
    c = cross(w, r, ref)
    assert c["verdict"] == "refused"
    assert c["refused"] == [f"The reference sweep is {state}, not complete."]


@pytest.mark.parametrize(
    "variants, message",
    [
        (
            {"A": {"a": 0.9}, "B": {"a": 0.8}, "C": {}},
            "The current sweep has variant(s) C with no changes",
        ),
        (
            {"A": {"a": 0.9}, "B": {"a": 0.9}, "C": {"a": 0.5}},
            "The current sweep has variants with identical changes",
        ),
    ],
)
def test_current_rerun_copies_the_reference_sweep(sweeps, variants, message):
    f, w, r = sweeps
    ref = other_checkpoint(r)
    ref["plan"]["seeds"] = [102, 101]
    c = direct(with_variants(r, variants), ref)
    assert message in c["mismatches"]
    p = c["proposal"]
    assert p.startswith("Re-run the current sweep") and r["plan"]["checkpoint"] in p
    assert "with the reference sweep's trigger and class prompts" in p
    expected = "; ".join(f"{v:g} on 1 block" for v in (0.9, 0.8, 0.5))
    assert f"the same variants ({expected})" in p
    assert "no changes" not in p


@pytest.mark.parametrize("side", ["current", "reference"])
def test_unknown_face_model_names_its_side(sweeps, side):
    f, w, r = sweeps
    records = dict(current=copy.deepcopy(r), reference=other_checkpoint(r))
    records[side]["pairs"][0]["metrics"]["embedder"] = "other"
    c = direct(records["current"], records["reference"])
    assert c["verdict"] == "inconclusive" and c["between_checkpoints"] == []
    assert f"Unknown or mixed face models in the {side} sweep" in c["mismatches"]
    assert "Different face models" not in c["mismatches"]
    assert c["proposal"].startswith(f"Re-run the {side} sweep")


@pytest.mark.parametrize("side", ["current", "reference"])
@pytest.mark.parametrize(
    "reason",
    [
        "duplicate_case",
        "wrong_owner",
        "case_mismatch",
        "metrics_mismatch",
        "settings_mismatch",
        "invalid_snapshots",
        "missing_pair",
        "unexpected_case",
        "missing_case",
        "invalid_counts",
        "invalid_plan_cases",
    ],
)
def test_evidence_refusal_preserves_valid_cases(sweeps, side, reason):
    _, w, r = sweeps
    current = r["experiment_id"]
    reference = store(w, other_checkpoint(r))
    key = current if side == "current" else reference
    record = w.get_experiment(key)
    rows = record["pairs"]
    row = rows[0]
    data = w.store.get("pair", row["pair"])
    if reason == "duplicate_case":
        rows[0] = next(
            x
            for x in rows
            if x["variant"] == row["variant"]
            and x["role"] == row["role"]
            and x["seed"] != row["seed"]
        )
    elif reason == "missing_pair":
        row["pair"] = "pair-" + "0" * 24
    elif reason == "missing_case":
        rows.pop()
    elif reason == "unexpected_case":
        row["seed"] = []
    elif reason == "invalid_counts":
        record["completed"] -= 1
    elif reason == "invalid_plan_cases":
        record["plan"]["cases"].pop()
    elif reason == "metrics_mismatch":
        row["metrics"]["like"]["delta"] = 0
    else:
        if reason == "wrong_owner":
            data["experiment_id"] = reference if key == current else current
        elif reason == "case_mismatch":
            data["case"]["prompt"] = "private changed prompt"
        elif reason == "settings_mismatch":
            data["settings"]["overrides"] = {}
        elif reason == "invalid_snapshots":
            data["sha256"] = ["invalid"]
        row["pair"] = w.store.handle("pair", data)
    w.store.put(key, record)
    report = w.score_experiment(current, reference)
    c = report["cross_checkpoint"]
    assert c["verdict"] == "refused" and "between_checkpoints" not in c
    assert reason in {x["reason"] for x in c["evidence_issues"][side]}
    assert "private changed prompt" not in json.dumps(report)
    assert report["ranking_available"] == (side == "reference")
    assert not w.rank_variants(key)["ranking"]
    damaged = w.score_experiment(key)
    assert any(x["complete"] for x in damaged["scores"])
    if reason in ("duplicate_case", "missing_pair"):
        assert not variant(damaged["scores"], row["variant"])["complete"]
    with pytest.raises(Problem, match="validation"):
        w.comparison_grid(key, 101)


def test_missing_partial_current_pair_preserves_other_rows(sweeps):
    _, w, r = sweeps
    ref = store(w, other_checkpoint(r))
    r.update(state="partial", completed=2, pairs=r["pairs"][:2])
    r["pairs"][0]["pair"] = "pair-" + "0" * 24
    w.store.put(r["experiment_id"], r)
    result = w.score_experiment(r["experiment_id"], ref)
    assert [i["reason"] for i in result["evidence_issues"]] == ["missing_pair"]
    assert result["cross_checkpoint"]["verdict"] == "refused"
    assert result["reviewed"] is None
    assert sum(len(v) for s in result["scores"] for v in s["by_role"].values()) == 1
