"""The explanations reach the replies users read. Synthetic Fizgig only."""

import test_face_scoring
import test_royale
import test_trigger_results
from test_advisor import checkpoint
from test_face_scoring import KREA, PROMPTS, TRIGGERS, sets, subjects, with_values
from test_recommend_tool import ADVISED, CARRIER, GAIN
from test_royale import finish, plan
from test_trigger_results import CLEAN, LEAKY, STRONG, original, review, run
from test_visual_review import vote
from test_workbench import sweep

from fizgig_mcp.explain import FULL_QUALITY_TEST, explain

tour = test_royale.tour
scoring = test_face_scoring.scoring
lab = test_trigger_results.lab


def explained(row):
    return bool(row["meaning"]) and bool(row["next_test"])


def test_advisor_explains_findings_check_and_summary(tour):
    _, w, run_ = tour
    ck = checkpoint(w, run_)
    finish(w, plan(w, run_)["plan_id"])
    out = w.review_sample_prompts(ck, advisor=True)
    assert explained(out)
    assert all(map(explained, out["interpretation"]))
    assert FULL_QUALITY_TEST in out["interpretation"][0]["next_test"]
    summary = out["experiment_summary"]
    assert explained(summary)
    for part in ("signals", "unresolved"):
        assert summary[part] and all(map(explained, summary[part]))
    preview = next(s for s in summary["signals"] if s["source"] == "previews")
    assert FULL_QUALITY_TEST in preview["next_test"]


def test_reviewed_outcomes_are_explained(tour):
    _, w, run_ = tour
    ck = checkpoint(w, run_)
    rid = finish(w, plan(w, run_)["plan_id"])["experiment_id"]
    w.enabled.add("sweep")
    sid = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]
    for key, tool in ((rid, w.get_epoch_results), (sid, w.score_experiment)):
        entries = [vote(t) for t in tool(key)["visual_review"]["targets"]]
        tool(key, visual_reviews=entries, save_review="new")
    out = w.review_sample_prompts(ck, advisor=True, saved_only=True)
    summary = out["experiment_summary"]
    assert summary["worked"] and summary["failed"]
    assert all(map(explained, summary["worked"] + summary["failed"]))
    votes = [
        vote(t, decision="exclude", reasons=["artifact"])
        for t in w.get_epoch_results(rid)["visual_review"]["targets"]
    ]
    summary = w.review_sample_prompts(
        ck, advisor=True, saved_only=True, visual_reviews={rid: votes}
    )["experiment_summary"]
    assert all(map(explained, summary["excluded"])) and summary["excluded"]


def test_epoch_results_explain_every_epoch(tour):
    _, w, run_ = tour
    out = w.get_epoch_results(finish(w, plan(w, run_)["plan_id"])["experiment_id"])
    assert out["scores"] and all(map(explained, out["scores"]))


def test_sweep_scores_ranking_and_exclusions_are_explained(tour):
    _, w, run_ = tour
    ck = checkpoint(w, run_)
    w.enabled.add("sweep")
    key = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]
    assert all(map(explained, w.score_experiment(key)["scores"]))
    ranked = w.rank_variants(key)
    assert ranked["ranking"] and all(map(explained, ranked["ranking"]))
    assert ranked["excluded_explanations"].keys() == ranked["excluded"].keys()
    strict = w.score_experiment(key, reference_experiment=key)["cross_checkpoint"]
    assert strict["verdict"] == "refused" and explained(strict)


def test_follow_up_decision_is_explained_but_not_saved(tour):
    _, w, run_ = tour
    ck = checkpoint(w, run_)
    w.enabled.add("sweep")
    key = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]
    budget = dict(
        remaining_renders=0,
        total_seconds=0,
        elapsed_seconds=0,
        seconds_per_render=1,
        remaining_storage_mb=0,
    )
    first = w.rank_variants(key, follow_up=budget)
    assert first["decision"]["reason"] == "budget_exhausted"
    assert first["decision_explanation"] == explain("decision:budget_exhausted")
    again = w.rank_variants(key)
    assert again["last_decision"] == first["decision"]
    assert again["decision_explanation"] == first["decision_explanation"]


def test_trigger_test_explains_verdict_and_open_gates(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, LEAKY
    result = w.score_experiment(run(w, ck))
    found = original(result)
    assert found["verdict"] == "fail" and explained(found)
    not_passed = {k for k, v in found["gates"].items() if v != "pass"}
    assert found["gate_explanations"].keys() == not_passed
    lift = found["gate_explanations"]["plain_lift:class"]
    assert "without the trigger" in lift["meaning"]


def test_a_passed_screen_points_to_acceptance_without_declaring_victory(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    key = run(w, ck)
    votes = review(w.score_experiment(key))
    found = original(w.score_experiment(key, visual_reviews=votes))
    assert found["verdict"] == "pass" and found["gate_explanations"] == {}
    assert 'purpose="accept"' in found["next_test"]


def test_frozen_composition_and_epoch_choice_are_explained(lab):
    f, w, (early, late) = lab
    f.trigger, f.plain, f.frozen = STRONG, CLEAN, True
    result = w.score_experiment(run(w, early, late))
    found = original(result)
    assert len(found["warning_explanations"]) == len(found["warnings"]) >= 1
    assert explained(result["choice"])


def test_two_subject_sets_are_explained(scoring):
    w, _, renders, _, _ = scoring
    out = w.score_two_subjects(subjects(renders), sets(renders))
    couple, solo = (g["findings"] for g in out["sets"])
    assert [r["kind"] for r in couple] == [
        "likeness_match",
        "likeness_match",
        "faces_distinct",
    ]
    assert [r["kind"] for r in solo] == ["bleed", "bleed"]
    assert all(map(explained, couple + solo))


def test_turbo_previews_never_settle_a_two_subject_finding(scoring, monkeypatch):
    w, run_, renders, _, _ = scoring
    with_values(w, monkeypatch, dict(SAMPLE_PROMPT=PROMPTS, **TRIGGERS, **KREA))
    out = w.score_two_subjects(subjects(renders), run=run_)
    rows = out["previews"]["findings"]
    assert {r["kind"] for r in rows} >= {"likeness_match", "bleed"}
    assert all(FULL_QUALITY_TEST in r["next_test"] for r in rows)
    assert all(r["epochs"] == [1, 2, 3, 4] for r in rows)


def test_block_advice_is_explained(lab):
    f, w, (ck, _) = lab
    f.profile_report([ADVISED, CARRIER], GAIN)
    rows = w.recommend_adjustments(ck)["checks"]
    assert rows and all(map(explained, rows))


def test_run_comparison_is_explained(tour):
    _, w, run_ = tour
    items = w.list_checkpoints(run_)["items"]
    out = w.review_sample_prompts(
        items[0]["checkpoint"], advisor=True, compare_to=items[1]["checkpoint"]
    )
    assert explained(out["training_comparison"])
