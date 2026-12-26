"""Review memory is opt-in, local and independent from raw experiment records."""

import json

import pytest
import test_royale
from test_advisor import checkpoint
from test_royale import finish, plan
from test_visual_review import vote
from test_workbench import sweep

from fizgig_mcp.client import Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader, Store

tour = test_royale.tour


@pytest.fixture
def comparison(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    screen = finish(w, plan(w, run)["plan_id"])
    record = finish(
        w, w.plan_finalists(screen["experiment_id"], epochs=[1, 4])["plan_id"]
    )
    exp = record["experiment_id"]
    for batch in record["batches"][1::2]:
        batch["images"][0]["points"] = 60
    record["batches"][1]["images"][0]["points"] = 3
    w.store.put(exp, record)
    a, b, c = w.get_epoch_results(exp)["visual_review"]["targets"]
    votes = [
        vote(a, decision="exclude", reasons=["cropped_face"]),
        vote(b),
        vote(c, source="human"),
    ]
    return f, w, ck, exp, votes


def find(result, exp):
    return next(
        row
        for row in result["observations"]["experiments"]
        if row["experiment_id"] == exp
    )


def test_memory_restarts_and_temporary_replay(comparison):
    f, w, ck, exp, votes = comparison
    posts = len(f.posts)
    raw = w.get_epoch_results(exp)
    record = w.get_experiment(exp)
    before = w.store.database.read_bytes()
    assert (
        exp in w.review_sample_prompts(ck, advisor=True)["next_check"]["experiment_ids"]
    )
    temporary = w.review_sample_prompts(ck, advisor=True, visual_reviews={exp: votes})
    assert find(temporary, exp)["review_source"] == "temporary"
    assert exp not in temporary["next_check"]["experiment_ids"]
    assert w.store.database.read_bytes() == before
    assert w.get_epoch_results(exp) == raw
    saved = w.get_epoch_results(exp, visual_reviews=votes, save_review="new")
    assert saved["scores"] == raw["scores"] and saved["frontier"] == raw["frontier"]
    assert saved["review_memory"]["status"] == "saved"
    w = Workbench(w.client, SnapshotReader(w.client.url))
    assert w.get_epoch_results(exp) == saved
    report = w.review_sample_prompts(ck, advisor=True)
    row = find(report, exp)
    assert row["review_source"] == "saved" and row["status"] == "reviewed"
    assert row["flagged_pairs"] == [1] and not row["pending_flags"]
    assert row["review"]["exclude"] == [1]
    assert row["raw_separation"] == -1 and row["reviewed_separation"] == -20
    assert not row["scene_reversal"] and row["negative_scenes"] == 2
    assert exp not in report["next_check"]["experiment_ids"]
    assert "cropped_face" not in json.dumps(report)
    assert w.get_experiment(exp) == record and len(f.posts) == posts


def test_revision_and_replacement(comparison):
    _, w, ck, exp, votes = comparison

    def save(entries, expected):
        return w.get_epoch_results(exp, visual_reviews=entries, save_review=expected)

    rev = save(votes, "new")["review_memory"]["revision"]
    with pytest.raises(Problem, match="revision"):
        save(votes[:1], "new")
    w2 = Workbench(w.client, Store(w.client.url))
    changed = w2.get_epoch_results(exp, visual_reviews=votes[:1], save_review=rev)
    assert changed["review_memory"]["revision"] != rev
    with pytest.raises(Problem, match="revision"):
        save(votes, rev)
    assert w.get_epoch_results(exp) == changed
    report = w.review_sample_prompts(ck, advisor=True)
    row = find(report, exp)
    assert row["review"]["unreviewed"] == [2, 3] and row["pending_flags"] == []
    assert "unreviewed" in report["next_check"]["test"]


def test_disputed_and_uncertain(comparison):
    _, w, ck, exp, votes = comparison
    a, b, c = votes
    entries = [
        a,
        dict(a, decision="accept", source="human", reasons=["checked"]),
        dict(b, confidence="low"),
        c,
    ]
    w.get_epoch_results(exp, visual_reviews=entries, save_review="new")
    result = w.review_sample_prompts(ck, advisor=True)
    row = find(result, exp)
    assert row["review"]["disputed"] == [1] and row["review"]["uncertain"] == [2]
    assert row["pending_flags"] == [1]
    assert (
        row["status"] == "review_required"
        and "disputed" in result["next_check"]["test"]
    )
    all_out = [dict(v, decision="exclude", reasons=["artifact"]) for v in votes]
    result = w.review_sample_prompts(ck, advisor=True, visual_reviews={exp: all_out})
    assert find(result, exp)["status"] == "excluded"
    assert find(result, exp)["reviewed_separation"] is None
    assert exp not in result["next_check"]["experiment_ids"]


def test_stale_and_damaged(comparison):
    _, w, ck, exp, votes = comparison
    w.get_epoch_results(exp, visual_reviews=votes, save_review="new")
    r = w.get_experiment(exp)
    r["batches"][1]["images"][0]["points"] = 5
    w.store.put(exp, r)
    current = w.get_epoch_results(exp)
    assert current["review_memory"]["status"] == "stale" and current["reviewed"] is None
    report = w.review_sample_prompts(ck, advisor=True)
    assert find(report, exp)["review_source"] == "stale"
    assert "Refresh" in report["next_check"]["test"]
    with pytest.raises(Problem, match="stale"):
        w.review_sample_prompts(ck, advisor=True, visual_reviews={exp: votes})
    r["batches"][1]["images"][0]["points"] = 3
    w.store.put(exp, r)
    (w.store.root / (r["batches"][0]["images"][0]["sha256"] + ".png")).unlink()
    assert w.get_epoch_results(exp)["review_memory"]["status"] == "unavailable"
    assert find(w.review_sample_prompts(ck, advisor=True), exp)["status"] == "damaged"


def test_reject_invalid_and_legacy_writes(comparison):
    _, w, ck, exp, votes = comparison
    with pytest.raises(Problem):
        w.get_epoch_results(exp, reviewed_pairs=[1], save_review="new")
    with pytest.raises(Problem):
        w.get_epoch_results(
            exp, visual_reviews=votes, preview_batch=1, save_review="new"
        )
    with pytest.raises(Problem):
        w.review_sample_prompts(
            ck, advisor=True, visual_reviews={"exp-" + "f" * 32: votes}
        )
    with pytest.raises(Problem):
        w.review_sample_prompts(ck, visual_reviews={exp: votes})
    assert w.get_epoch_results(exp)["review_memory"]["status"] == "none"


def test_studio_memory_preserves_matched_seeds_and_raw_ranking(tour):
    _, w, run = tour
    ck = checkpoint(w, run)
    w.enabled.add("sweep")
    exp = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]
    raw = w.score_experiment(exp)
    rank = w.rank_variants(exp)
    votes = [vote(t) for t in raw["visual_review"]["targets"]]
    votes[0].update(decision="exclude", reasons=["artifact"])
    saved = w.score_experiment(exp, visual_reviews=votes, save_review="new")
    assert saved["reviewed"]["seeds"] == [102] and raw["scores"] == saved["scores"]
    w = Workbench(w.client, Store(w.client.url))
    assert w.score_experiment(exp) == saved and w.rank_variants(exp) == rank
    report = w.review_sample_prompts(ck, advisor=True)
    row = find(report, exp)
    assert row["status"] == "reviewed" and row["reviewed_seeds"] == [102]
    assert row["reviewed_best_mean_separation_change"] == 6
    assert exp not in report["next_check"]["experiment_ids"]
