"""Summary decisions use the same evidence as the detail tools."""

import json

import pytest
import test_royale
from test_advisor import checkpoint
from test_royale import finish, plan
from test_visual_review import vote
from test_workbench import sweep

from fizgig_mcp.client import Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader

tour = test_royale.tour


def test_offline_combines_reviewed_results_without_mutation(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    w.enabled.add("sweep")
    s = finish(w, sweep(w, ck)["plan_id"])
    rid, sid = r["experiment_id"], s["experiment_id"]
    for key, tool in ((rid, w.get_epoch_results), (sid, w.score_experiment)):
        entries = [vote(t) for t in tool(key)["visual_review"]["targets"]]
        tool(key, visual_reviews=entries, save_review="new")
    reader = Workbench(w.client, SnapshotReader(w.client.url))
    reader.api = lambda *a, **kw: pytest.fail("offline advisor called Fizgig")
    original = w.store.database.read_bytes()
    out = reader.review_sample_prompts(ck, advisor=True, saved_only=True)
    summary = out["experiment_summary"]
    assert summary["scope"] == "saved_only" and summary["verdict"] == "mixed"
    assert summary["next_check"] == out["next_check"]
    assert {x["variant"] for x in summary["worked"]} == {"A", "B"}
    assert {x["experiment_id"] for x in summary["failed"]} == {rid, sid}
    assert not summary["unresolved"]
    assert w.store.database.read_bytes() == original
    assert str(f.root) not in json.dumps(out) and "token" not in json.dumps(out)
    assert out["observations"]["sample_prompts"] is None
    with pytest.raises(Problem, match="advisor mode"):
        reader.review_sample_prompts(ck, saved_only=True)


def test_raw_and_excluded_never_become_wins(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    key = r["experiment_id"]
    original = w.review_sample_prompts(ck, advisor=True)["experiment_summary"]
    assert (
        original["verdict"] == "insufficient_evidence"
        and original["unresolved"][0]["status"] == "unreviewed"
    )
    assert {x["source"] for x in original["signals"]} == {"training", "previews"}
    votes = [
        vote(t, decision="exclude", reasons=["artifact"])
        for t in w.get_epoch_results(key)["visual_review"]["targets"]
    ]
    summary = w.review_sample_prompts(
        ck, advisor=True, saved_only=True, visual_reviews={key: votes}
    )["experiment_summary"]
    assert summary["excluded"][0]["experiment_id"] == key
    assert not summary["failed"] and not summary["worked"] and not summary["unresolved"]
    (f.folder / "ref0.png").write_bytes(b"changed")
    changed = w.review_sample_prompts(ck, advisor=True, saved_only=True)[
        "experiment_summary"
    ]
    assert changed["unresolved"][0]["status"] == "reference_mismatch"


def test_conflicting_scenes_and_partial_studio(tour):
    _, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    key = r["experiment_id"]
    r["batches"][0]["images"][0]["points"] = 80
    w.store.put(key, r)
    reviews = [vote(t) for t in w.get_epoch_results(key)["visual_review"]["targets"]]
    summary = w.review_sample_prompts(ck, advisor=True, visual_reviews={key: reviews})[
        "experiment_summary"
    ]
    assert summary["verdict"] == "mixed"
    assert summary["worked"][0]["scenes"] == summary["failed"][0]["scenes"] == 1
    w.enabled.add("sweep")
    eid = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]
    votes = [vote(t) for t in w.score_experiment(eid)["visual_review"]["targets"]]
    votes[0].update(decision="exclude", reasons=["artifact"])
    summary = w.review_sample_prompts(
        ck, advisor=True, saved_only=True, visual_reviews={eid: votes}
    )["experiment_summary"]
    assert not summary["worked"] and not summary["failed"]
    assert any(i["status"] == "needs_second_seed" for i in summary["unresolved"])
