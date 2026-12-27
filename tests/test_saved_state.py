"""Saved local state that is broken, foreign or changed must not block plain reads,
must stay replaceable and must never enable a stale submission."""

import json
import sqlite3
from contextlib import closing

import pytest
import test_crosscheck
import test_review_memory
import test_royale
import test_workbench
from test_adaptive import BUDGET, decide
from test_visual_review import vote

from fizgig_mcp import adaptive
from fizgig_mcp.client import Problem, Uncertain, digest
from fizgig_mcp.review import revision
from fizgig_mcp.store import StorageError

lab = test_workbench.lab
sweeps = test_crosscheck.sweeps
tour = test_royale.tour
comparison = test_review_memory.comparison
FOREIGN = "view-" + "0" * 24


def raw_put(store, key, text):
    with closing(sqlite3.connect(store.database)) as db, db:
        db.execute(
            "INSERT INTO records(id,body) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
            (key, text),
        )


def raw_get(store, key):
    with closing(sqlite3.connect(store.database)) as db:
        row = db.execute("SELECT body FROM records WHERE id=?", (key,)).fetchone()
    return row and row[0]


def studio_votes(w, exp):
    return [vote(t) for t in w.score_experiment(exp)["visual_review"]["targets"]]


def foreign_id(body):
    body["visual_reviews"][0]["evidence_id"] = FOREIGN
    body["votes_digest"] = digest(body["visual_reviews"])
    return json.dumps(body)


def unsigned_edit(body):
    body["visual_reviews"][0]["decision"] = "exclude"
    return json.dumps(body)


def invalid_entry(body):
    body["visual_reviews"][0]["decision"] = "maybe"
    body["votes_digest"] = digest(body["visual_reviews"])
    return json.dumps(body)


def duplicate_source(body):
    body["visual_reviews"].append(dict(body["visual_reviews"][0]))
    body["votes_digest"] = digest(body["visual_reviews"])
    return json.dumps(body)


def truncated(body):
    return json.dumps(body)[:-7]


TAMPERING = [foreign_id, unsigned_edit, invalid_entry, duplicate_source, truncated]


@pytest.mark.parametrize("tamper", TAMPERING)
def test_studio_saved_review_tampering_degrades_and_stays_replaceable(sweeps, tamper):
    _, w, r = sweeps
    exp = r["experiment_id"]
    raw = w.score_experiment(exp)
    ranked = w.rank_variants(exp)["ranking"]
    votes = studio_votes(w, exp)
    w.score_experiment(exp, visual_reviews=votes, save_review="new")
    key = "reviews-" + exp
    text = tamper(json.loads(raw_get(w.store, key)))
    raw_put(w.store, key, text)
    current = w.score_experiment(exp)
    memory = current["review_memory"]
    assert memory["status"] == "stale" and memory["revision"].startswith("rev-")
    assert current["reviewed"] is None and current["scores"] == raw["scores"]
    assert w.rank_variants(exp)["ranking"] == ranked
    with pytest.raises(Problem, match="revision"):
        w.score_experiment(exp, visual_reviews=votes, save_review="new")
    replaced = w.score_experiment(
        exp, visual_reviews=votes, save_review=memory["revision"]
    )
    assert replaced["review_memory"]["status"] == "saved"
    assert w.score_experiment(exp)["review_memory"]["status"] == "saved"


@pytest.mark.parametrize("tamper", [foreign_id, truncated])
def test_royale_saved_review_tampering_degrades_and_stays_replaceable(
    comparison, tamper
):
    _, w, _, exp, votes = comparison
    raw = w.get_epoch_results(exp)
    w.get_epoch_results(exp, visual_reviews=votes, save_review="new")
    key = "reviews-" + exp
    raw_put(w.store, key, tamper(json.loads(raw_get(w.store, key))))
    current = w.get_epoch_results(exp)
    memory = current["review_memory"]
    assert memory["status"] == "stale" and memory["revision"].startswith("rev-")
    assert current["reviewed"] is None and current["scores"] == raw["scores"]
    replaced = w.get_epoch_results(
        exp, visual_reviews=votes, save_review=memory["revision"]
    )
    assert replaced["review_memory"]["status"] == "saved"


def test_unreadable_review_revision_is_deterministic(sweeps):
    _, w, r = sweeps
    exp = r["experiment_id"]
    raw_put(w.store, "reviews-" + exp, "{not json")
    first = w.score_experiment(exp)["review_memory"]
    assert first == dict(status="stale", revision=revision("{not json"))
    assert w.score_experiment(exp)["review_memory"] == first


def test_lost_update_between_read_and_save(sweeps, monkeypatch):
    _, w, r = sweeps
    exp = r["experiment_id"]
    votes = studio_votes(w, exp)
    first = w.score_experiment(exp, visual_reviews=votes, save_review="new")
    rev = first["review_memory"]["revision"]
    before = raw_get(w.store, "reviews-" + exp)
    original = w.store.save_reviews

    def racing(experiment_id, body, expected):
        changed = w.store.get("exp", experiment_id)
        changed["note"] = "concurrent writer"
        w.store.put(experiment_id, changed)
        return original(experiment_id, body, expected)

    monkeypatch.setattr(w.store, "save_reviews", racing)
    with pytest.raises(Problem, match="Experiment changed"):
        w.score_experiment(exp, visual_reviews=votes[:1], save_review=rev)
    assert raw_get(w.store, "reviews-" + exp) == before


def corrupt_body(w, exp, d):
    raw_put(w.store, d["decision_id"], json.dumps(dict(d, reason="tampered")))


def missing_row(w, exp, d):
    w.store.put("latest-" + exp[4:], dict(decision_id="decision-" + "0" * 24))


def foreign_decision(w, exp, d):
    entry = json.loads(raw_get(w.store, d["decision_id"]))
    entry["experiment_id"] = "exp-" + "f" * 32
    key = w.store.handle("decision", entry)
    w.store.put("latest-" + exp[4:], dict(decision_id=key))


def unreadable(w, exp, d):
    raw_put(w.store, d["decision_id"], "{")


@pytest.mark.parametrize(
    "breakage", [corrupt_body, missing_row, foreign_decision, unreadable]
)
def test_broken_decision_keeps_plain_ranking_and_refuses_submission(sweeps, breakage):
    f, w, r = sweeps
    exp = r["experiment_id"]
    plain = w.rank_variants(exp)
    d = decide(w, r)
    assert d["action"] == "preview"
    breakage(w, exp, d)
    result = w.rank_variants(exp)
    assert result["last_decision"] == dict(status="invalid")
    assert result["ranking"] == plain["ranking"]
    posts = len(f.posts)
    with pytest.raises(Problem):
        w.run_experiment(d["plan_id"])
    assert len(f.posts) == posts


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (Problem("Parent or render controls changed."), "preview_failed"),
        (
            Uncertain("Connection lost or timed out at http://127.0.0.1:1"),
            "upstream_uncertain",
        ),
    ],
)
def test_preview_errors_persist_fixed_reasons(sweeps, monkeypatch, error, reason):
    _, w, r = sweeps

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(w, "preview", fail)
    d = decide(w, r)
    assert d["action"] == "stop" and d["reason"] == reason
    stored = raw_get(w.store, d["decision_id"])
    assert str(error) not in stored and "127.0.0.1" not in stored
    assert w.rank_variants(r["experiment_id"])["last_decision"]["reason"] == reason


def test_unexpected_follow_up_error_supersedes_previous_preview(sweeps, monkeypatch):
    f, w, r = sweeps
    first = decide(w, r)
    assert first["action"] == "preview"

    def crash(*args, **kwargs):
        raise KeyError("boom")

    monkeypatch.setattr(adaptive, "trigger_for", crash)
    with pytest.raises(KeyError):
        decide(w, r)
    last = w.rank_variants(r["experiment_id"])["last_decision"]
    assert last["action"] == "stop" and last["reason"] == "preview_failed"
    posts = len(f.posts)
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(first["plan_id"])
    assert len(f.posts) == posts


def test_a_storage_error_supersedes_the_previous_preview_too(sweeps, monkeypatch):
    f, w, r = sweeps
    first = decide(w, r)
    assert first["action"] == "preview"

    def unreadable(*args, **kwargs):
        raise StorageError("The record store could not be read.")

    with monkeypatch.context() as m:
        m.setattr(adaptive, "trigger_for", unreadable)
        with pytest.raises(StorageError):
            decide(w, r)
    posts = len(f.posts)
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(first["plan_id"])
    assert len(f.posts) == posts


def test_budget_stop_still_records_fixed_reason(sweeps):
    _, w, r = sweeps
    assert decide(w, r, dict(BUDGET, total_seconds=0))["reason"] == "budget_exhausted"


# Finding 1: a failed preview save never leaves a submittable stop.


def test_failed_preview_save_records_a_clean_stop(sweeps, monkeypatch):
    f, w, r = sweeps
    previews = []
    original_preview = w.preview

    def remembering(args):
        result = original_preview(args)
        previews.append(result["plan_id"])
        return result

    original_save = adaptive.save_decision

    def failing(store, decision):
        if decision.get("action") == "preview":
            store.handle("decision", dict(decision, recorded_unix=0))
            raise sqlite3.OperationalError("database is locked")
        return original_save(store, decision)

    monkeypatch.setattr(w, "preview", remembering)
    monkeypatch.setattr(adaptive, "save_decision", failing)
    with pytest.raises(sqlite3.OperationalError):
        decide(w, r)
    last = w.rank_variants(r["experiment_id"])["last_decision"]
    assert last["action"] == "stop" and last["reason"] == "preview_failed"
    for field in ("plan_id", "warning", "hypothesis", "information_gain"):
        assert field not in last
    posts = len(f.posts)
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(previews[0])
    assert len(f.posts) == posts


@pytest.mark.parametrize("reason", ["trigger_mismatch", "worker_busy"])
def test_preview_stops_carry_no_preview_fields(sweeps, monkeypatch, reason):
    _, w, r = sweeps
    if reason == "trigger_mismatch":
        monkeypatch.setattr(adaptive, "trigger_for", lambda *a: "pottery")
    else:
        original = w.preview
        monkeypatch.setattr(w, "preview", lambda args: dict(original(args), busy=1))
    d = decide(w, r)
    assert d["reason"] == reason
    for field in ("plan_id", "warning", "hypothesis", "information_gain"):
        assert field not in d


def test_submission_requires_a_preview_decision(sweeps):
    f, w, r = sweeps
    exp = r["experiment_id"]
    d = decide(w, r)
    entry = {k: v for k, v in d.items() if k not in ("decision_id", "recorded_unix")}
    adaptive.save_decision(w.store, dict(entry, action="stop", reason="worker_busy"))
    posts = len(f.posts)
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(d["plan_id"])
    assert len(f.posts) == posts
    assert w.rank_variants(exp)["last_decision"]["action"] == "stop"


def test_confirmation_requires_a_preview_decision(sweeps):
    _, w, r = sweeps
    child = test_workbench.finish(w, decide(w, r)["plan_id"])
    for x in child["pairs"]:
        x["metrics"]["like"]["delta"] = -0.02 if x["role"] == "trigger" else -0.06
    entry = json.loads(raw_get(w.store, child["development_decision"]))
    child["development_decision"] = w.store.handle(
        "decision", dict(entry, action="stop", reason="worker_busy")
    )
    test_workbench.save_synthetic_sweep(w, child, child["experiment_id"])
    confirmed = decide(w, child, "assess", max_likeness_loss=0)
    assert confirmed["reason"] == "confirmation_mismatch"


# Finding 2: malformed latest- pointers and decision rows.

MALFORMED = [
    "{",
    "{}",
    "[]",
    "null",
    '""',
    "0",
    "false",
    "[1]",
    '"bad"',
    '{"other": 1}',
    '{"decision_id": 123}',
    '{"decision_id": null}',
    '{"decision_id": "exp-00000000000000000000000000000000"}',
    None,
    b"\xff\xfe",
]


@pytest.mark.parametrize("body", MALFORMED, ids=repr)
def test_malformed_latest_pointer(sweeps, body):
    f, w, r = sweeps
    exp = r["experiment_id"]
    plain = w.rank_variants(exp)
    d = decide(w, r)
    raw_put(w.store, "latest-" + exp[4:], body)
    result = w.rank_variants(exp)
    assert result["last_decision"] == dict(status="invalid")
    assert result["ranking"] == plain["ranking"]
    posts = len(f.posts)
    with pytest.raises(adaptive.InvalidDecision, match="Invalid decision record"):
        w.run_experiment(d["plan_id"])
    assert len(f.posts) == posts


@pytest.mark.parametrize("body", ["null", "[]", "0", '"x"', None, b"\xff"], ids=repr)
def test_malformed_decision_row(sweeps, body):
    f, w, r = sweeps
    exp = r["experiment_id"]
    d = decide(w, r)
    raw_put(w.store, d["decision_id"], body)
    assert w.rank_variants(exp)["last_decision"] == dict(status="invalid")
    posts = len(f.posts)
    with pytest.raises(adaptive.InvalidDecision):
        w.run_experiment(d["plan_id"])
    assert len(f.posts) == posts


# Finding 3: storage errors are reported, never relabelled as invalid decisions.


class Failing:
    """A read-only connection that fails on decision reads."""

    def __init__(self, db):
        self.db = db

    def execute(self, sql, params=()):
        if params and str(params[0]).startswith(("latest-", "decision-")):
            raise sqlite3.OperationalError("disk I/O error")
        return self.db.execute(sql, params)

    def close(self):
        self.db.close()


def test_storage_error_during_decision_read_is_not_invalid(sweeps, monkeypatch):
    _, w, r = sweeps
    exp = r["experiment_id"]
    decide(w, r)
    connect = sqlite3.connect

    def flaky(*args, **kwargs):
        db = connect(*args, **kwargs)
        return Failing(db) if kwargs.get("uri") else db

    monkeypatch.setattr("fizgig_mcp.store.sqlite3.connect", flaky)
    with pytest.raises(Problem, match="storage unavailable") as caught:
        w.rank_variants(exp)
    assert not isinstance(caught.value, adaptive.InvalidDecision)


def test_storage_error_during_confirmation_is_not_a_mismatch(sweeps, monkeypatch):
    _, w, r = sweeps
    child = test_workbench.finish(w, decide(w, r)["plan_id"])
    for x in child["pairs"]:
        x["metrics"]["like"]["delta"] = -0.02 if x["role"] == "trigger" else -0.06
    test_workbench.save_synthetic_sweep(w, child, child["experiment_id"])
    connect = sqlite3.connect

    def flaky(*args, **kwargs):
        db = connect(*args, **kwargs)
        return Failing(db) if kwargs.get("uri") else db

    monkeypatch.setattr("fizgig_mcp.store.sqlite3.connect", flaky)
    with pytest.raises(Problem, match="storage unavailable") as caught:
        decide(w, child, "assess", max_likeness_loss=0)
    assert isinstance(caught.value, StorageError)
    monkeypatch.undo()
    saved = adaptive.last_decision(w.store, child["experiment_id"])
    assert saved is None or saved["reason"] != "confirmation_mismatch"


def test_storage_errors_are_a_distinct_problem(sweeps, monkeypatch):
    _, w, r = sweeps
    connect = sqlite3.connect

    def broken(*args, **kwargs):
        if kwargs.get("uri"):
            raise sqlite3.OperationalError("unable to open database file")
        return connect(*args, **kwargs)

    monkeypatch.setattr("fizgig_mcp.store.sqlite3.connect", broken)
    for read in (
        lambda: w.store.get("exp", r["experiment_id"]),
        lambda: w.store.raw(r["experiment_id"]),
        lambda: w.store.experiments("1", (), None, 1),
    ):
        with pytest.raises(
            StorageError,
            match="^Experiment storage unavailable. Check FIZGIG_STATE and the instance.$",
        ):
            read()


# Finding 4: saved review rows of any shape stay replaceable without lost updates.

ODD_REVIEWS = ["null", None, b"\xff\xfe", b'{"a": 1}', "{not json", "[]"]


@pytest.mark.parametrize("body", ODD_REVIEWS, ids=repr)
def test_odd_review_rows_are_stale_and_replaceable(sweeps, body):
    _, w, r = sweeps
    exp = r["experiment_id"]
    raw = w.score_experiment(exp)
    raw_put(w.store, "reviews-" + exp, body)
    current = w.score_experiment(exp)
    memory = current["review_memory"]
    assert memory["status"] == "stale" and memory["revision"].startswith("rev-")
    assert current["reviewed"] is None and current["scores"] == raw["scores"]
    assert w.score_experiment(exp)["review_memory"] == memory
    votes = studio_votes(w, exp)
    with pytest.raises(Problem, match="revision"):
        w.score_experiment(exp, visual_reviews=votes, save_review="new")
    with pytest.raises(Problem, match="revision"):
        w.score_experiment(exp, visual_reviews=votes, save_review="rev-" + "0" * 24)
    replaced = w.score_experiment(
        exp, visual_reviews=votes, save_review=memory["revision"]
    )
    assert replaced["review_memory"]["status"] == "saved"


@pytest.mark.parametrize("replacement", ["valid", "{also not json", None, "null"])
def test_concurrent_replacement_of_unreadable_reviews_is_rejected(
    sweeps, monkeypatch, replacement
):
    _, w, r = sweeps
    exp = r["experiment_id"]
    key = "reviews-" + exp
    votes = studio_votes(w, exp)
    if replacement == "valid":
        w.score_experiment(exp, visual_reviews=votes, save_review="new")
        replacement = raw_get(w.store, key)
    raw_put(w.store, key, "{not json")
    rev = w.score_experiment(exp)["review_memory"]["revision"]
    original = w.store.save_reviews

    def racing(experiment_id, body, expected):
        raw_put(w.store, key, replacement)
        return original(experiment_id, body, expected)

    monkeypatch.setattr(w.store, "save_reviews", racing)
    with pytest.raises(Problem, match="revision"):
        w.score_experiment(exp, visual_reviews=votes[:1], save_review=rev)
    assert raw_get(w.store, key) == replacement


def advisor_row(w, ck, exp, **kw):
    report = w.review_sample_prompts(ck, advisor=True, **kw)
    (row,) = [
        x for x in report["observations"]["experiments"] if x["experiment_id"] == exp
    ]
    return report, row


@pytest.mark.parametrize("tamper", [foreign_id, duplicate_source])
def test_advisor_degrades_stale_royale_review_to_raw(comparison, tamper):
    _, w, ck, exp, votes = comparison
    _, raw = advisor_row(w, ck, exp)
    w.get_epoch_results(exp, visual_reviews=votes, save_review="new")
    key = "reviews-" + exp
    text = tamper(json.loads(raw_get(w.store, key)))
    raw_put(w.store, key, text)
    report, row = advisor_row(w, ck, exp)
    assert row == dict(raw, review_source="stale", status="review_required")
    assert "Refresh" in report["next_check"]["test"]
    assert report["next_check"]["experiment_ids"] == [exp]
    with pytest.raises(Problem):
        w.review_sample_prompts(
            ck, advisor=True, visual_reviews={exp: json.loads(text)["visual_reviews"]}
        )


def test_advisor_degrades_stale_studio_review_to_raw(tour):
    _, w, run = tour
    ck = w.list_checkpoints(run)["items"][0]["checkpoint"]
    w.enabled.add("sweep")
    exp = test_royale.finish(w, test_workbench.sweep(w, ck)["plan_id"])["experiment_id"]
    _, raw = advisor_row(w, ck, exp)
    w.score_experiment(exp, visual_reviews=studio_votes(w, exp), save_review="new")
    key = "reviews-" + exp
    raw_put(w.store, key, foreign_id(json.loads(raw_get(w.store, key))))
    report, row = advisor_row(w, ck, exp)
    assert row == dict(raw, review_source="stale", status="review_required")
    assert "Refresh" in report["next_check"]["test"]
