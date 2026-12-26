"""Disposable Studio development, confirmation and restart tests."""

import copy

import pytest
import test_crosscheck
import test_workbench
from test_visual_review import vote
from test_workbench import finish, save_synthetic_sweep

from fizgig_mcp import adaptive
from fizgig_mcp.client import Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store

lab = test_workbench.lab
sweeps = test_crosscheck.sweeps
BUDGET = dict(
    remaining_renders=8,
    total_seconds=600,
    elapsed_seconds=120,
    seconds_per_render=15,
    remaining_storage_mb=2,
)


def reviews(w, exp):
    return [vote(t) for t in w.score_experiment(exp)["visual_review"]["targets"]]


def decide(w, r, request=BUDGET, **kwargs):
    exp = r["experiment_id"]
    kwargs.setdefault("visual_reviews", reviews(w, exp))
    return w.rank_variants(exp, follow_up=request, **kwargs)["decision"]


def test_preview_restart_and_confirm(sweeps):
    f, w, r = sweeps
    posts = len(f.posts)
    d = decide(w, r)
    assert d["action"] == "preview", d
    assert len(f.posts) == posts
    assert d["candidate"] == dict(
        variant="B", overrides={"a": 0.8}, worst_gain=6, mean_gain=6
    )
    assert d["budget"]["estimated_bytes"] == 2 * 1024**2
    assert d["budget"]["estimated_seconds"] == 120
    assert d["budget"]["renders_after_previewed_run"] == 0
    w = Workbench(w.client, Store(w.client.url))
    exp = r["experiment_id"]
    assert w.rank_variants(exp)["last_decision"] == d
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(d["plan_id"])
    w.enabled.add("sweep")
    second = decide(w, r)
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(d["plan_id"])
    child = finish(w, second["plan_id"])
    assert child["state"] == "complete" and child["completed"] == 4
    assert child["plan"]["references"] == r["plan"]["references"]
    assert set(child["plan"]["seeds"]).isdisjoint(r["plan"]["seeds"])
    assert child["plan"]["class_prompt"] != r["plan"]["class_prompt"]
    assert w.list_experiments(limit=1)["experiments"][0]["parents"] == [
        dict(relation="development", experiment_id=exp)
    ]
    posts = len(f.posts)
    with pytest.raises(Problem, match="already used"):
        w.run_experiment(d["plan_id"])
    assert decide(w, r)["prior_experiment"] == child["experiment_id"]
    assert decide(w, child, "assess")["reason"] == "keep_original"
    for x in child["pairs"]:
        x["metrics"]["like"]["delta"] = -0.02 if x["role"] == "trigger" else -0.06
    save_synthetic_sweep(w, child, child["experiment_id"])
    confirmed = decide(w, child, "assess", max_likeness_loss=0)
    assert (
        confirmed["reason"] == "confirmed_on_holdout"
        and confirmed["max_likeness_loss"] == 3
    )
    assert confirmed["parent_experiment"] == exp
    assert len(f.posts) == posts
    with pytest.raises(Problem, match="assess"):
        decide(w, child)
    child["plan"]["width"] = 512
    save_synthetic_sweep(w, child, child["experiment_id"])
    assert decide(w, child, "assess")["reason"] == "confirmation_mismatch"


@pytest.mark.parametrize(
    "change",
    [
        dict(remaining_renders=7),
        dict(remaining_storage_mb=1),
        dict(elapsed_seconds=481),
        dict(seconds_per_render=61),
    ],
)
def test_stop_on_budget(sweeps, change):
    f, w, r = sweeps
    before = len(f.posts)
    decision = decide(w, r, dict(BUDGET, **change))
    assert decision["reason"] == "budget_exhausted"
    assert "plan_id" not in decision and len(f.posts) == before


def test_stops_and_no_submission(sweeps, monkeypatch):
    f, w, r = sweeps
    before = len(f.posts)
    assert decide(w, r, visual_reviews=None)["reason"] == "visual_review_required"
    assert decide(w, r, max_likeness_loss=0)["reason"] == "keep_original"
    assert decide(w, r, dict(BUDGET, min_gain=7))["reason"] == "keep_original"
    f.busy = True
    assert decide(w, r)["reason"] == "worker_busy"
    f.busy = False
    original = w.api

    def drift(route, *args, **kwargs):
        x = original(route, *args, **kwargs)
        if route == "prefs":
            x["models"] = {"vae": "changed"}
        return x

    monkeypatch.setattr(w, "api", drift)
    drifted = decide(w, r)
    assert drifted["reason"] == "preview_failed"
    assert "controls changed" in drifted["detail"]
    monkeypatch.setattr(w, "api", original)
    exp = r["experiment_id"]
    for state in ("partial", "unknown", "submitted"):
        w.store.put(exp, dict(r, state=state))
        assert decide(w, r, visual_reviews=None)["reason"] == "incomplete_or_ambiguous"
    w.store.put(exp, dict(r, pairs=r["pairs"][:-1]))
    assert decide(w, r, visual_reviews=None)["reason"] == "unverified_evidence"
    assert len(f.posts) == before


def test_missing_and_duplicate_objectives(sweeps):
    _, w, r = sweeps
    report = w.score_experiment(
        r["experiment_id"], visual_reviews=reviews(w, r["experiment_id"])
    )
    scores = report["reviewed"]["scores"]
    scores[1] = copy.deepcopy(scores[0])
    assert adaptive.choose(report, 3, 1)[1] == "ambiguous_tie"
    report["scores"][0]["bleed_delta"] = None
    assert adaptive.choose(report, 3, 1)[1] == "missing_measurements"


def test_deadline_rechecked_before_submission(sweeps, monkeypatch):
    from types import SimpleNamespace

    f, w, r = sweeps
    d = decide(w, r)
    before = len(f.posts)
    now = adaptive.time.time()
    monkeypatch.setattr(adaptive, "time", SimpleNamespace(time=lambda: now + 400))
    with pytest.raises(Problem, match="time budget"):
        w.run_experiment(d["plan_id"])
    assert len(f.posts) == before


def test_partial_confirmation_stays_recoverable(sweeps, monkeypatch):
    from types import SimpleNamespace

    f, w, r = sweeps
    d = decide(w, r)
    original = w.studio_render

    def slow(*args, **kw):
        output = original(*args, **kw)
        monkeypatch.setattr(
            adaptive, "time", SimpleNamespace(time=lambda: d["deadline_unix"] - 1)
        )
        return output

    monkeypatch.setattr(w, "studio_render", slow)
    child = finish(w, d["plan_id"])
    assert child["state"] == "partial" and child["completed"] == 1
    assert "time budget" in child["detail"]
    assert not w.score_experiment(child["experiment_id"])["ranking_available"]
    assert (
        decide(w, child, "assess", visual_reviews=None)["reason"]
        == "incomplete_or_ambiguous"
    )
    assert decide(w, r)["prior_experiment"] == child["experiment_id"]


def test_no_retry_after_lost_acknowledgement(sweeps):
    f, w, r = sweeps
    d = decide(w, r)
    f.fault = "queued"
    child = finish(w, d["plan_id"])
    assert child["state"] == "unknown"
    count = len(f.posts)
    assert decide(w, r)["reason"] == "reserved_controls_already_used"
    assert w.run_experiment(d["plan_id"]) == child and len(f.posts) == count


def test_stdio_follow_up_budget_and_recovery(sweeps):
    import asyncio
    import os
    import sys
    from pathlib import Path

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    f, w, r = sweeps
    exp = r["experiment_id"]

    async def call():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "fizgig-mcp"),
            cwd=f.root,
            env=dict(os.environ, FIZGIG_ENABLE=""),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert len(tools) == 62

            async def rank(**kwargs):
                return await session.call_tool(
                    "rank_variants", dict(experiment_id=exp, **kwargs)
                )

            for bad in [
                dict(BUDGET, total_seconds=-1),
                dict(BUDGET, seconds_per_render=True),
                dict(BUDGET, submit=True),
            ]:
                assert (await rank(follow_up=bad)).isError
            result = await rank(
                follow_up=dict(BUDGET, remaining_renders=7),
                visual_reviews=reviews(w, exp),
            )
            assert not result.isError
            decision = result.structuredContent["decision"]
            assert decision["reason"] == "budget_exhausted"
            assert (await rank()).structuredContent["last_decision"] == decision

    asyncio.run(call())


def test_recheck_parent_on_submit_and_visual_exclusion(sweeps):
    f, w, r = sweeps
    before = len(f.posts)
    votes = reviews(w, r["experiment_id"])
    votes[0].update(decision="exclude", reasons=["cropped_face"])
    assert decide(w, r, visual_reviews=votes)["reason"] == "visual_exclusion"
    preview = decide(w, r)
    pair = w.store.get("pair", r["pairs"][0]["pair"])
    (w.store.root / (pair["sha256"][1] + ".png")).unlink()
    with pytest.raises(Problem, match="evidence unavailable"):
        w.run_experiment(preview["plan_id"])
    assert len(f.posts) == before


def test_missing_controls_and_reserved_inputs(sweeps):
    _, w, r = sweeps
    exp = r["experiment_id"]
    original = copy.deepcopy(r)
    del r["plan"]["render_settings"]
    save_synthetic_sweep(w, r, exp)
    assert decide(w, r)["reason"] == "missing_controls"
    original["plan"]["seeds"][0] = adaptive.SEEDS[0]
    for row in original["pairs"]:
        if row["seed"] == 101:
            row["seed"] = adaptive.SEEDS[0]
    save_synthetic_sweep(w, original, exp)
    assert decide(w, original)["reason"] == "reserved_controls_already_used"


def test_stop_supersedes_plan(sweeps):
    f, w, r = sweeps
    plan = decide(w, r)
    posts = len(f.posts)
    assert decide(w, r, dict(BUDGET, total_seconds=0))["action"] == "stop"
    with pytest.raises(Problem, match="superseded"):
        w.run_experiment(plan["plan_id"])
    assert len(f.posts) == posts
