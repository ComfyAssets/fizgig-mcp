import asyncio
import os
import sys
from pathlib import Path

import pytest
import test_crosscheck
import test_royale
import test_workbench
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_royale import finish, plan

from fizgig_mcp.client import Problem

lab = test_workbench.lab
tour = test_royale.tour
sweeps = test_crosscheck.sweeps


def vote(t, **kwargs):
    return dict(
        dict(
            evidence_id=t["evidence_id"],
            source="ai",
            decision="accept",
            confidence="high",
            reasons=["checked"],
        ),
        **kwargs,
    )


def test_replay_cropped_control_without_changing_raw_or_saving(tour):
    _, w, run = tour
    screen = finish(w, plan(w, run)["plan_id"])
    r = finish(w, w.plan_finalists(screen["experiment_id"], epochs=[1, 4])["plan_id"])
    eid = r["experiment_id"]
    for b in r["batches"][1::2]:
        b["images"][0]["points"] = 60
    r["batches"][1]["images"][0]["points"] = 3
    w.store.put(eid, r)
    raw = w.get_epoch_results(eid)
    a, b, c = raw["visual_review"]["targets"]
    assert (
        a["automatic_flags"] == ["epoch_1_plain_drop"] and a["status"] == "unreviewed"
    )
    reviews = [
        vote(a, decision="exclude", reasons=["cropped_face", "extra_subjects"]),
        vote(b),
        vote(c, source="human"),
    ]
    result = w.get_epoch_results(eid, visual_reviews=reviews)
    assert result["scores"] == raw["scores"] and result["frontier"] == raw["frontier"]
    assert result["reviewed"]["scores"][0]["class"] == 60
    assert result["reviewed"]["pairs"] == [2, 3]
    assert result["visual_review"]["visual_reviews"] == reviews
    assert w.get_epoch_results(eid) == raw
    with pytest.raises(Problem, match="Choose"):
        w.get_epoch_results(eid, reviewed_pairs=[1], visual_reviews=reviews)
    with pytest.raises(Problem, match="Duplicate"):
        w.get_epoch_results(eid, visual_reviews=reviews + [vote(b)])
    r["batches"][1]["images"][0]["points"] = 4
    w.store.put(eid, r)
    with pytest.raises(Problem, match="stale"):
        w.get_epoch_results(eid, visual_reviews=reviews)


def test_disagreement_missing_measurement_and_company(tour):
    f, w, run = tour
    f.fault = "missing"
    eid = finish(
        w, w.plan_evaluation(run, "control-v1", width=256, height=256)["plan_id"]
    )["experiment_id"]
    a, b, c = w.get_epoch_results(eid)["visual_review"]["targets"]
    votes = [
        vote(a),
        vote(b),
        vote(
            b, source="human", decision="exclude", reasons=["prompt_miss", "artifact"]
        ),
        vote(c),
    ]
    result = w.get_epoch_results(eid, visual_reviews=votes)
    assert [t["status"] for t in result["visual_review"]["targets"]] == [
        "accept",
        "disputed",
        "accept",
    ]
    assert result["reviewed"]["pairs"] == [1]
    assert result["reviewed"]["scores"][1]["separation"] is None
    result = w.get_epoch_results(
        eid,
        visual_reviews=[
            vote(a, confidence="low"),
            vote(b, decision="uncertain", reasons=["small_face"]),
        ],
    )
    assert result["reviewed"] is None
    assert [t["status"] for t in result["visual_review"]["targets"]] == [
        "uncertain",
        "uncertain",
        "unreviewed",
    ]


def test_studio_reviews_require_matched_seeds(sweeps):
    _, w, r = sweeps
    eid = r["experiment_id"]
    raw = w.score_experiment(eid)
    votes = [vote(t) for t in raw["visual_review"]["targets"]]
    votes[0].update(
        decision="exclude", reasons=["hairstyle_carryover", "clothing_carryover"]
    )
    reviewed = w.score_experiment(eid, visual_reviews=votes)
    assert reviewed["scores"] == raw["scores"]
    assert reviewed["reviewed"]["seeds"] == [102]
    assert all(
        [x["seed"] for x in s["by_role"]["trigger"]] == [102]
        for s in reviewed["reviewed"]["scores"]
    )
    assert w.score_experiment(eid, visual_reviews=votes[:2])["reviewed"] is None
    r["pairs"].pop()
    w.store.put(eid, r)
    with pytest.raises(Problem, match="intact"):
        w.score_experiment(eid, visual_reviews=votes)


def test_stdio_review_replay(tour):
    f, w, run = tour
    eid = finish(w, plan(w, run)["plan_id"])["experiment_id"]

    async def check():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "fizgig-mcp"),
            cwd=f.root,
            env=dict(os.environ, FIZGIG_ENABLE=""),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            await s.initialize()
            tools = {t.name: t for t in (await s.list_tools()).tools}
            for name in ("get_epoch_results", "score_experiment"):
                assert tools[name].annotations.readOnlyHint is False
                assert "save_review" in tools[name].inputSchema["properties"]
                assert "visual_reviews" in tools[name].inputSchema["properties"]
            assert tools["rank_variants"].annotations.readOnlyHint is False

            async def read(**kwargs):
                return await s.call_tool(
                    "get_epoch_results", dict(experiment_id=eid, **kwargs)
                )

            raw = (await read()).structuredContent
            entry = vote(raw["visual_review"]["targets"][0])
            result = await read(visual_reviews=[entry])
            assert result.structuredContent["reviewed"]["pairs"] == [1]
            saved = await read(visual_reviews=[entry], save_review="new")
            assert saved.structuredContent["review_memory"]["status"] == "saved"
            assert (await read()).structuredContent == saved.structuredContent
            assert (await read(visual_reviews=[entry], save_review="new")).isError
            for bad in [
                dict(entry, notes="private"),
                dict(entry, source="auto"),
                dict(entry, reasons=["private"]),
            ]:
                error = await read(visual_reviews=[bad])
                assert error.isError and "private" not in error.content[0].text

    asyncio.run(check())
