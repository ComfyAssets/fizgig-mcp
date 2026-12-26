"""No real images, training jobs or upstream mutations."""

import json
import re

import pytest
import test_royale
import test_workbench
from test_royale import finish, plan
from test_workbench import measured, sweep

from fizgig_mcp.advisor import caption_counts, same_stamps
from fizgig_mcp.client import Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader
from fizgig_mcp.training import prompt_records, sample_prompts, with_trigger

tour = test_royale.tour
lab = test_workbench.lab


def checkpoint(w, run):
    return w.list_checkpoints(run)["items"][0]["checkpoint"]


def test_read_only_aggregate_with_cache_and_profile(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    for i in range(6):
        (f.folder / f"ref{i}.txt").write_text(
            "TOKEN, private caption" if i else "other_token", encoding="utf-8"
        )
    measured(f, "photo of person")
    db = w.store.database.read_bytes()
    reader = Workbench(w.client, SnapshotReader(w.client.url))
    result = reader.review_sample_prompts(ck, advisor=True)
    obs = result["observations"]
    assert obs["captions"] == dict(
        images=6,
        missing=0,
        empty=0,
        unreadable=0,
        nonempty=6,
        with_trigger=5,
        distinct_nonempty=2,
    )
    assert obs["sample_prompts"] == dict(
        total=2, distinct=2, triggered=1, distinct_scenes=2, matched_controls=0
    )
    assert obs["calibration"]["trend"]["triggered_change"] == 30
    assert obs["calibration"]["training_range"]["median"] == 60
    assert obs["profile"]["status"] == "limited"
    assert "preprocessing" in result["next_check"]["test"]
    assert result["training_change"] is None
    for forbidden in (
        "private caption",
        "short hair",
        "ref0",
        "token",
        str(f.root),
        "subject",
        ".safetensors",
    ):
        assert forbidden not in json.dumps(result)
    assert not f.posts and w.store.database.read_bytes() == db
    with pytest.raises(Problem, match="aggregate"):
        reader.review_sample_prompts(ck, True, True)


def test_sparse_run_returns_uncertainty(lab):
    f, w, ck = lab
    out = w.review_sample_prompts(ck, advisor=True)
    assert out["observations"]["captions"] is None
    assert out["observations"]["sample_prompts"]["triggered"] is None
    assert out["observations"]["calibration"]["trend"] is None
    assert out["next_check"]["additional_renders"] == 0 and out["confounds"]
    assert not f.posts


def test_caption_inventory_ignores_masks_symlinks_and_unknown_formats(tmp_path):
    for name in [
        "a.jpg",
        "b.jpeg",
        "c.webp",
        "d.bmp",
        "e.png",
        "f.png",
        "g.png",
        "a-MaskLabel.png",
        "skip.doc",
    ]:
        (tmp_path / name).touch()
    (tmp_path / "a.txt").write_text("trigger", encoding="utf-8")
    (tmp_path / "b.txt").symlink_to(tmp_path / "a.txt")
    (tmp_path / "c.txt").write_text(" ", encoding="utf-8")
    (tmp_path / "d.txt").write_bytes(b"\xff")
    (tmp_path / "e.txt").write_bytes(b"x" * 65537)
    (tmp_path / "f.txt").write_text("other", encoding="utf-8")
    (tmp_path / "skip.jpg").symlink_to(tmp_path / "a.jpg")
    assert caption_counts(tmp_path, re.compile("trigger")) == dict(
        images=7,
        nonempty=2,
        with_trigger=1,
        distinct_nonempty=2,
        missing=1,
        empty=1,
        unreadable=3,
    )


def test_missing_or_mixed_cache(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    cache = f.root / "sample" / "likeness_subject.json"
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["scores"][next(iter(data["scores"]))] = None
    cache.write_text(json.dumps(data), encoding="utf-8")
    cal = w.review_sample_prompts(ck, advisor=True)["observations"]["calibration"]
    assert cal["excluded_epochs"] == 1 and cal["trend"]["epochs"] == 3
    assert cal["trend"]["first_epoch"] == 2
    cache.unlink()
    assert (
        w.review_sample_prompts(ck, advisor=True)["observations"]["calibration"][
            "trend"
        ]
        is None
    )
    assert not f.posts


def test_conflicting_royale_and_studio_are_separate(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    r["batches"][0]["images"][0]["points"] = 80
    w.store.put(r["experiment_id"], r)
    w.enabled.add("sweep")
    s = finish(w, sweep(w, ck)["plan_id"])
    posts = len(f.posts)
    out = w.review_sample_prompts(ck, advisor=True)
    royale, studio = out["observations"]["experiments"]
    assert royale["scene_reversal"] and royale["raw_separation"] == 10
    assert studio["best_mean_separation_change"] == 6
    assert studio["rankable_non_diagnostic"] == 2
    assert out["next_check"]["experiment_ids"] == [r["experiment_id"]]
    assert out["training_change"] is None
    assert s["experiment_id"] == studio["experiment_id"]
    assert len(f.posts) == posts
    f.gallery.pop()
    rows = w.review_sample_prompts(ck, advisor=True)["observations"]["experiments"]
    assert {x["status"] for x in rows} == {"reference_mismatch"}


def test_reference_order_does_not_hide_matching_evidence(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    before = w.review_sample_prompts(ck, advisor=True)["observations"]["experiments"]
    f.gallery.reverse()
    after = w.review_sample_prompts(ck, advisor=True)["observations"]["experiments"]
    (row,) = [x for x in after if x["experiment_id"] == r["experiment_id"]]
    assert row["status"] != "reference_mismatch"
    assert after == before
    # Still strict: a different reference set is a mismatch whatever its order.
    f.gallery.pop()
    rows = w.review_sample_prompts(ck, advisor=True)["observations"]["experiments"]
    assert {x["status"] for x in rows} == {"reference_mismatch"}


def test_swapped_reference_of_the_same_count_is_a_mismatch(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    finish(w, plan(w, run)["plan_id"])
    # Three references still, so only the stamp comparison can tell them apart.
    f.gallery[0] = str(f.folder / "ref5.png")
    rows = w.review_sample_prompts(ck, advisor=True)["observations"]["experiments"]
    assert {x["status"] for x in rows} == {"reference_mismatch"}


def test_same_stamps_compares_multisets_exactly():
    a, b = dict(name="a", sha="1"), dict(name="b", sha="2")
    assert same_stamps([a, b, a], [a, a, b])
    assert not same_stamps([a, a, b], [a, b, b])
    assert not same_stamps([a, None, b], [a, a, b])
    assert same_stamps([None, a], [a, None])
    assert not same_stamps([a], [a, a])


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("missing", "review_required"),
        ("broken", "damaged"),
        ("order", "unverified"),
        ("hash", "unverified"),
        ("partial", "incomplete"),
    ],
)
def test_do_not_promote_weak_evidence(tour, fault, expected):
    f, w, run = tour
    ck = checkpoint(w, run)
    if fault == "missing":
        f.fault = fault
    r = finish(w, plan(w, run)["plan_id"])
    images = r["batches"][0]["images"]
    if fault == "broken":
        (w.store.root / (images[0]["sha256"] + ".png")).unlink()
    if fault == "order":
        images.reverse()
    if fault == "hash":
        r["plan"]["candidates"][0]["sha256"] = "0" * 64
    if fault == "partial":
        r["state"] = "partial"
    w.store.put(r["experiment_id"], r)
    out = w.review_sample_prompts(ck, advisor=True)
    row = out["observations"]["experiments"][0]
    assert row["status"] == expected
    assert out["training_change"] is None
    if fault == "missing":
        assert row["flagged_pairs"] and out["next_check"]["experiment_ids"] == [
            r["experiment_id"]
        ]
    else:
        assert "raw_separation" not in row


def test_matched_gain_does_not_imply_control(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    r = finish(w, plan(w, run)["plan_id"])
    result = w.review_sample_prompts(ck, advisor=True)
    assert (
        "cannot establish reliable trigger control"
        in result["interpretation"][0]["finding"]
    )
    assert result["interpretation"][0]["experiment_ids"] == [r["experiment_id"]]
    assert result["observations"]["experiments"][0]["negative_scenes"] == 2


def test_matched_profile_and_studio(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    w.enabled.add("sweep")
    s = finish(w, sweep(w, ck)["plan_id"])
    measured(f, "photo of person")
    doc = json.loads(f.report.with_suffix(".json").read_text(encoding="utf-8"))
    doc["rank_for"]["0.99"] = 6
    f.report.with_suffix(".json").write_text(json.dumps(doc), encoding="utf-8")
    f.report.write_text(
        f.report.read_text(encoding="utf-8")
        + 'Rank holding 95%</div><div class="big">4</div>Rank holding 99%</div><div class="big">6</div><div class="cell tag-both"><b>Only A</b>',
        encoding="utf-8",
    )
    result = w.review_sample_prompts(ck, advisor=True)
    assert result["observations"]["profile"]["best_removal_separation_change"] == 12
    assert result["interpretation"][0]["experiment_ids"] == [s["experiment_id"]]
    f.report.write_text(
        f.report.read_text(encoding="utf-8").replace("Only A", "Only B"),
        encoding="utf-8",
    )
    assert (
        w.review_sample_prompts(ck, advisor=True)["observations"]["profile"]["status"]
        == "limited"
    )


def test_stdio_advisor_contract(tmp_path):
    import asyncio
    import os
    import sys
    from pathlib import Path

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    program = """
import httpx
from pathlib import Path
from test_royale import Tournament, plan, finish
from fizgig_mcp import server
from fizgig_mcp.client import Client
fake=Tournament(Path.cwd())
server.Client=lambda:Client(httpx.MockTransport(fake))
client=server.Client()
w=server.Workbench(client,server.Store(client.url))
w.enabled.add("royale")
finish(w,plan(w,w.list_runs()["runs"][0]["run"])["plan_id"])
server.main()
"""

    async def call():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-c", program],
            cwd=tmp_path,
            env=dict(
                os.environ,
                PYTHONPATH=str(Path(__file__).resolve().parent),
                FIZGIG_URL="http://localhost:9101",
                FIZGIG_STATE=str(tmp_path / "state"),
                FIZGIG_ENABLE="",
                FIZGIG_PASSWORD="fake-pw",
                FIZGIG_LIBRARIES="{}",
                FIZGIG_REFERENCES="[]",
            ),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = {t.name: t for t in (await client.list_tools()).tools}
            name = "review_sample_prompts"
            assert len(tools) == 62 and tools[name].annotations.readOnlyHint
            assert {"compare_to", "caption_reviews"} <= tools[name].inputSchema[
                "properties"
            ].keys()
            run = (await client.call_tool("list_runs", {})).structuredContent["runs"][
                0
            ]["run"]
            ck = (
                await client.call_tool("list_checkpoints", dict(run=run))
            ).structuredContent["items"][0]["checkpoint"]
            for bad in (
                dict(advisor="yes"),
                dict(advisor=True, submit=True),
                dict(advisor=True, include_text=True),
            ):
                assert (
                    await client.call_tool(name, dict(checkpoint=ck, **bad))
                ).isError
            result = await client.call_tool(name, dict(checkpoint=ck, advisor=True))
            assert not result.isError and all(x.type == "text" for x in result.content)
            assert (
                result.structuredContent["observations"]["calibration"]["trend"][
                    "epochs"
                ]
                == 4
            )
            assert result.structuredContent["training_change"] is None

            row = result.structuredContent["observations"]["experiments"][0]
            exp = row["experiment_id"]
            raw = await client.call_tool("get_epoch_results", dict(experiment_id=exp))
            votes = [
                dict(
                    evidence_id=t["evidence_id"],
                    source="human",
                    decision="exclude",
                    confidence="high",
                    reasons=["artifact"],
                )
                for t in raw.structuredContent["visual_review"]["targets"]
            ]
            temp = await client.call_tool(
                name, dict(checkpoint=ck, advisor=True, visual_reviews={exp: votes})
            )
            temp_row = temp.structuredContent["observations"]["experiments"][0]
            assert (
                temp_row["review_source"] == "temporary"
                and temp_row["status"] == "excluded"
            )
            saved = await client.call_tool(
                "get_epoch_results",
                dict(experiment_id=exp, visual_reviews=votes, save_review="new"),
            )
            assert not saved.isError
            again = await client.call_tool(name, dict(checkpoint=ck, advisor=True))
            assert again.structuredContent["observations"]["experiments"][0] == dict(
                temp_row, review_source="saved"
            )
            assert exp not in again.structuredContent["next_check"]["experiment_ids"]

    asyncio.run(call())


@pytest.mark.parametrize(
    "line,trigger,expected",
    [
        ("{trigger}, a park", "token", "token, a park"),
        ("photo of {Trigger} and {TRIGGER}", " token, ", "photo of token and token"),
        ("{trigger} here", r"to\1ken", r"to\1ken here"),
        ("{trigger}, a park", "", "a park"),
        ("{trigger}, a park", "trigger_word", "a park"),
        ("a photo of {trigger} ,  in a  park", None, "a photo of in a park"),
        ("{trigger}", "", ""),
        ("no  placeholder", "token", "no  placeholder"),
        (None, "token", ""),
        (5, "token", "5"),
    ],
)
def test_trigger_placeholder_matches_upstream(line, trigger, expected):
    assert with_trigger(line, trigger) == expected


def run_with(prompts, trigger="token"):
    return dict(values=dict(SAMPLE_PROMPT=prompts, CAPTION_TRIGGER_WORD=trigger))


def test_prompt_records_fill_the_trigger_placeholder():
    prompts, trigger, pattern = prompt_records(
        run_with("{trigger}, a person in a park\n\na person in a park", "token,")
    )
    assert prompts == ["token, a person in a park", "a person in a park"]
    assert trigger == "token"
    assert [bool(pattern.search(p)) for p in prompts] == [True, False]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# a note\ntoken, one\n  # indented\n\n \t\ntwo", ["token, one", "two"]),
        ("a #1 fan\n#hidden", ["a #1 fan"]),  # only a leading # is a comment
        ("one --seed 77\ntwo --d 5 --w 512", ["one", "two"]),
        ("--seed 77\none", ["--seed 77", "one"]),  # upstream needs a space before --
        ("one--seed 7\na -- b", ["one--seed 7", "a"]),
        ("a\n --seed 7", ["a", "--seed 7"]),  # stripped before the flags are split
        ("{trigger} --seed 7\none", ["token", "one"]),
        ("# {trigger}\none", ["one"]),
        ("{trigger} # x", ["token # x"]),
        ("", []),
    ],
)
def test_sample_prompts_match_the_upstream_launcher(text, expected):
    assert sample_prompts(run_with(text)["values"]) == expected


def test_a_comment_left_after_the_placeholder_goes_is_skipped_by_the_trainer():
    values = run_with("{trigger}, # note\n{trigger} --seed 7\none", "")["values"]
    assert sample_prompts(values) == ["one"]


def test_comment_lines_do_not_shift_preview_numbers(tour, monkeypatch):
    prompts = "# pair\n{trigger}, a person in a park --seed 7\n#\na person in a park"
    _, w, ck = placeholder(tour, monkeypatch, prompts=prompts)
    rows = w.review_sample_prompts(ck, include_text=True)["prompts"]
    assert [(r["index"], r["triggered"]) for r in rows] == [(0, True), (1, False)]
    assert rows[0]["prompt"] == "token, a person in a park"
    assert rows[0]["measurements"]


PAIR = "{trigger}, a person in a park\na person in a park"


def placeholder(tour, monkeypatch, trigger="token", prompts=PAIR):
    f, w, run = tour
    values = run_with(prompts, trigger)
    real = w.api

    def request(route, *args, **kwargs):
        out = real(route, *args, **kwargs)
        if route == "runs":
            out["runs"][0].update(values)
        return out

    monkeypatch.setattr(w, "api", request)
    return f, w, checkpoint(w, run)


def test_advisor_counts_a_placeholder_prompt_as_triggered(tour, monkeypatch):
    f, w, ck = placeholder(tour, monkeypatch)
    obs = w.review_sample_prompts(ck, advisor=True)["observations"]
    assert obs["sample_prompts"]["triggered"] == 1
    assert obs["sample_prompts"]["matched_controls"] == 1
    assert obs["calibration"]["trend"]["triggered_change"] == 30


def test_advisor_drops_the_placeholder_without_a_trigger(tour, monkeypatch):
    _, w, ck = placeholder(tour, monkeypatch, "trigger_word")
    counts = w.review_sample_prompts(ck, advisor=True)["observations"]["sample_prompts"]
    assert counts["total"] == 2 and counts["distinct"] == 1
    assert counts["triggered"] is None


def test_sample_prompt_review_never_suggests_a_literal_placeholder(tour, monkeypatch):
    _, w, ck = placeholder(tour, monkeypatch)
    rows = w.review_sample_prompts(ck, include_text=True)["prompts"]
    assert [r["triggered"] for r in rows] == [True, False]
    assert rows[0]["suggested_test"] == dict(
        trigger_prompt="token, a person in a park", class_prompt="a person in a park"
    )
    assert "{trigger}" not in json.dumps(rows)
