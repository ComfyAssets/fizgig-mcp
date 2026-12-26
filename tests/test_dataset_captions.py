"""Stage B: plan_caption_edit against a synthetic Fizgig folder."""

import json

import pytest
from dataset_fake import PRIVATE, finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.dataset_captions import added
from fizgig_mcp.datasets import file_sha, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def caption(f, stem):
    return (f.folder / f"{stem}.txt").read_text(encoding="utf-8")


def test_replace_preview_uses_the_dry_run(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="Red Jacket", replace="blue coat"
    )
    assert plan["changes"] == 4 and plan["trigger_removed"] == 0
    assert {i["image"] for i in plan["images"]} == {IDS[s] for s in "abcd"}
    assert f.posts[-1][0] == "captions/replace" and f.posts[-1][1]["apply"] is False
    assert not writes(f) and "texts" not in plan
    private(f, plan)


def test_include_text_shows_before_and_after(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat", include_text=True
    )
    first = plan["texts"][0]
    assert first["image"] == IDS["a"] and first["after"].endswith("blue coat")
    assert PRIVATE in first["before"]


def test_replace_applies_and_verifies(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert r["result"] == dict(changed=4, mismatched=0, others_changed=0, backup=True)
    assert caption(f, "a").endswith("blue coat") and caption(f, "e") == ""
    assert [b["apply"] for p, b in writes(f)] == [True]
    dest = w.store.root / "backups" / r["experiment_id"]
    assert (
        "red jacket" in (dest / "a.txt").read_text(encoding="utf-8")
        and r["backup"]["files"] == 4
    )
    private(f, r)


def test_add_after_the_trigger(ds):
    f, w = ds
    r = finish(
        w,
        w.plan_caption_edit("current", "add", start="studio photo", end="sharp")[
            "plan_id"
        ],
    )
    assert r["state"] == "complete", r
    assert caption(f, "a").startswith("zwxem, studio photo") and caption(
        f, "a"
    ).endswith("sharp")
    assert caption(f, "e") == "studio photo, sharp"
    assert writes(f)[0][1]["trigger"] == "zwxem"


def test_trigger_removal_needs_consent(ds):
    f, w = ds
    with pytest.raises(Problem, match="removes the trigger word from 4"):
        w.plan_caption_edit("current", "replace", find="zwxem", replace="someone")
    plan = w.plan_caption_edit(
        "current",
        "replace",
        find="zwxem",
        replace="someone",
        allow_trigger_removal=True,
    )
    assert plan["trigger_removed"] == 4


def test_nothing_to_change(ds):
    f, w = ds
    with pytest.raises(Problem, match="change nothing"):
        w.plan_caption_edit("current", "replace", find="no such words", replace="x")
    with pytest.raises(Problem, match="change nothing"):
        w.plan_caption_edit(
            "current", "set", images=[IDS["a"]], texts=[caption(f, "a")]
        )


@pytest.mark.parametrize("paused", [False, True])
def test_refused_on_a_live_folder_with_no_request(ds, paused):
    f, w = ds
    f.train_here(paused=paused)
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_caption_edit("current", "replace", find="red", replace="blue")
    assert f.posts == []


def test_refused_while_ai_captions_run(ds):
    f, w = ds
    f.caption_state = "running"
    with pytest.raises(Problem, match="AI caption"):
        w.plan_caption_edit("current", "set", images=[IDS["f"]], texts=["new"])


def test_inputs_must_match_the_operation(ds):
    f, w = ds
    with pytest.raises(Problem, match="only the inputs"):
        w.plan_caption_edit("current", "replace", find="a", replace="b", start="c")
    with pytest.raises(Problem, match="needs"):
        w.plan_caption_edit("current", "replace", find="a")
    with pytest.raises(Problem, match="needs"):
        w.plan_caption_edit("current", "add")
    with pytest.raises(Problem, match="one text per image"):
        w.plan_caption_edit("current", "set", images=[IDS["a"], IDS["b"]], texts=["x"])


def test_set_writes_each_caption(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current",
        "set",
        images=[IDS["a"], IDS["f"]],
        texts=["zwxem, one", "zwxem, two"],
    )
    assert plan["images"][1]["before_sha256"] is None
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert caption(f, "a") == "zwxem, one" and caption(f, "f") == "zwxem, two"
    assert [b["name"] for p, b in writes(f)] == ["a.png", "f.png"]
    assert r["done"] == [IDS["a"], IDS["f"]] and r["backup"]["files"] == 1


def test_set_stops_at_the_first_refusal(ds):
    f, w = ds
    f.fault, f.fault_route, f.fault_at = "error_400", "captions/save", 2
    texts = ["zwxem, one", "zwxem, two", "zwxem, three"]
    plan = w.plan_caption_edit(
        "current", "set", images=[IDS["a"], IDS["b"], IDS["c"]], texts=texts
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and r["done"] == [IDS["a"]]
    assert r["remaining"] == [IDS["b"], IDS["c"]]
    assert [p for p, _ in writes(f)] == ["captions/save"] * 2
    assert w.run_experiment(plan["plan_id"]) == r
    private(f, r)


def test_lost_first_save_is_unknown(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "captions/save"
    plan = w.plan_caption_edit(
        "current", "set", images=[IDS["a"]], texts=["zwxem, one"]
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown" and len(writes(f)) == 1


def test_verify_mismatch_fails(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    f.after_write = lambda route: (f.folder / "b.txt").write_text(
        "someone else's edit", encoding="utf-8"
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["result"]["mismatched"] == 1


def test_untouched_caption_changed_fails(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "set", images=[IDS["a"]], texts=["zwxem, one"]
    )
    f.after_write = lambda route: (f.folder / "e.txt").write_text(
        "touched", encoding="utf-8"
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["result"]["others_changed"] == 1


def test_caption_changed_after_preview(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    (f.folder / "a.txt").write_text("edited meanwhile, red jacket", encoding="utf-8")
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


def test_dry_run_disagreement_plans_nothing(ds):
    f, w = ds
    original = f.do_captions_replace
    f.do_captions_replace = lambda b: dict(original(b), changes=[])
    with pytest.raises(Problem, match="disagree"):
        w.plan_caption_edit(
            "current", "replace", find="red jacket", replace="blue coat"
        )


def test_added_matches_upstream_examples():
    assert (
        added("zwxem, a photo", "studio", "", "zwxem", False)
        == "zwxem, studio, a photo"
    )
    assert added("a photo", "studio", "", "zwxem", False) == "studio, a photo"
    assert added("studio, a photo", "Studio", "", "", False) is None
    assert added("one\ntwo", "", "end.", "", True) == "one, end.\ntwo, end."


def test_record_has_no_text(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current",
        "set",
        images=[IDS["a"]],
        texts=["zwxem, secret words"],
        include_text=True,
    )
    assert plan["texts"][0]["after"] == "zwxem, secret words"
    r = finish(w, plan["plan_id"])
    assert "secret words" not in json.dumps(r)
    assert file_sha(f.folder / "a.txt")


def test_symlinked_caption_is_refused(ds):
    f, w = ds
    outside = f.root / "outside.txt"
    outside.write_text("not a caption", encoding="utf-8")
    (f.folder / "f.txt").symlink_to(outside)
    with pytest.raises(Problem, match="link"):
        w.plan_caption_edit("current", "set", images=[IDS["f"]], texts=["zwxem, x"])
    assert outside.read_text(encoding="utf-8") == "not a caption" and not writes(f)
