"""Stage B: plan_dataset_screen (scan and exclude) against a synthetic Fizgig folder."""

import json

import pytest
from dataset_fake import finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import file_sha, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def scan(w, **kw):
    plan = w.plan_dataset_screen(
        "current", "scan", baselines=[IDS["a"], IDS["b"], IDS["c"]], **kw
    )
    return plan, finish(w, plan["plan_id"])


def test_scan_records_both_checks(ds):
    f, w = ds
    plan, r = scan(w)
    assert plan["scores_file_exists"] is False
    assert any("fizgig_look_scores.json" in e for e in plan["effects"])
    assert r["state"] == "complete", r
    assert r["look"]["suggested"] == [IDS["f"]]
    assert r["look"]["verdicts"] == {"match": 5, "drift": 1}
    assert (f.folder / "fizgig_look_scores.json").exists()
    groups = r["duplicates"]["groups"]
    assert len(groups) == 1 and groups[0]["images"] == [IDS["a"], IDS["c"]]
    assert [p for p, _ in writes(f)] == ["look/scan", "dupes/scan"]
    assert json.loads(json.dumps(writes(f)[0][1]))["baselines"][0].endswith("a.png")
    private(f, r)
    private(f, plan)


def test_scan_without_baselines_uses_the_saved_ones(ds):
    f, w = ds
    with pytest.raises(Problem, match="No saved baselines"):
        w.plan_dataset_screen("current", "scan", checks=["look"])
    assert w.plan_dataset_screen("current", "scan", checks=["duplicates"])["plan_id"]
    (f.folder / "fizgig_look_scores.json").write_text(
        json.dumps(dict(baselines=["a.png", "b.png", "d.png"])), encoding="utf-8"
    )
    plan = w.plan_dataset_screen("current", "scan", checks=["look"])
    assert plan["baselines"] == "saved with the folder" and plan["scores_file_exists"]
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["backup"]["files"] == 1


def test_scan_inputs(ds):
    f, w = ds
    with pytest.raises(Problem, match="not a picture"):
        w.plan_dataset_screen(
            "current", "scan", baselines=[IDS["a"], IDS["b"], "img-000000000000"]
        )
    with pytest.raises(Problem, match="different"):
        w.plan_dataset_screen("current", "scan", baselines=[IDS["a"]] * 3)
    f.faces = False
    with pytest.raises(Problem, match="Face detection"):
        w.plan_dataset_screen(
            "current", "scan", baselines=[IDS["a"], IDS["b"], IDS["c"]]
        )


def test_exclude_moves_and_verifies(ds):
    f, w = ds
    _, r = scan(w)
    before = file_sha(f.folder / "f.png")
    plan = w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["look"],
        exclude=[IDS["f"]],
        scan_experiment=r["experiment_id"],
    )
    assert plan["moves"] == 1 and plan["destination"] == "excluded_by_look"
    done = finish(w, plan["plan_id"])
    assert done["state"] == "complete", done
    assert done["result"] == dict(
        moved=1,
        errors=0,
        verified=1,
        destination="excluded_by_look",
        destination_lost=0,
    )
    assert not (f.folder / "f.png").exists()
    assert file_sha(f.folder / "excluded_by_look" / "f.png") == before
    private(f, done)


def test_exclude_duplicates(ds):
    f, w = ds
    _, r = scan(w, checks=["duplicates"])
    plan = w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["duplicates"],
        exclude=[IDS["c"]],
        scan_experiment=r["experiment_id"],
    )
    done = finish(w, plan["plan_id"])
    assert (
        done["state"] == "complete"
        and (f.folder / "excluded_duplicates" / "c.png").exists()
    )
    assert (f.folder / "excluded_duplicates" / "c.txt").exists()
    assert writes(f)[-1][1]["strictness"] == 4


def test_exclude_refusals(ds):
    f, w = ds
    _, r = scan(w)
    exp = r["experiment_id"]
    with pytest.raises(Problem, match="baseline"):
        w.plan_dataset_screen(
            "current",
            "exclude",
            checks=["look"],
            exclude=[IDS["a"]],
            scan_experiment=exp,
        )
    with pytest.raises(Problem, match="no duplicate group"):
        w.plan_dataset_screen(
            "current",
            "exclude",
            checks=["duplicates"],
            exclude=[IDS["e"]],
            scan_experiment=exp,
        )
    with pytest.raises(Problem, match="exactly one check"):
        w.plan_dataset_screen(
            "current", "exclude", exclude=[IDS["f"]], scan_experiment=exp
        )
    f.look["folder"] = str(f.root / "other")  # Fizgig rescanned another folder
    with pytest.raises(Problem, match="changed since that scan"):
        w.plan_dataset_screen(
            "current",
            "exclude",
            checks=["look"],
            exclude=[IDS["f"]],
            scan_experiment=exp,
        )
    n = len(writes(f))
    f.look["folder"] = str(f.folder)
    (f.folder / "f.png").write_bytes(b"edited after the scan")
    with pytest.raises(Problem, match="after the scan"):
        w.plan_dataset_screen(
            "current",
            "exclude",
            checks=["look"],
            exclude=[IDS["f"]],
            scan_experiment=exp,
        )
    assert len(writes(f)) == n


def test_lost_move_is_unknown_and_reread(ds):
    f, w = ds
    _, r = scan(w)
    f.fault, f.fault_route = "timeout_after_send", "look/move"
    plan = w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["look"],
        exclude=[IDS["f"]],
        scan_experiment=r["experiment_id"],
    )
    done = finish(w, plan["plan_id"])
    assert done["state"] == "unknown" and done["after_lost_reply"] == {"absent": 1}
    assert w.run_experiment(plan["plan_id"])["state"] == "unknown"
    assert [p for p, _ in writes(f)].count("look/move") == 1
