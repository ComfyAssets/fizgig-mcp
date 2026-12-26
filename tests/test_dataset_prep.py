"""Stage B: plan_masks and plan_image_prep against a synthetic Fizgig folder."""

import json
import os
import stat

import pytest
from dataset_fake import finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.dataset_prep import mask_counts


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def masks(f, name):
    return (f.folder / f"{name}-masklabel.png").read_bytes()


# -- plan_masks preview


def test_mask_preview_counts(ds):
    f, w = ds
    plan = w.plan_masks("current", kind="person")
    assert (plan["would_make"], plan["would_keep"], plan["would_replace"]) == (2, 4, 0)
    assert plan["gpu"] is False and plan["enabled"] and plan["plan_id"]
    assert plan["dataset"] == w.dataset("current")[0]
    over = w.plan_masks("current", kind="person", overwrite=True)
    assert (over["would_make"], over["would_keep"], over["would_replace"]) == (2, 0, 4)
    private(f, plan)
    assert not writes(f)


def test_mask_preview_when_all_or_none_are_masked(ds):
    f, w = ds
    for m in f.folder.glob("*-masklabel.png"):
        m.unlink()
    assert w.plan_masks("current", kind="head")["would_make"] == 6
    for p in f.pictures():
        p.with_name(p.stem + "-masklabel.png").write_bytes(b"m")
    with pytest.raises(Problem, match="Nothing to do"):
        w.plan_masks("current", kind="head")


def test_mask_inputs(ds):
    f, w = ds
    with pytest.raises(Problem, match="exactly one"):
        w.plan_masks("current")
    with pytest.raises(Problem, match="exactly one"):
        w.plan_masks("current", kind="person", sam_include=["person"])
    with pytest.raises(Problem, match="SAM 3.1 is not downloaded"):
        w.plan_masks("current", sam_include=["person"])
    with pytest.raises(Problem, match="baselines"):
        w.plan_masks("current", kind="person", subject_only=True)
    f.litert = False
    with pytest.raises(Problem, match="litert"):
        w.plan_masks("current", kind="person")


def test_sam_refused_while_any_run_trains(ds):
    f, w = ds
    f.sam = "/models/sam3.1.pt"
    assert w.plan_masks("current", sam_include=["person"])["gpu"]
    f.train_elsewhere()
    with pytest.raises(Problem, match="needs the GPU"):
        w.plan_masks("current", sam_include=["person"])
    plan = w.plan_masks("current", kind="person")  # a CPU step on another folder
    assert any("another folder" in n for n in plan["notes"])
    assert not writes(f)


def test_sam_refused_at_execution_when_a_run_starts(ds):
    f, w = ds
    f.sam = "/models/sam3.1.pt"
    plan = w.plan_masks("current", sam_include=["person"])
    f.train_elsewhere()
    reply = w.run_experiment(plan["plan_id"])
    assert reply["busy"] == ["training"] and "needs the GPU" in reply["detail"]
    assert not writes(f)


@pytest.mark.parametrize("paused", [False, True])
def test_writes_refused_on_a_training_folder(ds, paused):
    f, w = ds
    f.train_here(paused=paused)
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_masks("current", kind="person")
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_image_prep("current", "Resize Only")
    assert not writes(f)


def test_writes_refused_while_prep_or_look_runs(ds):
    f, w = ds
    f.job["state"] = "running"
    with pytest.raises(Problem, match="busy"):
        w.plan_masks("current", kind="person")
    f.job["state"] = "done"
    f.look["state"] = "running"
    with pytest.raises(Problem, match="busy"):
        w.plan_image_prep("current", "Resize Only")


def test_writes_refused_without_the_allowlist(ds, monkeypatch):
    f, w = ds
    monkeypatch.delenv("FIZGIG_DATASETS")
    with pytest.raises(Problem, match="FIZGIG_DATASETS"):
        w.plan_masks("current", kind="person")
    assert w.inspect_dataset("current")["pictures"] == 6  # reads still work


def test_execution_needs_the_grant(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch, enable="prep")
    plan = w.plan_masks("current", kind="person")
    assert plan["enabled"] is False
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


# -- plan_masks execution


def test_masks_made_and_kept_byte_identical(ds):
    f, w = ds
    kept = masks(f, "a")
    r = finish(w, w.plan_masks("current", kind="person")["plan_id"])
    assert r["state"] == "complete", r
    res = r["result"]
    assert (res["made"], res["kept"], res["replaced"]) == (2, 4, 0)
    assert res["coverage_after"] == "6/6" and res["backup"] is False
    assert masks(f, "a") == kept and masks(f, "e") == b"new-mask-e"
    assert [p for p, _ in writes(f)] == ["masks/make"]
    body = writes(f)[0][1]
    assert (
        body["kind"] == "person" and body["sam"] is False and body["overwrite"] is False
    )
    private(f, r)


def test_a_finished_mask_job_no_longer_reads_running(ds, monkeypatch):
    f, w = ds
    plan = w.plan_masks("current", kind="person")
    real, polls = w.api, []

    def api(path, *args, **kwargs):
        reply = real(path, *args, **kwargs)
        if path == "prep/status" and writes(f) and not polls:
            polls.append(path)
            return dict(reply, state="running")
        return reply

    monkeypatch.setattr(w, "api", api)
    r = finish(w, plan["plan_id"])
    assert polls and r["state"] == "complete" and r["progress"] == "finished"
    assert (r["completed"], r["total"]) == (1, 1)


def test_mask_rewritten_without_overwrite_fails(ds):
    f, w = ds
    plan = w.plan_masks("current", kind="person")
    f.after_write = lambda route: (f.folder / "a-masklabel.png").write_bytes(
        b"clobbered"
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["masks_modified_unexpectedly"] == 1


def test_overwrite_backs_up_first(ds):
    f, w = ds
    old = masks(f, "a")
    r = finish(w, w.plan_masks("current", kind="person", overwrite=True)["plan_id"])
    assert r["state"] == "complete" and r["result"]["replaced"] == 4
    assert r["backup"]["files"] == 4
    dest = w.store.root / "backups" / r["experiment_id"]
    assert (dest / "a-masklabel.png").read_bytes() == old
    if os.name == "posix":
        assert stat.S_IMODE((w.store.root / "backups").stat().st_mode) == 0o700


def test_lost_mask_post_is_unknown_and_never_resent(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "masks/make"
    plan = w.plan_masks("current", kind="person")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown" and r["write"] == "sent"
    assert w.run_experiment(plan["plan_id"]) == r
    assert len(writes(f)) == 1


def test_files_changed_after_preview(ds):
    f, w = ds
    plan = w.plan_masks("current", kind="person")
    (f.folder / "g.png").write_bytes(b"new picture")
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


def test_mask_counts_parse_the_result_line():
    log = "Making masks\n\nDone: 3 mask(s) written, 2 already there kept, 1 picture(s) with nothing to mask. Check."
    assert mask_counts(log) == dict(
        made=3, kept=2, nothing_to_mask=1, skipped=0, stopped=False
    )
    stopped = "Stopped after 2 of 9 pictures: 2 mask(s) written, 1 skipped."
    assert mask_counts(stopped)["stopped"] and mask_counts(stopped)["skipped"] == 1
    assert mask_counts("ERROR: making masks failed") is None


# -- plan_image_prep


def test_prep_preview_strips_folder_names(ds):
    f, w = ds
    plan = w.plan_image_prep("current", "Resize Only", megapixels=1.5)
    assert plan["fizgig_count"] == 6 and plan["warn"] is False
    assert len(plan["summary"]) == 1 and "originals" in plan["summary"][0]
    assert ("GET", "prep/summary") in f.calls and not writes(f)
    private(f, plan)


def test_face_crop_only_is_refused(ds):
    f, w = ds
    with pytest.raises(Problem, match="replaces each photo"):
        w.plan_image_prep("current", "Face Crop Only")
    f.faces = False
    with pytest.raises(Problem, match="Face detection"):
        w.plan_image_prep("current", "Auto Prep (Face Crops)")


def test_prep_keeps_every_original(ds):
    f, w = ds
    r = finish(w, w.plan_image_prep("current", "Auto Prep (Face Crops)")["plan_id"])
    assert r["state"] == "complete", r
    res = r["result"]
    assert res["originals_verified"] == 6 and res["originals_moved"] == 6
    assert res["new_files"] == 6 and res["pictures_after"] == 12
    body = writes(f)[0][1]
    assert body["replace"] is False and body["mp"] == 1.0
    private(f, r)


def test_prep_that_changes_an_original_fails(ds):
    f, w = ds
    plan = w.plan_image_prep("current", "Resize Only")
    f.after_write = lambda route: (f.folder / "originals" / "a.png").write_bytes(b"x")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["originals_changed"] == 1


def test_lost_prep_post_is_unknown(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "prep/run"
    plan = w.plan_image_prep("current", "Resize Only")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown"
    assert w.run_experiment(plan["plan_id"])["state"] == "unknown"
    assert len(writes(f)) == 1
    assert json.dumps(r).count("prep/run") == 0


def test_dataset_experiments_are_listed(ds):
    f, w = ds
    r = finish(w, w.plan_masks("current", kind="person")["plan_id"])
    items = w.list_experiments(operation="masks")["experiments"]
    assert [(i["experiment_id"], i["operation"], i["state"]) for i in items] == [
        (r["experiment_id"], "masks", "complete")
    ]
