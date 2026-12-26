"""Review fixes: SAM words, caption extension, checks between POSTs, counts and moves."""

import os
import shutil

import pytest
from dataset_fake import finish, make_lab, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import caption_extension, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def test_sam_words_go_as_the_page_sends_them(ds):
    f, w = ds
    f.sam = "/models/sam3.1.pt"
    plan = w.plan_masks("current", sam_include=["person", "hair"], sam_exclude=["hat"])
    finish(w, plan["plan_id"])
    body = writes(f)[0][1]
    assert body["sam"] is True
    assert (body["include"], body["exclude"]) == ("person, hair", "hat")


@pytest.mark.parametrize("ext", [".png", ".PNG", ".json", ".webp", ".tiff"])
def test_caption_extension_is_never_a_picture(ds, ext):
    f, w = ds
    with pytest.raises(ValueError):
        caption_extension(ext)
    with pytest.raises(Problem, match="caption extension"):
        w.plan_caption_edit(
            "current", "set", images=[IDS["a"]], texts=["x"], caption_ext=ext
        )
    assert (f.folder / "a.png").read_bytes() == b"picture-0" and not writes(f)


def test_set_checks_again_between_saves(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current",
        "set",
        images=[IDS["a"], IDS["b"]],
        texts=["zwxem, one", "zwxem, two"],
    )
    f.after_write = lambda route: f.train_here()
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and r["done"] == [IDS["a"]]
    assert [p for p, _ in writes(f)] == ["captions/save"]


def test_overwrite_with_identical_masks_completes(ds):
    f, w = ds
    (f.folder / "a-masklabel.png").write_bytes(b"new-mask-a")  # remade byte-identical
    r = finish(w, w.plan_masks("current", kind="person", overwrite=True)["plan_id"])
    assert r["state"] == "complete", r
    assert r["result"]["replaced"] == 3 and r["result"]["made"] == 2


def test_failed_after_acknowledged_write_says_so(ds):
    f, w = ds
    plan = w.plan_masks("current", kind="person")
    f.after_write = lambda route: (f.folder / "a-masklabel.png").write_bytes(b"x")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "files did change" in r["detail"]


def test_move_needs_a_new_copy_per_picture(ds):
    f, w = ds
    scan = w.plan_dataset_screen(
        "current", "scan", baselines=[IDS["a"], IDS["b"], IDS["c"]]
    )
    exp = finish(w, scan["plan_id"])["experiment_id"]
    dest = f.folder / "excluded_by_look"
    dest.mkdir()
    shutil.copy(
        f.folder / "f.png", dest / "older-copy.png"
    )  # identical bytes, already there

    def deleted(b):
        (f.folder / "f.png").unlink()
        return dict(moved=1, errors=[], dest=str(dest), left=5)

    f.do_look_move = deleted
    plan = w.plan_dataset_screen(
        "current", "exclude", checks=["look"], exclude=[IDS["f"]], scan_experiment=exp
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["result"]["verified"] == 0


def test_identical_originals_each_need_a_copy(ds):
    f, w = ds
    (f.folder / "b.png").write_bytes(b"picture-0")  # same bytes as a.png
    plan = w.plan_image_prep("current", "Resize Only")
    f.after_write = lambda route: (f.folder / "originals" / "b.png").unlink()
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and r["originals_changed"] == 1


def test_training_through_a_link_still_locks(ds):
    f, w = ds
    link = f.root / "link-to-dataset"
    link.symlink_to(f.folder)
    f.train_here()
    f.run_state["image_folder"] = str(link)
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_masks("current", kind="person")


def test_detail_crop_captions_are_backed_up(ds):
    f, w = ds
    crops = f.folder / "fizgig_detail_crops" / "1mp"
    crops.mkdir(parents=True)
    (crops / "a.txt").write_text("zwxem, crop, red jacket", encoding="utf-8")
    original = f.do_captions_replace

    def with_crop(b):
        reply = original(b)
        reply["changes"].append(dict(name="a.txt (detail crop)", old="", new=""))
        if b["apply"]:
            (crops / "a.txt").write_text("zwxem, crop, blue coat", encoding="utf-8")
        return reply

    f.do_captions_replace = with_crop
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    assert plan["detail_crop_changes"] == 1
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["backup"]["files"] == 5
    saved = (
        w.store.root
        / "backups"
        / r["experiment_id"]
        / "fizgig_detail_crops"
        / "1mp"
        / "a.txt"
    )
    assert saved.read_text(encoding="utf-8") == "zwxem, crop, red jacket"
    if os.name == "posix":
        assert os.stat(saved.parent).st_mode & 0o777 == 0o700
