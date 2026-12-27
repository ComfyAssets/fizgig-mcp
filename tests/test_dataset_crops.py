"""What Fizgig writes under fizgig_detail_crops/ beyond the planned files (dataset/detail_crops.py)."""

import pytest
from dataset_fake import finish, make_lab, writes

from fizgig_mcp import dataset_writes
from fizgig_mcp.client import Problem

CROPS = "fizgig_detail_crops"


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def crop_tree(f):
    """Crops at 0.5 MP and 1 MP for a and b, with a hand-edited 0.5 MP caption for a."""
    root = f.folder / CROPS
    for size in ("0.5mp", "1mp"):
        d = root / size
        d.mkdir(parents=True)
        for stem in "ab":
            (d / f"{stem}.png").write_bytes(b"crop-" + stem.encode())
            (d / f"{stem}.txt").write_text(
                f"zwxem, crop {stem} at {size}", encoding="utf-8"
            )
        (d / "detail_manifest.json").write_text("{}", encoding="utf-8")
    (root / "0.5mp" / "a-masklabel.png").write_bytes(b"crop-mask")
    return root


def saved(w, r, rel):
    return w.store.root / "backups" / r["experiment_id"] / rel


# -- HIGH 1: Detail Crops prep


def detail_crops_job(f, removed):
    def run(b):
        assert b["mode"] == "Detail Crops (Style)"
        for rel in removed:
            (f.folder / CROPS / rel).unlink()
        f.job = dict(state="done", folder=str(f.folder), log="Crops\nDone.\n")
        return dict(ok=True)

    f.do_prep_run = run


def test_detail_crops_effects_name_the_crop_folder(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    text = " ".join(plan["effects"])
    assert CROPS in text and "backed up" in text
    assert "never deletes" not in text
    assert plan["detail_crop_files"] == 11


def test_detail_crops_backs_up_the_crop_tree_and_reports_removed_files(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    detail_crops_job(f, ["0.5mp/a.txt", "1mp/b.txt"])
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial", r
    assert r["result"]["crop_files_removed"] == 2
    assert "2 file(s)" in r["detail"]
    assert r["backup"]["files"] == 6
    assert (
        saved(w, r, f"{CROPS}/0.5mp/a.txt").read_text(encoding="utf-8")
        == "zwxem, crop a at 0.5mp"
    )


def test_detail_crops_with_nothing_removed_completes(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    detail_crops_job(f, [])
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert r["result"]["crop_files_removed"] == 0


def test_detail_crops_backup_failure_sends_nothing(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    f.on_worker_read = lambda: setattr(w.store, "limit", 1)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "backup budget" in r["detail"]
    assert not writes(f)


# -- HIGH 2: caption edits and share_captions


def mirroring_replace(f, extra=None):
    """Upstream find_replace on apply: top-level captions, then share_captions."""
    original = f.do_captions_replace

    def run(b):
        reply = original(b)
        if b["apply"]:
            root = f.folder / CROPS
            if extra:
                extra(root)
            for stem in "ab":
                (root / "0.5mp" / f"{stem}.txt").write_bytes(
                    (root / "1mp" / f"{stem}.txt").read_bytes()
                )
        return reply

    f.do_captions_replace = run


def test_replace_backs_up_and_reports_mirrored_crop_captions(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    assert plan["detail_crop_changes"] == 0
    assert "detail crop" in " ".join(plan["effects"])
    mirroring_replace(f)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert r["result"]["crop_captions_mirrored"] == 2
    assert r["result"]["crop_captions_other"] == 0
    assert "mirrored" in r["note"]
    assert (
        saved(w, r, f"{CROPS}/0.5mp/a.txt").read_text(encoding="utf-8")
        == "zwxem, crop a at 0.5mp"
    )


def test_crop_caption_change_outside_the_plan_is_partial(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    mirroring_replace(
        f, lambda root: (root / "1mp" / "b.txt").write_text("odd", encoding="utf-8")
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial", r
    assert r["result"]["crop_captions_other"] == 1
    assert r["result"]["crop_captions_mirrored"] == 2


def test_add_text_backs_up_crop_captions_too(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_caption_edit("current", "add", end="film grain")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert saved(w, r, f"{CROPS}/1mp/b.txt").exists()
    assert r["result"]["crop_captions_mirrored"] == 0


def test_a_link_among_the_crops_is_refused(ds):
    f, w = ds
    root = crop_tree(f)
    (root / "1mp" / "c.txt").symlink_to(f.folder / "c.txt")
    with pytest.raises(Problem, match="link"):
        w.plan_caption_edit("current", "add", end="film grain")
    with pytest.raises(Problem, match="link"):
        w.plan_image_prep("current", "Detail Crops (Style)")
    assert not writes(f)


def test_a_linked_crop_folder_is_refused(ds):
    f, w = ds
    elsewhere = f.root / "elsewhere"
    (elsewhere / "1mp").mkdir(parents=True)
    (elsewhere / "1mp" / "a.txt").write_text("not in the dataset", encoding="utf-8")
    (f.folder / CROPS).symlink_to(elsewhere)
    with pytest.raises(Problem, match="link"):
        w.plan_caption_edit("current", "add", end="film grain")
    with pytest.raises(Problem, match="link"):
        w.plan_image_prep("current", "Detail Crops (Style)")
    assert not writes(f)


def test_a_linked_size_folder_or_crop_picture_is_refused(ds):
    f, w = ds
    root = crop_tree(f)
    elsewhere = f.root / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.txt").write_text("not in the dataset", encoding="utf-8")
    (root / "2mp").symlink_to(elsewhere)
    with pytest.raises(Problem, match="link"):
        w.plan_caption_edit("current", "add", end="film grain")
    (root / "2mp").unlink()
    (root / "1mp" / "c.png").symlink_to(f.folder / "c.png")
    with pytest.raises(Problem, match="link"):
        w.plan_caption_edit("current", "add", end="film grain")
    assert not writes(f)


# -- N1: only captions and manifests are backed up; the preview shows the size


def test_detail_crops_backs_up_captions_and_manifests_only(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    assert plan["detail_crop_backup_files"] == 6
    assert plan["backup_mb"] > 0
    detail_crops_job(f, ["1mp/a.png", "0.5mp/a-masklabel.png"])
    r = finish(w, plan["plan_id"])
    assert r["backup"]["files"] == 6
    assert saved(w, r, f"{CROPS}/1mp/detail_manifest.json").exists()
    assert not saved(w, r, f"{CROPS}/1mp/a.png").exists()
    assert not saved(w, r, f"{CROPS}/0.5mp/a-masklabel.png").exists()
    assert r["result"]["crop_files_removed"] == 2
    assert r["state"] == "partial" and "regenerate" in r["detail"], r


def test_detail_crops_over_the_budget_is_refused_at_the_preview(ds):
    f, w = ds
    crop_tree(f)
    w.store.limit = 1
    with pytest.raises(Problem, match="budget"):
        w.plan_image_prep("current", "Detail Crops (Style)")
    assert not writes(f)


@pytest.mark.parametrize("change", ["link", "caption"])
def test_crops_changed_during_the_backup_are_refused(ds, monkeypatch, change):
    f, w = ds
    root = crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    copy = dataset_writes.shutil.copy2

    def slow_copy(src, dst):
        copy(src, dst)
        if "1mp" not in str(src):
            return
        if change == "caption":  # its own copy is done by now
            (root / "0.5mp" / "a.txt").write_text("edited meanwhile", encoding="utf-8")
        elif not (root / "1mp" / "new.png").is_symlink():
            (root / "1mp" / "new.png").symlink_to(f.folder / "a.png")

    monkeypatch.setattr(dataset_writes.shutil, "copy2", slow_copy)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and not writes(f), r
    assert ("link" if change == "link" else "changed during the backup") in r["detail"]


# -- N2: share_captions overwrites during Detail Crops


def sharing_job(f, change=None):
    def run(b):
        root = f.folder / CROPS
        (root / "0.5mp" / "a.txt").write_bytes((root / "1mp" / "a.txt").read_bytes())
        if change:
            change(root)
        f.job = dict(state="done", folder=str(f.folder), log="Crops\nDone.\n")
        return dict(ok=True)

    f.do_prep_run = run


def test_detail_crops_reports_a_mirrored_crop_caption(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    sharing_job(f)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert r["result"]["crop_captions_mirrored"] == 1
    assert r["result"]["crop_captions_other"] == 0
    assert "mirrored" in r["note"]


def test_detail_crops_other_crop_caption_change_is_partial(ds):
    f, w = ds
    crop_tree(f)
    plan = w.plan_image_prep("current", "Detail Crops (Style)")
    sharing_job(
        f, lambda root: (root / "1mp" / "b.txt").write_text("odd", encoding="utf-8")
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial", r
    assert r["result"]["crop_captions_other"] == 1
    assert r["result"]["crop_captions_mirrored"] == 1


# -- N4: the crop check never replaces the error in flight


def test_a_crop_check_problem_does_not_replace_the_caption_error(ds):
    f, w = ds
    root = crop_tree(f)

    def extra(root):
        (f.folder / "a.txt").write_text("not the plan", encoding="utf-8")
        (root / "1mp" / "c.txt").symlink_to(f.folder / "c.txt")

    mirroring_replace(f, extra)
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    r = finish(w, plan["plan_id"])
    assert "differ from the plan" in r["detail"], r
    assert "link" in r["note"]
    assert root.is_dir()


def test_a_crop_check_problem_keeps_a_lost_reply_unknown(ds):
    f, w = ds
    root = crop_tree(f)
    mirroring_replace(
        f, lambda root: (root / "1mp" / "c.txt").symlink_to(f.folder / "c.txt")
    )
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    f.fault_route, f.fault_at, f.fault = "captions/replace", 3, "timeout_after_send"
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown", r
    assert "link" in r["note"]
    assert root.is_dir()
