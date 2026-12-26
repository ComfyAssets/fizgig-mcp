"""plan_picture_removal and plan_picture_restore against a synthetic Fizgig folder."""

import json

import pytest
from dataset_fake import finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import file_sha, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def names(folder):
    return sorted(p.name for p in folder.iterdir() if p.is_file())


def remove(w, *stems, **options):
    return finish(
        w,
        w.plan_picture_removal("current", [IDS[s] for s in stems], **options)[
            "plan_id"
        ],
    )


def restore(w, r, **options):
    return finish(w, w.plan_picture_restore(r["experiment_id"], **options)["plan_id"])


def test_preview_writes_nothing(ds):
    f, w = ds
    before = names(f.folder)
    plan = w.plan_picture_removal("current", [IDS["a"], IDS["f"]])
    assert plan["moves"] == 2 and plan["files"] == 4 and plan["pictures_left"] == 4
    assert plan["enabled"] and plan["gpu"] is False
    assert names(f.folder) == before and f.posts == []
    private(f, plan)


def test_moves_each_picture_with_its_caption_and_mask(ds):
    f, w = ds
    shas = {n: file_sha(f.folder / n) for n in ("a.png", "a.txt", "a-masklabel.png")}
    r = remove(w, "a", "f")
    assert r["state"] == "complete", r
    assert r["done"] == [IDS["a"], IDS["f"]] and r["remaining"] == []
    assert r["partial"] is False
    assert (r["completed"], r["total"]) == (1, 1)
    row = w.list_experiments(operation="picture_removal")["experiments"][0]
    assert row["progress"] == dict(unit="steps", completed=1, planned=1)
    assert r["result"] == dict(removed=2, files_moved=4, verified=4)
    assert [b["name"] for _, b in writes(f)] == ["a.png", "f.png"]
    assert {n: file_sha(f.folder / "removed" / n) for n in shas} == shas
    assert not (f.folder / "a.png").exists() and (f.folder / "b.png").exists()
    private(f, r)


def test_a_custom_caption_extension_takes_the_txt_along(ds):
    f, w = ds
    (f.folder / "a.caption").write_text("other words", encoding="utf-8")
    r = remove(w, "a", caption_ext=".caption")
    assert r["state"] == "complete" and r["result"]["files_moved"] == 4


def test_needs_the_remove_grant(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch, enable="captions,recaption")
    plan = w.plan_picture_removal("current", [IDS["a"]])
    assert plan["enabled"] is False
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


@pytest.mark.parametrize("other", ["a.jpg", "a.mp4", "A.webp"])
def test_a_shared_stem_is_refused(ds, other):
    f, w = ds
    (f.folder / other).write_bytes(b"other")
    with pytest.raises(Problem, match="share a name"):
        w.plan_picture_removal("current", [IDS["a"]])
    assert w.plan_picture_removal("current", [IDS["b"]])["moves"] == 1


def test_a_linked_or_odd_removed_folder_is_refused(ds):
    f, w = ds
    outside = f.root / "outside"
    outside.mkdir()
    (f.folder / "removed").symlink_to(outside)
    with pytest.raises(Problem, match="removed is a link"):
        w.plan_picture_removal("current", [IDS["a"]])
    (f.folder / "removed").unlink()
    (f.folder / "removed").write_text("a file", encoding="utf-8")
    with pytest.raises(Problem, match="removed is a link"):
        w.plan_picture_removal("current", [IDS["a"]])


def test_worker_refuses_a_link_that_appears(ds):
    f, w = ds
    plan = w.plan_picture_removal("current", [IDS["a"]])
    f.on_worker_read = lambda: (f.folder / "removed").symlink_to(f.root)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and not writes(f)


def test_a_linked_caption_is_refused(ds):
    f, w = ds
    (f.folder / "f.txt").symlink_to(f.folder / "a.txt")
    with pytest.raises(Problem, match="caption or mask"):
        w.plan_picture_removal("current", [IDS["f"]])


def test_a_mask_fizgig_would_leave_behind_is_refused(ds):
    f, w = ds
    (f.folder / "F-masklabel.png").write_bytes(b"mask")
    (f.folder / "a-masklabel.webp").write_bytes(b"second mask")
    for stem in "af":
        with pytest.raises(Problem, match="caption or mask"):
            w.plan_picture_removal("current", [IDS[stem]])


def test_unknown_and_repeated_pictures_are_refused(ds):
    f, w = ds
    with pytest.raises(Problem, match="not in this dataset"):
        w.plan_picture_removal("current", ["img-" + "0" * 12])
    with pytest.raises(Problem, match="once"):
        w.plan_picture_removal("current", [IDS["a"], IDS["a"]])


@pytest.mark.parametrize("state", ["loading", "running", "translating"])
def test_refused_while_captions_are_made_or_a_run_uses_the_folder(ds, state):
    f, w = ds
    f.caption_state = state
    with pytest.raises(Problem, match="AI caption"):
        w.plan_picture_removal("current", [IDS["a"]])
    f.caption_state = "idle"
    f.train_here()
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_picture_removal("current", [IDS["a"]])


def test_a_changed_folder_breaks_the_plan(ds):
    f, w = ds
    plan = w.plan_picture_removal("current", [IDS["a"]])
    (f.folder / "a.txt").write_text("edited since", encoding="utf-8")
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


def test_stops_unknown_at_the_first_lost_reply(ds):
    f, w = ds
    f.fault, f.fault_route, f.fault_at = "timeout_after_send", "captions/remove", 2
    r = remove(w, "a", "b", "c")
    assert r["state"] == "unknown", r
    assert r["done"] == [IDS["a"]] and r["remaining"] == [IDS["b"], IDS["c"]]
    assert r["after_lost_reply"] == dict(image=IDS["b"], still_in_dataset=False)
    assert len(writes(f)) == 2 and (f.folder / "c.png").exists()
    f.fault = ""
    back = restore(w, r)  # what was acknowledged can still be undone
    assert back["state"] == "complete" and (f.folder / "a.png").exists()


def test_a_refusal_midway_is_partial(ds):
    f, w = ds
    f.fault, f.fault_route, f.fault_at = "error_400", "captions/remove", 2
    r = remove(w, "a", "b", "c")
    assert r["state"] == "partial" and r["remaining"] == [IDS["b"], IDS["c"]]
    assert r["partial"] is True and r["completed"] == 0
    private(f, r)


def test_stops_when_a_run_starts_between_moves(ds):
    f, w = ds
    f.after_write = lambda route: f.train_here()
    r = remove(w, "a", "b")
    assert r["state"] == "partial" and r["done"] == [IDS["a"]]
    assert len(writes(f)) == 1


def test_a_picture_changed_midway_is_not_moved(ds):
    f, w = ds
    f.after_write = lambda route: (f.folder / "b.png").write_bytes(b"edited")
    r = remove(w, "a", "b")
    assert r["state"] == "partial" and "changed" in r["detail"]
    assert len(writes(f)) == 1


def test_a_corrupted_move_fails(ds):
    f, w = ds
    f.after_write = lambda route: (f.folder / "removed" / "a.png").write_bytes(b"x")
    r = remove(w, "a", "b")
    assert r["state"] == "partial" and r["result"]["verified"] == 2
    assert len(writes(f)) == 1


# -- restore


def test_restore_puts_everything_back(ds):
    f, w = ds
    before = {n: file_sha(f.folder / n) for n in names(f.folder)}
    r = remove(w, "a", "b")
    plan = w.plan_picture_restore(r["experiment_id"])
    assert plan["pictures"] == 2 and plan["files"] == 6
    private(f, plan)
    back = finish(w, plan["plan_id"])
    assert back["state"] == "complete", back
    assert back["result"] == dict(requested=6, restored=6, verified=6)
    assert {n: file_sha(f.folder / n) for n in names(f.folder)} == before
    private(f, back)
    with pytest.raises(Problem, match="Nothing"):
        w.plan_picture_restore(r["experiment_id"])


def test_restore_uses_the_names_fizgig_gave(ds):
    f, w = ds
    (f.folder / "removed").mkdir()
    (f.folder / "removed" / "a.png").write_bytes(b"an earlier removal")
    r = remove(w, "a")
    assert (f.folder / "removed" / "a (2).png").exists()
    assert restore(w, r)["state"] == "complete"
    assert (f.folder / "a.png").read_bytes() == b"picture-0"
    assert (f.folder / "removed" / "a.png").read_bytes() == b"an earlier removal"


def test_restore_a_choice(ds):
    f, w = ds
    r = remove(w, "a", "b")
    assert restore(w, r, images=[IDS["b"]])["state"] == "complete"
    assert (f.folder / "b.png").exists() and not (f.folder / "a.png").exists()
    with pytest.raises(Problem, match="cannot be restored"):
        w.plan_picture_restore(r["experiment_id"], images=[IDS["b"]])
    assert w.plan_picture_restore(r["experiment_id"])["pictures"] == 1


def test_restore_refuses_a_taken_name(ds):
    f, w = ds
    r = remove(w, "a", "b")
    (f.folder / "a.txt").write_text("a new caption", encoding="utf-8")
    with pytest.raises(Problem, match="taken"):
        w.plan_picture_restore(r["experiment_id"])
    assert w.plan_picture_restore(r["experiment_id"], images=[IDS["b"]])["files"] == 3


def test_a_file_fizgig_silently_skips_is_partial(ds, monkeypatch):
    f, w = ds
    r = remove(w, "a", "b")
    real = f.do_captions_restore

    def skipping(b):
        (f.folder / "a.txt").write_text("appeared just now", encoding="utf-8")
        return real(b)

    monkeypatch.setattr(f, "do_captions_restore", skipping)
    back = restore(w, r)
    assert back["state"] == "partial" and "1 file" in back["detail"]
    assert back["result"] == dict(requested=6, restored=5, verified=5)


def test_a_changed_removed_file_is_not_restored(ds):
    f, w = ds
    r = remove(w, "a")
    (f.folder / "removed" / "a.png").write_bytes(b"edited")
    with pytest.raises(Problem, match="Nothing"):
        w.plan_picture_restore(r["experiment_id"])


def test_a_lost_restore_is_unknown(ds):
    f, w = ds
    r = remove(w, "a")
    f.fault, f.fault_route = "timeout_after_send", "captions/restore"
    back = restore(w, r)
    assert back["state"] == "unknown" and back["after_lost_reply"] == dict(back=3)
    assert len([p for p, _ in writes(f) if p == "captions/restore"]) == 1


def test_restore_needs_a_removal(ds):
    f, w = ds
    masks = finish(w, w.plan_masks("current", kind="person")["plan_id"])
    with pytest.raises(Problem, match="picture removal"):
        w.plan_picture_restore(masks["experiment_id"])


def test_operations_are_listed(ds):
    f, w = ds
    r = remove(w, "a")
    listed = w.list_experiments(operation="picture_removal")
    assert r["experiment_id"] in json.dumps(listed)
