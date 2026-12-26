"""Names that differ only in case: one file on a case-insensitive disk, two on others."""

import os
from pathlib import Path

import pytest
from dataset_fake import finish, make_lab, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.dataset_captions import caption_files
from fizgig_mcp.dataset_crops import crop_files
from fizgig_mcp.dataset_screen import taken_names
from fizgig_mcp.datasets import image_id, same_path, snapshot

A = image_id("a.png")


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


@pytest.fixture
def folds_case(monkeypatch):
    """Existence answers as a case-insensitive disk gives them, for the MCP and the fake."""

    def entries(path):
        path = Path(path)
        try:
            names = os.listdir(path.parent)
        except OSError:
            return []
        return [path.parent / n for n in names if n.casefold() == path.name.casefold()]

    real_stat = os.stat

    def stat(path, *args, **kwargs):
        try:
            return real_stat(path, *args, **kwargs)
        except FileNotFoundError:
            if isinstance(path, int) or not (there := entries(path)):
                raise
            return real_stat(there[0], *args, **kwargs)

    real_lstat = os.lstat

    def lstat(path, **kwargs):
        try:
            return real_lstat(path, **kwargs)
        except FileNotFoundError:
            if not (there := entries(path)):
                raise
            return real_lstat(there[0], **kwargs)

    def is_file(self, **_):
        return any(os.path.isfile(p) for p in entries(self))

    monkeypatch.setattr(os.path, "lexists", lambda path: bool(entries(path)))
    monkeypatch.setattr(Path, "exists", lambda self, **_: bool(entries(self)))
    monkeypatch.setattr(Path, "is_file", is_file)
    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(os, "lstat", lstat)


def put(folder, *names):
    folder.mkdir(exist_ok=True)
    for n in names:
        (folder / n).write_bytes(n.encode())


def clashes(tmp_path, pictures, there, ext=".txt"):
    """taken_names for a dataset holding pictures (all excluded) and a destination."""
    folder, dest = tmp_path / "set", tmp_path / "set" / "excluded_by_look"
    put(folder, *pictures)
    put(dest, *there)
    return taken_names(folder, dest, snapshot(folder).pictures, ext)


# -- exclude


@pytest.mark.parametrize(
    "there",
    [
        ["PHOTO.TXT"],
        ["Photo-MaskLabel.png"],
        ["PHOTO.JPG", "photo_2.txt"],  # the picture becomes photo_2.jpg there
    ],
    ids=["caption", "mask", "numbered"],
)
def test_a_name_taken_in_another_case_is_a_clash(tmp_path, there):
    pictures = ["photo.jpg", "photo.txt", "photo-masklabel.png"]
    assert clashes(tmp_path, pictures, there) == 1


def test_a_clash_only_a_case_sensitive_disk_has_is_still_found(tmp_path):
    # There PHOTO.jpg keeps its name beside photo.jpg, so its caption lands on PHOTO.txt.
    there = ["photo.jpg", "PHOTO.txt"]
    assert clashes(tmp_path, ["PHOTO.jpg", "PHOTO.txt"], there) == 1


def test_pictures_differing_in_case_do_not_clash_with_each_other(tmp_path):
    assert clashes(tmp_path, ["a.png", "a.txt", "A.png", "A.txt"], []) == 0


def test_a_second_mask_taken_along_by_the_next_picture_is_a_clash(tmp_path):
    # Fizgig looks the mask up again for each picture: a.jpg takes the PNG, a.png the WebP.
    pictures = ["a.jpg", "a.png", "a-masklabel.png", "a-masklabel.webp"]
    assert clashes(tmp_path, pictures, ["A-MASKLABEL.WEBP"]) == 1


def test_a_mask_named_in_another_case_stays_on_a_case_sensitive_disk(tmp_path):
    (tmp_path / "Case").touch()
    if (tmp_path / "case").exists():
        pytest.skip("this disk ignores case")
    # Fizgig asks the disk for a-masklabel.png, so a.jpg skips the PNG and takes the WebP.
    pictures = ["a.jpg", "a.png", "A-masklabel.png", "a-masklabel.webp"]
    assert clashes(tmp_path, pictures, ["a.png", "a-masklabel.webp"]) == 1


def test_a_mask_named_in_another_case_moves_on_a_case_insensitive_disk(
    tmp_path, folds_case
):
    assert clashes(tmp_path, ["a.png", "A-MASKLABEL.png"], ["a-masklabel.png"]) == 1


def test_a_caption_shared_across_case_is_counted_once(tmp_path, folds_case):
    assert clashes(tmp_path, ["a.png", "a.txt", "A.jpg"], []) == 0


def test_one_caption_under_two_extension_cases_is_counted_once(tmp_path, folds_case):
    assert clashes(tmp_path, ["a.png", "a.txt"], [], ext=".TXT") == 0


def dupes_exclusion(w):
    scan = w.plan_dataset_screen("current", "scan", checks=["duplicates"])
    exp = finish(w, scan["plan_id"])["experiment_id"]
    return lambda: w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["duplicates"],
        exclude=[A],
        scan_experiment=exp,
    )


def test_exclude_is_refused_at_the_preview(ds, folds_case):
    f, w = ds
    preview = dupes_exclusion(w)
    put(f.folder / "excluded_duplicates", "A.TXT")
    with pytest.raises(Problem, match="upper and lower case"):
        preview()


def test_exclude_is_refused_just_before_the_move(ds, folds_case):
    f, w = ds
    plan = dupes_exclusion(w)()
    dest = f.folder / "excluded_duplicates"
    f.on_worker_read = lambda: put(dest, "A.TXT")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed", r
    assert not [p for p, _ in writes(f) if p == "dupes/move"]
    assert (dest / "A.TXT").read_bytes() == b"A.TXT"


# -- removal and restore


def test_removal_beside_a_name_in_another_case_is_verified(ds, folds_case):
    f, w = ds
    put(f.folder / "removed", "A.TXT")
    r = finish(w, w.plan_picture_removal("current", [A])["plan_id"])
    assert r["state"] == "complete", r
    assert (f.folder / "removed" / "A.TXT").read_bytes() == b"A.TXT"
    assert (f.folder / "removed" / "a (2).txt").is_file()


def test_removal_that_replaced_an_earlier_file_is_not_verified(ds):
    f, w = ds
    earlier = f.folder / "removed" / "A.TXT"
    put(earlier.parent, earlier.name)
    # What a case-insensitive disk leaves when a.txt is moved onto A.TXT.
    f.after_write = lambda route: earlier.unlink()
    r = finish(w, w.plan_picture_removal("current", [A])["plan_id"])
    assert r["state"] == "partial" and "replaced" in r["detail"], r


def test_restore_refuses_a_name_taken_in_another_case(ds, folds_case):
    f, w = ds
    r = finish(w, w.plan_picture_removal("current", [A])["plan_id"])
    put(f.folder, "A.TXT")
    with pytest.raises(Problem, match="taken"):
        w.plan_picture_restore(r["experiment_id"])


def test_restore_checks_the_case_again_just_before_the_move(ds, folds_case):
    f, w = ds
    r = finish(w, w.plan_picture_removal("current", [A])["plan_id"])
    plan = w.plan_picture_restore(r["experiment_id"])
    f.on_worker_read = lambda: put(f.folder, "A.TXT")
    back = finish(w, plan["plan_id"])
    assert back["state"] == "failed", back
    assert not [p for p, _ in writes(f) if p == "captions/restore"]


# -- the adapter's own backups folder


def test_a_linked_backups_folder_is_refused_at_the_preview(ds):
    f, w = ds
    outside = f.root / "outside"
    outside.mkdir()
    (w.store.root / "backups").symlink_to(outside)
    with pytest.raises(Problem, match="backups folder .* link"):
        w.plan_masks("current", kind="person", overwrite=True)


def test_a_backups_link_that_appears_later_is_not_written_through(ds):
    f, w = ds
    outside = f.root / "outside"
    outside.mkdir()
    plan = w.plan_masks("current", kind="person", overwrite=True)
    f.on_worker_read = lambda: (w.store.root / "backups").symlink_to(outside)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "link" in r["detail"], r
    assert not list(outside.iterdir()) and not writes(f)


# -- the folder Fizgig reports in another case


def other_case(folder):
    return str(folder.with_name(folder.name.upper()))


def test_one_folder_under_two_cases_is_the_same(tmp_path, folds_case):
    (tmp_path / "set").mkdir()
    assert same_path(tmp_path / "set", tmp_path / "SET")


def test_two_folders_that_differ_in_case_are_not_the_same(tmp_path):
    (tmp_path / "set").mkdir()
    if (tmp_path / "SET").exists():
        pytest.skip("this disk ignores case")
    (tmp_path / "SET").mkdir()
    assert not same_path(tmp_path / "set", tmp_path / "SET")


def test_a_missing_folder_is_compared_by_its_path(tmp_path):
    assert same_path(tmp_path / "gone", tmp_path / "x" / ".." / "gone")
    assert not same_path(tmp_path / "gone", tmp_path / "other")
    assert not same_path(tmp_path / "gone", tmp_path)


@pytest.mark.parametrize("paused", [False, True], ids=["running", "paused"])
def test_a_run_on_the_folder_in_another_case_refuses_a_write(ds, folds_case, paused):
    f, w = ds
    f.train_here(paused)
    f.run_state["image_folder"] = other_case(f.folder)
    with pytest.raises(Problem, match="on this dataset"):
        w.plan_picture_removal("current", [A])


def test_a_run_that_starts_after_the_preview_stops_the_write(ds, folds_case):
    f, w = ds
    plan = w.plan_picture_removal("current", [A])

    def start():
        f.train_here()
        f.run_state["image_folder"] = other_case(f.folder)

    f.on_worker_read = start
    r = finish(w, plan["plan_id"])
    assert r["state"] == "busy" and not writes(f), r


def test_a_queued_run_on_the_folder_in_another_case_refuses_a_write(ds, folds_case):
    f, w = ds
    f.run_state["web_queue"]["items"] = [dict(image_folder=other_case(f.folder))]
    with pytest.raises(Problem, match="queued on this dataset"):
        w.plan_picture_removal("current", [A])


# -- captions


def test_set_refuses_two_pictures_whose_caption_differs_only_in_case(ds):
    f, w = ds
    put(f.folder, "N.jpg", "n.png")  # neither has a caption yet
    with pytest.raises(Problem, match="share the same caption"):
        w.plan_caption_edit(
            "current",
            "set",
            images=[image_id("n.png"), image_id("N.jpg")],
            texts=["zwxem one", "zwxem two"],
        )


def test_a_caption_is_known_by_the_name_the_disk_holds(tmp_path, folds_case):
    put(tmp_path / "set", "a.png", "a.TXT")
    snap = snapshot(tmp_path / "set")
    assert snap.pictures[0].caption == "a.TXT"
    assert snap.caption_path(snap.pictures[0]).name == "a.TXT"


def test_a_caption_in_another_case_is_not_the_pictures_on_a_case_sensitive_disk(
    tmp_path,
):
    put(tmp_path / "set", "a.png", "a.TXT")
    if (tmp_path / "set" / "a.txt").exists():
        pytest.skip("this disk ignores case")
    snap = snapshot(tmp_path / "set")
    assert snap.pictures[0].caption is None
    assert snap.caption_path(snap.pictures[0]).name == "a.txt"


@pytest.mark.parametrize("dangling", [False, True], ids=["file", "dangling"])
def test_a_linked_caption_is_refused_beside_a_file_in_another_case(ds, dangling):
    """Fizgig writes a.txt, so a.TXT must not stand in for the link there."""
    f, w = ds
    if (f.folder / "a.TXT").exists():
        pytest.skip("this disk ignores case")
    outside = f.root / "outside.txt"
    if not dangling:
        outside.write_bytes(b"outside")
    upper_caption(f)
    (f.folder / "a.txt").symlink_to(outside)
    with pytest.raises(Problem, match="is a link"):
        w.plan_caption_edit("current", "set", images=[A], texts=["zwxem, new"])
    with pytest.raises(Problem, match="is a link"):
        w.plan_recaption("current", [A], "qwen3vl")


def test_removal_refuses_an_extension_that_names_one_caption_twice(ds, folds_case):
    f, w = ds
    with pytest.raises(Problem, match="caption_ext .txt"):
        w.plan_picture_removal("current", [A], caption_ext=".TXT")
    assert not writes(f)


def test_removal_takes_two_captions_that_differ_in_case(ds):
    f, w = ds
    if (f.folder / "a.TXT").exists():
        pytest.skip("this disk ignores case")
    put(f.folder, "a.TXT")
    plan = w.plan_picture_removal("current", [A], caption_ext=".TXT")
    assert finish(w, plan["plan_id"])["state"] == "complete"
    assert {"a.TXT", "a.txt"} <= set(os.listdir(f.folder / "removed"))


def test_caption_and_crop_files_are_found_in_any_case(tmp_path):
    put(tmp_path / "set", "a.TXT", "b.txt", "c.Lyrics.TXT")
    crops = tmp_path / "set" / "fizgig_detail_crops"
    crops.mkdir()
    put(crops / "1mp", "a.TXT", "a.png")
    assert [p.name for p in caption_files(tmp_path / "set", ".txt")] == [
        "a.TXT",
        "b.txt",
    ]
    assert [Path(p).name for p in crop_files(tmp_path / "set", ".txt")] == ["a.TXT"]


def backup_of(w, r):
    return w.store.root / "backups" / r["experiment_id"]


def upper_caption(f):
    (f.folder / "a.txt").rename(f.folder / "a.TXT")
    return (f.folder / "a.TXT").read_bytes()


def test_a_caption_found_ignoring_case_is_backed_up_before_a_replace(
    ds, folds_case, monkeypatch
):
    f, w = ds
    before = upper_caption(f)
    # Windows: glob.glob, which Fizgig searches with, compares through normcase.
    monkeypatch.setattr(os.path, "normcase", lambda p: os.fspath(p).lower())
    monkeypatch.setattr(
        f,
        "captions",
        lambda ext: sorted(p for p in f.folder.iterdir() if p.suffix.lower() == ext),
    )
    plan = w.plan_caption_edit("current", "replace", find="zwxem", replace="zwxem x")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert (f.folder / "a.TXT").read_bytes() != before
    assert (backup_of(w, r) / "a.TXT").read_bytes() == before


def test_a_replace_leaves_a_caption_fizgig_does_not_find(ds, monkeypatch):
    f, w = ds
    before = upper_caption(f)
    # Linux and macOS: glob.glob compares names as they are. Stated here, so that this holds on
    # Windows too, where Fizgig does find the caption (the test above).
    monkeypatch.setattr(os.path, "normcase", os.fspath)
    monkeypatch.setattr(
        f,
        "captions",
        lambda ext: sorted(p for p in f.folder.iterdir() if p.name.endswith(ext)),
    )
    plan = w.plan_caption_edit("current", "replace", find="zwxem", replace="zwxem x")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert (f.folder / "a.TXT").read_bytes() == before


def test_a_recaption_backs_up_and_checks_a_caption_in_another_case(
    ds, folds_case, monkeypatch
):
    f, w = ds
    before = upper_caption(f)
    write = Path.write_text

    def onto_the_same_file(self, *args, **kwargs):
        there = self.with_name("a.TXT") if self.name == "a.txt" else self
        return write(there, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", onto_the_same_file)
    r = finish(w, w.plan_recaption("current", [A], "qwen3vl")["plan_id"])
    assert r["state"] == "complete" and r["result"]["others_changed"] == 0, r
    assert (backup_of(w, r) / "a.TXT").read_bytes() == before


def test_set_edits_a_caption_in_another_case(ds, folds_case, monkeypatch):
    f, w = ds
    before = upper_caption(f)
    save = f.do_captions_save

    def onto_the_same_file(b):
        reply = save(b)
        (f.folder / "a.txt").replace(f.folder / "a.TXT")
        return reply

    monkeypatch.setattr(f, "do_captions_save", onto_the_same_file)
    plan = w.plan_caption_edit("current", "set", images=[A], texts=["zwxem, new"])
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete", r
    assert (f.folder / "a.TXT").read_bytes() == b"zwxem, new"
    assert (backup_of(w, r) / "a.TXT").read_bytes() == before
