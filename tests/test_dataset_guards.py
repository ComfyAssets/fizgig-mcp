"""The refusals just before each POST, and the files a write may touch beyond the plan."""

import pytest
from dataset_fake import finish, make_lab, writes

import fizgig_mcp.dataset_writes as dataset_writes
from fizgig_mcp.client import Problem, Uncertain
from fizgig_mcp.dataset_screen import taken_names
from fizgig_mcp.datasets import Picture, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def queue_on(f, folder):
    f.run_state["web_queue"]["items"] = [
        dict(id="q1", family="test", lora="next", image_folder=str(folder))
    ]


def starting_here(f):
    f.run_state.update(state="starting", image_folder=str(f.folder))


# -- MEDIUM 6: the worker's own refusal, after run_experiment's checks


@pytest.mark.parametrize(
    "flip",
    [
        lambda f: f.train_here(paused=True),
        starting_here,
        lambda f: queue_on(f, f.folder),
    ],
    ids=["paused", "starting", "queued"],
)
def test_worker_refuses_a_run_that_appears_before_the_post(ds, flip):
    f, w = ds
    plan = w.plan_image_prep("current", "Resize Only")
    f.on_worker_read = lambda: flip(f)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "busy" and r["busy"], r
    assert not writes(f)


def test_worker_refuses_sam_when_a_run_starts_elsewhere(ds):
    f, w = ds
    f.sam = "/models/sam3.1.pt"
    plan = w.plan_masks("current", sam_include=["person"])
    f.on_worker_read = f.train_elsewhere
    r = finish(w, plan["plan_id"])
    assert r["state"] == "busy" and "needs the GPU" in r["detail"]
    assert not writes(f)


def test_set_stops_when_a_run_is_queued_between_saves(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "set", images=[IDS["a"], IDS["b"]], texts=["zwxem, 1", "zwxem, 2"]
    )
    f.after_write = lambda route: queue_on(f, f.folder)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and r["done"] == [IDS["a"]]
    assert [p for p, _ in writes(f)] == ["captions/save"]


def test_corrupted_backup_copy_refuses_the_write(ds, monkeypatch):
    f, w = ds
    plan = w.plan_masks("current", kind="person", overwrite=True)

    def bad_copy(src, dst):
        open(dst, "wb").write(b"corrupt")

    monkeypatch.setattr(dataset_writes.shutil, "copy2", bad_copy)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "Backup copy failed" in r["detail"]
    assert not writes(f)


def test_a_dataset_changed_during_the_mask_backup_is_refused(ds, monkeypatch):
    f, w = ds
    plan = w.plan_masks("current", kind="person", overwrite=True)
    copy = dataset_writes.shutil.copy2

    def slow_copy(src, dst):
        copy(src, dst)
        (f.folder / "added.png").write_bytes(b"a new picture")

    monkeypatch.setattr(dataset_writes.shutil, "copy2", slow_copy)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "changed since the preview" in r["detail"]
    assert not writes(f)


def test_a_fizgig_restart_during_the_mask_backup_is_refused(ds, monkeypatch):
    f, w = ds
    plan = w.plan_masks("current", kind="person", overwrite=True)
    copy, read = dataset_writes.shutil.copy2, w.client.read
    state = dict(restarted=False, login=False)

    def slow_copy(src, dst):
        copy(src, dst)
        state["restarted"] = True

    def restarted_read(path, *args, **kwargs):
        if state["restarted"] and path == "/":
            state["login"] = True
            return 200, b'<meta name="fizgig-token" content="after-restart">'
        if state["restarted"] and not state["login"]:
            return 401, b"{}"
        w.client.http.headers["X-Fizgig-Token"] = "fake-token"  # all the fake knows
        return read(path, *args, **kwargs)

    monkeypatch.setattr(dataset_writes.shutil, "copy2", slow_copy)
    monkeypatch.setattr(w.client, "read", restarted_read)
    r = finish(w, plan["plan_id"])
    assert state["login"] and r["state"] == "failed"
    assert "Fizgig restarted" in r["detail"] and not writes(f)


# -- MEDIUM 5: a run queued on the dataset


def test_a_run_queued_on_the_dataset_is_refused(ds):
    f, w = ds
    queue_on(f, f.folder)
    with pytest.raises(Problem, match="queued on this dataset"):
        w.plan_image_prep("current", "Resize Only")
    with pytest.raises(Problem, match="queued on this dataset"):
        w.plan_caption_edit("current", "add", end="film grain")


def test_a_run_queued_on_another_folder_allows_a_cpu_step(ds):
    f, w = ds
    other = f.root / "other"
    other.mkdir()
    queue_on(f, other)
    assert w.plan_image_prep("current", "Resize Only")["plan_id"]


# -- MEDIUM 3: every caption-extension file is bound


def test_a_new_caption_file_breaks_the_plan(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    (f.folder / "notes.txt").write_text("red jacket notes", encoding="utf-8")
    with pytest.raises(Problem):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)


def test_worker_refuses_a_caption_file_that_appears_before_the_post(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    f.on_worker_read = lambda: (f.folder / "notes.txt").write_text(
        "red jacket", encoding="utf-8"
    )
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "caption" in r["detail"], r
    assert not writes(f)
    assert (f.folder / "notes.txt").read_text(encoding="utf-8") == "red jacket"


# -- MEDIUM 4: the move-out destination


def dupes_scan(f, w):
    scan = w.plan_dataset_screen("current", "scan", checks=["duplicates"])
    return finish(w, scan["plan_id"])["experiment_id"]


def exclude_a(w, exp):
    return w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["duplicates"],
        exclude=[IDS["a"]],
        scan_experiment=exp,
    )


def test_exclude_refuses_a_caption_name_taken_in_the_destination(ds):
    f, w = ds
    exp = dupes_scan(f, w)
    dest = f.folder / "excluded_duplicates"
    dest.mkdir()
    (dest / "a.txt").write_text("an earlier cleanup", encoding="utf-8")
    with pytest.raises(Problem, match="excluded_duplicates"):
        exclude_a(w, exp)


def test_exclude_refuses_a_mask_name_taken_at_execution(ds):
    f, w = ds
    exp = dupes_scan(f, w)
    plan = exclude_a(w, exp)
    dest = f.folder / "excluded_duplicates"

    def taken():
        dest.mkdir()
        (dest / "a-masklabel.png").write_bytes(b"an older mask")

    f.on_worker_read = taken
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed", r
    assert not [p for p, _ in writes(f) if p == "dupes/move"]
    assert (dest / "a-masklabel.png").read_bytes() == b"an older mask"


def test_exclude_fails_when_a_destination_file_is_lost(ds):
    f, w = ds
    exp = dupes_scan(f, w)
    dest = f.folder / "excluded_duplicates"
    dest.mkdir()
    (dest / "older.txt").write_text("keep me", encoding="utf-8")
    plan = exclude_a(w, exp)
    original = f.do_dupes_move

    def clobber(b):
        reply = original(b)
        (dest / "older.txt").write_text("overwritten", encoding="utf-8")
        return reply

    f.do_dupes_move = clobber
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and "destination" in r["detail"], r
    assert r["result"]["destination_lost"] == 1


# -- LOW 7: a poll deadline while the job still runs


def short_poll():
    for _ in range(3):
        yield
    raise Uncertain("Polling deadline reached. Check Fizgig.")


def test_prep_job_still_running_at_the_deadline_is_unknown(ds, monkeypatch):
    f, w = ds
    monkeypatch.setattr(dataset_writes, "poll", short_poll)
    plan = w.plan_masks("current", kind="person")
    f.after_write = lambda route: f.job.update(state="running")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown", r
    assert "still running in Fizgig" in r["detail"]


def test_look_scan_still_running_at_the_deadline_is_unknown(ds, monkeypatch):
    f, w = ds
    monkeypatch.setattr(dataset_writes, "poll", short_poll)
    plan = w.plan_dataset_screen(
        "current", "scan", checks=["look"], baselines=[IDS["a"], IDS["b"], IDS["c"]]
    )
    f.after_write = lambda route: f.look.update(state="running")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown", r
    assert "still running in Fizgig" in r["detail"]


def test_dupes_scan_still_running_at_the_deadline_is_unknown(ds, monkeypatch):
    f, w = ds
    monkeypatch.setattr(dataset_writes, "poll", short_poll)
    plan = w.plan_dataset_screen("current", "scan", checks=["duplicates"])

    def scanning(route):
        for job in f.dupes.values():
            job["stage"] = "scanning"

    f.after_write = scanning
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown", r
    assert "still running in Fizgig" in r["detail"]


# -- LOW 8: two pictures, one caption file


def test_set_refuses_two_pictures_sharing_a_caption_file(ds):
    f, w = ds
    (f.folder / "a.jpg").write_bytes(b"another a")
    with pytest.raises(Problem, match="same caption file"):
        w.plan_caption_edit(
            "current",
            "set",
            images=[IDS["a"], image_id("a.jpg")],
            texts=["zwxem, one", "zwxem, two"],
        )
    assert not writes(f)


def test_exclude_refuses_a_linked_destination(ds):
    f, w = ds
    exp = dupes_scan(f, w)
    elsewhere = f.root / "elsewhere"
    elsewhere.mkdir()
    (f.folder / "excluded_duplicates").symlink_to(elsewhere)
    with pytest.raises(Problem, match="link"):
        exclude_a(w, exp)
    assert not [p for p, _ in writes(f) if p == "dupes/move"]


def test_exclude_refuses_a_txt_caption_taken_with_another_caption_extension(ds):
    f, w = ds
    (f.folder / "a.caption").write_text("zwxem, a", encoding="utf-8")
    exp = dupes_scan(f, w)
    dest = f.folder / "excluded_duplicates"
    dest.mkdir()
    (dest / "a.txt").write_text("an earlier cleanup", encoding="utf-8")
    with pytest.raises(Problem, match="excluded_duplicates"):
        w.plan_dataset_screen(
            "current",
            "exclude",
            checks=["duplicates"],
            exclude=[IDS["a"]],
            scan_experiment=exp,
            caption_ext=".caption",
        )


# -- N3: two excluded pictures sharing one stem


def test_taken_names_counts_a_shared_caption_once(tmp_path):
    folder, dest = tmp_path, tmp_path / "excluded_duplicates"
    (folder / "a.txt").write_text("zwxem", encoding="utf-8")
    (folder / "a-masklabel.png").write_bytes(b"m")
    pics = [
        Picture(n, (1, 1), "a.txt", (1, 1), "a-masklabel.png", (1, 1))
        for n in ("a.png", "a.jpg")
    ]
    assert taken_names(folder, dest, pics, ".txt") == 0


# -- test gap: an orphan caption file appearing after the preview


def test_an_unrelated_caption_file_breaks_the_plan(ds):
    f, w = ds
    plan = w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    )
    (f.folder / "notes.txt").write_text("nothing to replace here", encoding="utf-8")
    with pytest.raises(Problem):
        w.run_experiment(plan["plan_id"])
    assert not writes(f)
