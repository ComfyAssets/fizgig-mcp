"""Every dataset and settings write, reported the same in every view.

Each operation handles two files. Each outcome is read from the worker's own record, the
stored row, get_experiment, list_experiments (also by state), a repeated submission and the
dashboard, which shows picture experiments only and must refuse these.
"""

import json
import os
import shutil
import threading
import time

import httpx
import pytest
from dataset_fake import finish, make_lab, writes
from platform_marks import unix_modes
from settings_fake import TrainingForm
from test_training_settings import SWITCH, desk  # noqa: F401

from fizgig_mcp import dashboard, dataset_captions, dataset_writes
from fizgig_mcp.client import Client, Problem
from fizgig_mcp.datasets import file_sha, image_id
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader, Store

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}
AB = [IDS["a"], IDS["b"]]


def removal(w):
    return w.plan_picture_removal("current", AB)


def restore(w):
    return w.plan_picture_restore(finish(w, removal(w)["plan_id"])["experiment_id"])


def recaption(w):
    return w.plan_recaption("current", AB)


def caption_restore(w):
    return w.plan_caption_restore(finish(w, recaption(w)["plan_id"])["experiment_id"])


def captions_set(w):
    return w.plan_caption_edit(
        "current", "set", images=AB, texts=["zwxem 1", "zwxem 2"]
    )


def captions_replace(w):
    return w.plan_caption_edit("current", "replace", find="red", replace="blue")


def masks(w):
    return w.plan_masks("current", kind="person")  # e and f have none


def prep(w):
    return w.plan_image_prep("current", "Resize Only")


def scan(w):
    return w.plan_dataset_screen(
        "current", "scan", checks=["look", "duplicates"], baselines=[*AB, IDS["c"]]
    )


def exclude(w):
    done = finish(w, scan(w)["plan_id"])
    return w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["look"],
        exclude=[IDS["e"], IDS["f"]],
        scan_experiment=done["experiment_id"],
    )


PLANS = {
    p.__name__: p
    for p in (
        removal,
        restore,
        recaption,
        caption_restore,
        captions_set,
        captions_replace,
        masks,
        prep,
        scan,
        exclude,
    )
}
# Plans that send one request per file or check; the others send a single one.
SEVERAL = {
    "removal": "captions/remove",
    "caption_restore": "captions/save",
    "captions_set": "captions/save",
    "scan": "dupes/scan",
}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def watch(w):
    """The worker's own record objects, in the order they were started."""
    seen, real = [], w.work

    def work(r, lock, guard):
        seen.append(r)
        real(r, lock, guard)

    w.work = work
    return seen


def same_everywhere(f, w, plan_id, state, worker=None):
    """The record, after checking that every view gives it."""
    exp = plan_id.replace("plan-", "exp-", 1)
    r = w.get_experiment(exp)
    assert r["state"] == state, r
    assert SnapshotReader(w.client.url).get("exp", exp) == r
    if worker is not None:
        assert json.loads(json.dumps(worker)) == r
    completed = 1 if state == "complete" else 0
    assert (r["completed"], r["total"]) == (completed, 1)
    assert bool(r.get("partial")) == (state == "partial")
    if state != "unknown":
        assert r.get("progress") != "running"
    for filters in ({}, dict(state=state), dict(operation=r["plan"]["operation"])):
        rows = w.list_experiments(limit=100, **filters)["experiments"]
        row = next(x for x in rows if x["experiment_id"] == exp)
        assert row["state"] == state
        assert row["progress"] == dict(unit="steps", completed=completed, planned=1)
    sent = len(f.posts)
    assert w.run_experiment(plan_id) == r and len(f.posts) == sent
    with pytest.raises(Problem, match="Select a Royale"):
        dashboard.project(SnapshotReader(w.client.url), exp)
    return r


def run(f, w, name, state, before=None):
    """Plan the operation, let before() arrange a fault, run it and check every view."""
    seen = watch(w)
    plan = PLANS[name](w)
    if before:
        before()
    finish(w, plan["plan_id"])
    return same_everywhere(f, w, plan["plan_id"], state, seen[-1])


@pytest.mark.parametrize("name", PLANS)
def test_two_files_succeed(ds, name):
    f, w = ds
    r = run(f, w, name, "complete")
    assert not r.get("remaining") and "detail" not in r
    assert r["write"] == "acknowledged"
    if name in ("removal", "captions_set", "caption_restore"):
        assert r["done"] == AB
    if name == "recaption":
        assert r["progress"] == dict(done=2, total=2)


def fail_second(f, name, monkeypatch):
    """Make the second file, or the second request, go wrong after the first went well."""
    if name in SEVERAL:
        done = sum(1 for p, _ in f.posts if p == SEVERAL[name])
        f.fault, f.fault_route = "error_400", SEVERAL[name]
        f.fault_at = done + (1 if name == "scan" else 2)
    elif name == "recaption":
        f.ai_fails = {"b"}
    elif name == "restore":
        real = f.do_captions_restore
        monkeypatch.setattr(
            f,
            "do_captions_restore",
            lambda b: real(dict(b, moved=[m for m in b["moved"] if m[0][0] == "a"])),
        )
    elif name == "masks":

        def stopped(b):
            (f.folder / "e-masklabel.png").write_bytes(b"new")
            log = "Stopped after 5 of 6 pictures: 1 mask(s) written, 4 already there kept."
            f.job = dict(state="done", folder=str(f.folder), log=log)
            return dict(ok=True)

        monkeypatch.setattr(f, "do_masks_make", stopped)
    elif name == "prep":

        def failed(b):
            (f.folder / "originals").mkdir()
            shutil.move(f.folder / "a.png", f.folder / "originals" / "a.png")
            (f.folder / "a_new.png").write_bytes(b"resized")
            f.job = dict(state="failed", folder=str(f.folder), log="")
            return dict(ok=True)

        monkeypatch.setattr(f, "do_prep_run", failed)
    elif name == "exclude":
        real = f.do_look_move
        monkeypatch.setattr(
            f, "do_look_move", lambda b: real(dict(b, paths=b["paths"][:1]))
        )


# captions_replace is one request that Fizgig refuses or applies whole.
@pytest.mark.parametrize("name", [n for n in PLANS if n != "captions_replace"])
def test_one_of_two_fails(ds, name, monkeypatch):
    f, w = ds
    r = run(f, w, name, "partial", lambda: fail_second(f, name, monkeypatch))
    assert r["partial"] is True
    assert r["detail"]
    if name in ("removal", "captions_set", "caption_restore"):
        assert r["done"] == AB[:1] and r["remaining"] == AB[1:]
    if name in ("captions_set", "caption_restore"):
        assert r["result"]["changed"] == 1 and r["result"]["mismatched"] == 0


@pytest.mark.parametrize("name", PLANS)
def test_the_last_acknowledgement_is_lost(ds, name):
    f, w = ds
    route = {
        **SEVERAL,
        "restore": "captions/restore",
        "recaption": "captions/ai",
        "captions_replace": "captions/replace",
        "masks": "masks/make",
        "prep": "prep/run",
        "exclude": "look/move",
    }[name]

    def lose():
        f.fault, f.fault_route = "timeout_after_send", route
        f.fault_at = sum(1 for p, _ in f.posts if p == route) + (
            2 if name in SEVERAL and name != "scan" else 1
        )
        if name == "captions_replace":
            f.fault_at += 1  # run_experiment's own dry run

    # A plan that saves captions one by one, or scans twice, keeps what it has checked.
    kept = name in ("captions_set", "caption_restore", "scan")
    r = run(f, w, name, "partial" if kept else "unknown", lose)
    assert r["write"] == "sent" and r["detail"]
    if name in ("captions_set", "caption_restore"):
        assert r["after_lost_reply"] == dict(image=IDS["b"], as_planned=True)
        assert r["result"]["changed"] == 1


def die_at(f, w, n):
    """The process ends right after Fizgig applied the nth write: nothing is saved after."""
    count = []

    def dies(route):
        count.append(route)
        if len(count) == n:
            f.dead = threading.current_thread()
            w.store.put = lambda *args: None
            raise SystemExit

    f.after_write = dies


def killed(f, w, plan_id):
    """Submit the plan, wait for its worker to die and open the state in a new process."""
    f.dead = None
    w.run_experiment(plan_id)
    for _ in range(3000):
        if f.dead:
            break
        time.sleep(0.01)
    f.dead.join(5)
    assert not f.dead.is_alive()
    f.after_write = None
    c = Client(httpx.MockTransport(f))
    again = Workbench(c, Store(c.url))
    again.comfy = w.comfy
    return again


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
@pytest.mark.parametrize("name", PLANS)
def test_a_restart_during_the_last_request(ds, name):
    f, w = ds
    plan_id = PLANS[name](w)["plan_id"]
    die_at(f, w, 2 if name in SEVERAL else 1)
    again = killed(f, w, plan_id)
    r = same_everywhere(f, again, plan_id, "unknown")
    assert "interrupted" in r["detail"] and r["write"] == "sent"
    if name in ("removal", "captions_set", "caption_restore"):
        assert r["done"] == AB[:1]


@pytest.mark.parametrize("name", PLANS)
def test_an_edit_before_the_first_request_is_kept(ds, name):
    f, w = ds
    seen = watch(w)
    plan_id = PLANS[name](w)["plan_id"]
    sent = len(writes(f))
    f.on_worker_read = lambda: (f.folder / "b.txt").write_text(
        "my newer edit", encoding="utf-8"
    )
    finish(w, plan_id)
    same_everywhere(f, w, plan_id, "failed", seen[-1])
    assert len(writes(f)) == sent
    assert (f.folder / "b.txt").read_text(encoding="utf-8") == "my newer edit"


@pytest.mark.parametrize("name", ["removal", "captions_set", "caption_restore"])
def test_an_edit_between_two_requests_is_kept(ds, name):
    f, w = ds

    def edit():
        f.after_write = lambda route: (f.folder / "b.txt").write_text(
            "my newer edit", encoding="utf-8"
        )

    r = run(f, w, name, "partial", edit)
    assert r["done"] == AB[:1] and r["remaining"] == AB[1:]
    assert "changed during the plan" in r["detail"]
    assert (f.folder / "b.txt").read_text(encoding="utf-8") == "my newer edit"


@pytest.mark.parametrize("target", ["b.txt", "fizgig_detail_crops/1mp/b.txt"])
def test_an_edit_during_the_backup_of_a_replace_is_kept(ds, monkeypatch, target):
    f, w = ds
    crops = f.folder / "fizgig_detail_crops" / "1mp"
    crops.mkdir(parents=True)
    (crops / "b.txt").write_text("zwxem, a red crop", encoding="utf-8")
    real = w.backup

    def backup(*args):
        shas = real(*args)
        (f.folder / target).write_text("zwxem, my RED edit", encoding="utf-8")
        return shas

    monkeypatch.setattr(w, "backup", backup)
    r = run(f, w, "captions_replace", "failed")
    assert "changed since the preview" in r["detail"] and not writes(f)
    assert (f.folder / target).read_text(encoding="utf-8") == "zwxem, my RED edit"


@pytest.mark.parametrize("name", PLANS)
def test_a_folder_swapped_after_the_preview_refuses_the_plan(ds, name):
    f, w = ds
    plan = PLANS[name](w)
    sent = len(writes(f))
    f.folder.rename(f.root / "moved away")
    shutil.copytree(f.root / "moved away", f.folder)  # same names, sizes and times
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(plan["plan_id"])
    assert len(writes(f)) == sent


def test_a_folder_without_an_identity_is_not_planned(ds, monkeypatch):
    f, w = ds
    monkeypatch.setattr(dataset_writes, "folder_id", lambda folder: None)
    with pytest.raises(Problem, match="missing or"):
        removal(w)


@pytest.mark.parametrize("name", ["captions_set", "caption_restore"])
def test_a_folder_swapped_between_two_saves_is_not_followed(ds, name):
    f, w = ds
    outside = f.root / "outside"
    outside.mkdir()
    if name == "caption_restore":
        (f.folder / "b.txt").write_bytes(ENCODINGS["cp1252"])
        done = finish(w, recaption(w)["plan_id"])
        (f.folder / "b.txt").unlink()  # absent at the preview, as in the other folder
        plan = w.plan_caption_restore(done["experiment_id"])
    else:
        (f.folder / "b.txt").unlink()
        plan = captions_set(w)
    sent = len(writes(f))

    def swap(route):
        f.folder.rename(f.root / "moved away")
        f.folder.symlink_to(outside)

    f.after_write = swap
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and "folder was moved or replaced" in r["detail"]
    assert r["done"] == AB[:1] and r["remaining"] == AB[1:]
    assert list(outside.iterdir()) == [] and len(writes(f)) == sent + 1


@pytest.mark.parametrize("name", PLANS)
def test_simultaneous_submissions_run_once(ds, name):
    f, w = ds
    seen = watch(w)
    plan_id = PLANS[name](w)["plan_id"]
    started, replies = len(seen), []
    threads = [
        threading.Thread(target=lambda: replies.append(w.run_experiment(plan_id)))
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    finish(w, plan_id)
    assert len(seen) == started + 1 and len(replies) == 6
    assert {x["experiment_id"] for x in replies} == {plan_id.replace("plan-", "exp-")}
    same_everywhere(f, w, plan_id, "complete", seen[-1])


# -- restores: exact bytes, and no newer edit lost without saying so


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_restored_removal_gives_every_byte_back_after_a_restart(ds):
    f, w = ds
    before = {p.name: file_sha(p) for p in f.folder.iterdir()}
    plan_id = removal(w)["plan_id"]
    die_at(f, w, 2)
    again = killed(f, w, plan_id)
    back = again.plan_picture_restore(plan_id.replace("plan-", "exp-"))
    assert back["images"] == AB[:1]  # b's reply never came: only its file is moved
    assert finish(again, back["plan_id"])["state"] == "complete"
    for name in ("a.png", "a.txt", "a-masklabel.png"):
        assert file_sha(f.folder / name) == before[name]
    assert file_sha(f.folder / "removed" / "b.png") == before["b.png"]


def test_a_removal_whose_only_reply_was_lost_does_not_claim_nothing_moved(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "captions/remove"
    r = finish(w, removal(w)["plan_id"])
    with pytest.raises(Problem, match="may have moved") as e:
        w.plan_picture_restore(r["experiment_id"])
    assert "Nothing was moved" not in str(e.value)


ENCODINGS = {
    "cp1252": "zwxem, caf\u00e9".encode("cp1252"),
    "bom": b"\xef\xbb\xbfzwxem, words",
    "utf16": "zwxem, words\n".encode("utf-16"),
    "crlf": b"zwxem, one\r\ntwo\r\n",
}


@pytest.mark.parametrize("kind", ENCODINGS)
def test_a_caption_restore_gives_exact_bytes_back(ds, kind):
    f, w = ds
    raw = ENCODINGS[kind]
    (f.folder / "a.txt").write_bytes(raw)
    (f.folder / "a.txt").chmod(0o640)
    plain = (f.folder / "b.txt").read_bytes()
    r = run(f, w, "caption_restore", "complete")
    assert r["result"]["changed"] == 2 and r["result"]["mismatched"] == 0
    assert (f.folder / "a.txt").read_bytes() == raw
    if os.name == "posix":
        assert (f.folder / "a.txt").stat().st_mode & 0o777 == 0o640
    assert (f.folder / "b.txt").read_bytes() == plain
    # On Windows Fizgig would write CR CR LF, so the MCP puts that file back too.
    assert r["plan"]["written_directly"] == (kind != "crlf" or os.linesep != "\n")
    assert not [p for p in f.folder.iterdir() if "fizgig-mcp" in p.name]


def direct_restore(f, w):
    (f.folder / "a.txt").write_bytes(ENCODINGS["cp1252"])
    done = finish(w, recaption(w)["plan_id"])
    return done["experiment_id"]


@unix_modes
@pytest.mark.parametrize(("now", "expected"), [(0o600, 0o600), (None, 0o644)])
def test_a_direct_restore_keeps_the_current_permissions(ds, now, expected):
    f, w = ds
    path = f.folder / "a.txt"
    path.touch()
    path.chmod(0o644)
    exp = direct_restore(f, w)
    path.chmod(now) if now else path.unlink()
    r = finish(w, w.plan_caption_restore(exp, AB[:1])["plan_id"])
    assert r["state"] == "complete", r
    assert path.stat().st_mode & 0o777 == expected


@pytest.mark.parametrize("change", ["edit", "folder"])
def test_a_change_while_a_direct_restore_is_staged_is_kept(ds, monkeypatch, change):
    f, w = ds
    exp = direct_restore(f, w)
    plan = w.plan_caption_restore(exp, AB[:1])
    real = dataset_captions.tempfile.mkstemp

    def staged(*args):
        made = real(*args)
        if change == "edit":
            (f.folder / "a.txt").write_text("my newer edit", encoding="utf-8")
        else:
            shutil.copytree(f.folder, f.root / "outside")
            f.folder.rename(f.root / "moved away")
            f.folder.symlink_to(f.root / "outside")
        return made

    before = (f.folder / "a.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(dataset_captions.tempfile, "mkstemp", staged)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "Fizgig acknowledged" not in r["detail"]
    kept = "my newer edit" if change == "edit" else before
    assert (f.folder / "a.txt").read_text(encoding="utf-8") == kept
    # A swapped-in folder is not touched, not even to clean up.
    left = [p for p in f.folder.iterdir() if "fizgig-mcp" in p.name]
    assert len(left) == (0 if change == "edit" else 1)


def test_a_stop_after_a_direct_restore_does_not_name_fizgig(ds):
    f, w = ds
    (f.folder / "b.txt").write_bytes(ENCODINGS["cp1252"])
    plan = w.plan_caption_restore(direct_restore(f, w))
    real = w.still_allowed

    def edit(*args):
        (f.folder / "b.txt").write_text("my newer edit", encoding="utf-8")
        real(*args)

    w.still_allowed = edit
    r = finish(w, plan["plan_id"])
    assert r["state"] == "partial" and "files did change" in r["detail"]
    assert "Fizgig acknowledged" not in r["detail"]


def test_a_damaged_backup_is_not_put_back(ds):
    f, w = ds
    (f.folder / "a.txt").write_bytes(ENCODINGS["cp1252"])
    done = finish(w, recaption(w)["plan_id"])
    plan = w.plan_caption_restore(done["experiment_id"])
    now = (f.folder / "a.txt").read_bytes()
    saved = w.store.root / "backups" / done["experiment_id"] / "a.txt"
    f.on_worker_read = lambda: saved.write_bytes(b"damaged")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and "backup" in r["detail"]
    assert (f.folder / "a.txt").read_bytes() == now


def test_a_caption_restore_says_which_edits_it_would_overwrite(ds):
    f, w = ds
    done = finish(w, recaption(w)["plan_id"])
    (f.folder / "a.txt").write_text("zwxem, my own edit", encoding="utf-8")
    plan = w.plan_caption_restore(done["experiment_id"])
    assert plan["edited_since"] == AB[:1] and plan["edits_unknown"] == []
    assert any("Overwrites 1 caption(s) edited" in e for e in plan["effects"])


def test_a_caption_restore_does_not_claim_no_edits_after_a_lost_recaption(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "captions/ai"
    done = finish(w, recaption(w)["plan_id"])
    (f.folder / "a.txt").write_text("zwxem, my own edit", encoding="utf-8")
    plan = w.plan_caption_restore(done["experiment_id"])
    assert plan["edited_since"] == [] and plan["edits_unknown"] == AB
    assert any("cannot tell" in e for e in plan["effects"])


# -- the training form


@pytest.fixture
def form(desk):  # noqa: F811
    return desk


def save_form(form, state, before=None):
    f, w = form
    assert isinstance(f, TrainingForm)
    seen = watch(w)
    plan_id = w.plan_training_settings(SWITCH)["plan_id"]
    if before:
        before(f)
    finish(w, plan_id)
    return same_everywhere(f, w, plan_id, state, seen[-1])


def test_a_saved_form_is_reported_as_acknowledged(form):
    assert save_form(form, "complete")["write"] == "acknowledged"


def test_a_form_save_whose_reply_was_lost_but_reads_back(form):
    r = save_form(form, "complete", lambda f: setattr(f, "lose", "after"))
    assert r["write"] == "sent" and "response was lost" in r["note"]


def test_a_form_save_that_never_arrived(form):
    r = save_form(form, "unknown", lambda f: setattr(f, "lose", "before"))
    assert r["write"] == "sent" and "response was lost" in r["detail"]


# -- inspect_dataset between pages


def test_picture_ids_and_version_are_the_same_on_every_page_and_call(ds):
    f, w = ds
    whole = w.inspect_dataset("current")
    pages = [w.inspect_dataset("current", limit=2, cursor=c) for c in (0, 2, 4)]
    assert [x for p in pages for x in p["images"]] == whole["images"]
    assert {p["version"] for p in pages} == {whole["version"]}


def test_a_change_between_pages_shows_in_the_version(ds):
    f, w = ds
    first = w.inspect_dataset("current", limit=3)
    (f.folder / "e.png").write_bytes(b"another picture under this name")
    edited = w.inspect_dataset("current", limit=3, cursor=3)
    # The id names the file, whatever it holds: only the version tells.
    assert [x["image"] for x in edited["images"]] == [IDS[s] for s in "def"]
    assert edited["version"] != first["version"]
    (f.folder / "a.png").unlink()
    moved = w.inspect_dataset("current", limit=3, cursor=3)
    assert [x["image"] for x in moved["images"]] == [
        IDS[s] for s in "ef"
    ]  # d is skipped
    assert moved["version"] != edited["version"]
    with pytest.raises(Problem, match="not in this dataset"):
        w.plan_picture_removal("current", [IDS["a"]])
