"""Stage A: dataset handles and the three read-only tools against a synthetic Fizgig."""

import json

import pytest
from dataset_fake import make_lab, private

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import image_id, snapshot


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def test_snapshot_pairs_captions_and_masks(ds):
    f, _ = ds
    (f.folder / "B-MaskLabel.webp").write_bytes(b"odd case")
    snap = snapshot(f.folder)
    by = {p.name: p for p in snap.pictures}
    assert sorted(by) == [f"{s}.png" for s in "abcdef"]
    assert by["a.png"].caption == "a.txt" and by["f.png"].caption is None
    assert by["a.png"].mask == "a-masklabel.png" and by["e.png"].mask is None
    before = snap.binding
    (f.folder / "a.txt").write_text("changed caption, longer", encoding="utf-8")
    assert snapshot(f.folder).binding != before


def test_dataset_refs_resolve_to_one_handle(ds):
    f, w = ds
    current, folder = w.dataset("current")
    assert folder == f.folder and current.startswith("ds-")
    run = w.list_runs()["runs"][0]["run"]
    assert w.dataset(run)[0] == current
    assert w.dataset(current)[1] == f.folder
    with pytest.raises(Problem, match="Unknown dataset"):
        w.dataset("nowhere")


def test_writes_need_the_allowlist(ds, monkeypatch):
    f, w = ds
    w.writable(f.folder)
    monkeypatch.setenv("FIZGIG_DATASETS", json.dumps([str(f.root / "elsewhere")]))
    with pytest.raises(Problem, match="outside FIZGIG_DATASETS"):
        w.writable(f.folder)
    monkeypatch.delenv("FIZGIG_DATASETS")
    with pytest.raises(Problem, match="set FIZGIG_DATASETS"):
        w.writable(f.folder)


# -- get_training_status


def test_status_when_idle(ds):
    f, w = ds
    s = w.get_training_status()
    assert s["training"]["state"] == "idle" and s["training"]["run"] is None
    assert s["dataset_locked"] is None
    assert s["jobs"]["prep"] == "idle" and s["jobs"]["studio"] == "idle"
    assert s["gpu"] == dict(
        vram_used_gb=6.0, vram_total_gb=24.0, vram_peak_gb=8.0, ram_used_gb=16.0
    )
    assert ("GET", "prep/status") in f.calls and "log" not in json.dumps(s)


def test_status_while_training_names_no_path(ds):
    f, w = ds
    f.train_here()
    f.job["log"] = f"resizing {f.folder}/a.png"
    f.run_state["web_queue"]["items"] = [
        dict(
            id="1",
            family="test",
            lora="next-lora",
            image_folder=str(f.folder),
            continues=False,
        ),
        dict(
            id="2",
            kind="captions",
            family="",
            lora="",
            image_folder=str(f.folder),
            continues=True,
        ),
    ]
    s = w.get_training_status()
    t = s["training"]
    assert (t["state"], t["epoch"], t["percent"], t["eta"]) == (
        "running",
        3,
        30.0,
        "0:42:00",
    )
    assert t["run"] == w.list_runs()["runs"][0]["run"]
    assert s["dataset_locked"] == w.dataset("current")[0]
    assert [i["kind"] for i in s["queue"]["items"]] == ["training", "captions"]
    private(f, s)
    assert "next-lora" not in json.dumps(s)


def test_unknown_run_state_is_not_idle(ds):
    f, w = ds
    f.run_state["state"] = "teleporting"
    assert w.get_training_status()["training"]["state"] == "unknown"


def test_paused_run_locks_its_dataset(ds):
    f, w = ds
    f.train_here(paused=True)
    s = w.get_training_status(include_queue=False)
    assert s["training"]["paused"] and s["dataset_locked"]
    assert "queue" not in s


# -- get_training_signals


def test_signals_for_a_finished_run(ds):
    f, w = ds
    run = w.list_runs()["runs"][0]["run"]
    s = w.get_training_signals(run, maps=True, limit=1)
    loss = s["loss"]
    assert loss["steps"] == 70 and loss["epochs"] == 7
    assert loss["slope_last_5_epochs"] == pytest.approx(-0.02)
    assert loss["lr_last"] == 1e-4 and loss["running_avg_last"] == 0.37
    per = s["per_image"]
    assert (
        per["counts_by_verdict"]["stuck"] == 1 and per["counts_by_verdict"]["easy"] == 1
    )
    assert per["flagged_total"] == 2 and len(per["flagged"]) == 1
    assert per["flagged"][0]["image"] == image_id("a.png")
    assert s["maps"]["keys"] == 2 and s["maps"]["epochs"] == [1, 2]
    assert s["maps"]["per_key"][0]["epochs"][0] == [1, 0.5, 0.5]
    private(f, s)


def test_signals_without_a_loss_log(ds):
    f, w = ds
    f.image_loss_log = False  # the runs flag says yes: the route answers 404
    f.maps = False
    run = w.list_runs()["runs"][0]["run"]
    s = w.get_training_signals(run)
    assert s["availability"] == dict(
        loss=True,
        image_loss=False,
        maps=False,
        log=False,
        loss_tied_to_run=True,
        image_loss_tied_to_run=True,
    )
    assert s["per_image"] is None and "maps" not in s


def test_live_signals_while_idle_are_empty(ds):
    f, w = ds
    s = w.get_training_signals("live")
    assert (
        s["run"] is None and s["loss"]["steps"] == 0 and s["loss"]["epoch_mean"] == []
    )
    assert "per_image" not in s


def test_live_signals_while_training(ds):
    f, w = ds
    f.train_here()
    s = w.get_training_signals()
    assert s["live"] and s["loss"]["steps"] == 70 and s["per_image"]["live"]


# -- inspect_dataset


def test_inspect_counts(ds):
    f, w = ds
    r = w.inspect_dataset("current")
    assert r["pictures"] == 6
    assert r["captions"]["missing"] == 1 and r["captions"]["empty"] == 1
    assert r["captions"]["present"] == 5
    assert r["masks"]["with"] == 4 and r["masks"]["without"] == 2
    assert r["masks"]["kinds_available"] == ["head", "person"]
    assert not r["masks"]["sam_available"]
    assert r["look"]["scanned"] is False and r["duplicates"]["scanned"] is False
    assert r["loss_watch"]["verdicts"] == {"stuck": 1, "easy": 1}
    assert r["loss_watch"]["run"] == w.list_runs()["runs"][0]["run"]
    assert r["agrees_with_fizgig"] and not r["locked_by_training"]
    assert any("no mask" in x for x in r["next_checks"])
    private(f, r)
    assert ("POST", "dupes/status") in f.calls and not [
        p for p in f.posts if p[0] != "dupes/status"
    ]


def test_inspect_lists_the_ids_the_plans_accept(ds):
    f, w = ds
    r = w.inspect_dataset("current")
    rows = r["images"]
    assert len(rows) == 6 and r["next_cursor"] is None
    assert rows[0] == dict(image=image_id("a.png"), caption="ok", mask=True)
    assert rows[4] == dict(image=image_id("e.png"), caption="empty", mask=False)
    assert rows[5] == dict(image=image_id("f.png"), caption="missing", mask=False)
    ids = [x["image"] for x in rows]
    assert w.plan_picture_removal(r["dataset"], ids[:2])["moves"] == 2
    assert w.plan_recaption(r["dataset"], ids[:2])["pictures"] == 2


def test_inspect_pages_the_ids_only(ds):
    f, w = ds
    every = [x["image"] for x in w.inspect_dataset("current")["images"]]
    first = w.inspect_dataset("current", limit=4)
    assert first["pictures"] == 6 and first["next_cursor"] == 4
    rest = w.inspect_dataset("current", limit=4, cursor=first["next_cursor"])
    assert rest["next_cursor"] is None
    assert [x["image"] for x in first["images"] + rest["images"]] == every


def test_inspect_reports_look_only_for_this_folder(ds):
    f, w = ds
    f.look = dict(
        state="done", folder=str(f.root / "other"), rows=[dict(verdict="match")]
    )
    assert w.inspect_dataset("current")["look"]["scanned"] is False
    f.look["folder"] = str(f.folder)
    look = w.inspect_dataset("current")["look"]
    assert look["scanned"] and look["verdicts"] == {"match": 1}


def test_inspect_while_training_there(ds):
    f, w = ds
    f.train_here()
    assert w.inspect_dataset("current")["locked_by_training"]


def test_plateau_needs_ten_epochs():
    from fizgig_mcp.training_status import loss_summary

    def summary(values):
        return loss_summary(
            dict(epoch_mean=[[10 * e, e, v] for e, v in enumerate(values, 1)])
        )

    early = summary([0.549, 0.540, 0.534, 0.529, 0.525])  # live MOSS, epochs 1-5
    assert early["plateau"] is None and "Too few epochs" in early["plateau_reason"]
    assert summary([0.5] * 9)["plateau"] is None
    assert summary([0.6, 0.58, 0.56, 0.54, 0.52] + [0.5] * 5)["plateau"] is True
    falling = summary([0.6 - 0.02 * e for e in range(12)])
    assert falling["plateau"] is False and "still move" in falling["plateau_reason"]
