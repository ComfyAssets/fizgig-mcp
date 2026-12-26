"""A run whose output folder or files are gone is reported as exactly that."""

import shutil
import time
from pathlib import Path

import pytest
import test_run_compare
from dataset_fake import make_lab

from fizgig_mcp import gone
from fizgig_mcp.client import Problem

tour = test_run_compare.tour
scoring = test_run_compare.scoring
two = test_run_compare.two
GONE = "no longer exists"


def refused(*_, **__):
    raise PermissionError


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def test_only_a_missing_path_is_gone(tmp_path, monkeypatch):
    file = tmp_path / "a"
    assert gone.presence(file) == "missing"
    file.write_bytes(b"x")
    assert gone.presence(file) == "present"
    assert gone.presence(file / "below a file") == "missing"
    assert gone.presence("relative/folder") == "unknown"
    assert gone.presence("") == "none" and gone.presence(None) == "none"

    monkeypatch.setattr(gone.os, "stat", refused)
    assert gone.presence(tmp_path) == "unknown" and not gone.is_gone(tmp_path)


def test_a_file_is_no_folder(two, tmp_path):
    w, *_ = two
    folder = tmp_path / "run-two"
    shutil.rmtree(folder)
    folder.write_bytes(b"a file in its place")
    assert gone.presence(folder) == "present"
    assert gone.presence(folder, folder=True) == "missing"
    assert gone.presence(tmp_path, folder=True) == "present"
    row = w.list_runs()["runs"][1]
    assert (row["has_output_folder"], row["output_folder"]) == (False, "missing")


def test_a_link_counts_as_what_it_leads_to(tmp_path):
    (tmp_path / "file").write_bytes(b"x")
    for name in ("file", "nowhere"):
        (tmp_path / f"to-{name}").symlink_to(tmp_path / name)
        assert gone.is_gone(tmp_path / f"to-{name}", folder=True)
    assert gone.is_gone(tmp_path / "to-nowhere")
    assert not gone.is_gone(tmp_path / "to-file")


def test_list_runs_says_whether_the_folder_is_there(two, tmp_path):
    w, *_, runs = two
    shutil.rmtree(tmp_path / "run-two")
    runs += [dict(runs[0], output_dir=""), dict(runs[0], output_dir="output/x")]
    found = w.list_runs()["runs"]
    assert [(r["has_output_folder"], r["output_folder"]) for r in found] == [
        (True, "present"),
        (False, "missing"),
        (False, "none"),
        (True, "unknown"),  # relative to Fizgig, so it cannot be looked up here
    ]


def checkpoints(w, monkeypatch, run, items=()):
    real = w.api
    monkeypatch.setattr(
        w,
        "api",
        lambda route, **kw: (
            dict(items=list(items)) if route == "checkpoints" else real(route, **kw)
        ),
    )
    return w.list_checkpoints(run=run)


def test_list_checkpoints_gives_the_reason_for_an_empty_list(
    two, tmp_path, monkeypatch
):
    w, *_ = two
    run = w.list_runs()["runs"][1]["run"]
    assert "note" not in w.list_checkpoints(run=run)
    left = checkpoints(w, monkeypatch, run)
    assert left["items"] == [] and GONE not in left["note"]
    # Fizgig also lists nothing for a folder it cannot read, or a file seconds old.
    assert "listed no" in left["note"] and "seconds" in left["note"]
    assert "read" in left["note"]
    with monkeypatch.context() as m:
        m.setattr(gone.os, "stat", refused)
        assert checkpoints(w, m, run)["note"] == left["note"]
    shutil.rmtree(tmp_path / "run-two")
    note = checkpoints(w, monkeypatch, run)["note"]
    assert "output folder " + GONE in note and str(tmp_path) not in note


def test_list_checkpoints_of_a_missing_library(two, tmp_path, monkeypatch):
    w, *_ = two
    monkeypatch.setitem(w.libraries, "lost", tmp_path / "lost")
    monkeypatch.setattr(w, "api", lambda route, **kw: dict(items=[]))
    assert "library folder " + GONE in w.list_checkpoints(library="lost")["note"]


def test_compare_runs_tells_a_missing_file_from_a_changed_one(two, tmp_path):
    w, _, _, (a, b), *_ = two
    file = tmp_path / "run-two" / "two-000020.safetensors"
    file.write_bytes(b"another LoRA")
    with pytest.raises(Problem, match="File changed"):
        w.compare_runs(a, b)
    file.unlink()
    with pytest.raises(Problem, match="LoRA file " + GONE):
        w.compare_runs(a, b)
    shutil.rmtree(tmp_path / "run-two")
    with pytest.raises(Problem, match="output folder " + GONE):
        w.compare_runs(a, b)


def test_a_missing_reference_photo_is_not_a_changed_one(two, tmp_path, monkeypatch):
    w, *_ = two
    photo = tmp_path.resolve() / "reference.png"
    photo.write_bytes(b"face")
    monkeypatch.setattr(w, "photos", [photo])
    key = w.list_runs()["references"][0]
    photo.unlink()
    with pytest.raises(Problem, match="reference photo " + GONE):
        w.resolve(key, True)


def advice(f, w, folder):
    f.times = dict(started_at=time.time() - 7200, ended_at=time.time() - 3600)
    real = f.run_record
    f.run_record = lambda: real() | dict(output_dir=str(folder))
    run = w.list_runs()["runs"][0]["run"]
    return w.get_stopping_advice(run=run), w.get_training_signals(run=run)


def test_the_advice_names_a_missing_folder(ds, tmp_path):
    out, seen = advice(*ds, tmp_path / "lost")
    assert out["advice"] == "insufficient_evidence"
    assert "output folder " + GONE in out["missing"][0]
    assert not any("cannot be tied" in m for m in out["missing"])
    assert seen["availability"]["loss_tied_to_run"] is False


def test_the_advice_names_a_missing_log(ds, tmp_path):
    folder = Path(tmp_path / "there")
    folder.mkdir()
    out, _ = advice(*ds, folder)
    assert "loss log is not there" in out["missing"][0]
    assert GONE not in out["missing"][0]


def test_a_dataset_review_names_a_missing_output_folder(ds, tmp_path):
    f, w = ds
    f.image_loss = False  # Fizgig reports no log when the folder is gone
    real = f.run_record
    f.run_record = lambda: real() | dict(output_dir=str(tmp_path / "lost"))
    why = w.review_dataset()["coverage"]["loss"]["why"]
    assert "output folder " + GONE in why
