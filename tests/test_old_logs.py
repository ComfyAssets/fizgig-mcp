"""The start, resume and search previews say how many old Fizgig logs they can remove."""

import json
import shutil

import pytest
from lifecycle_fake import make_track
from search_fake import approve, ask, make_search_lab
from waiting import settled

from fizgig_mcp.training_log import LOGS_KEPT


@pytest.fixture
def logs(tmp_path, monkeypatch):
    """Fizgig's log folder, found from FIZGIG_SOURCE, and a way to fill it."""
    (tmp_path / "src" / "fizgig").mkdir(parents=True)
    (tmp_path / "src" / "fizgig" / "face_utils.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("FIZGIG_SOURCE", str(tmp_path / "src"))
    monkeypatch.delenv("FIZGIG_PYTHON", raising=False)
    folder = tmp_path / "user_data" / "logs"
    folder.mkdir(parents=True)

    def fill(count):
        for n in range(count):
            (folder / f"2026-01-01_{n:06d}_private-name.log").write_text(
                "x", encoding="utf-8"
            )
        return folder

    return fill


@pytest.fixture
def track(tmp_path, monkeypatch):
    return make_track(tmp_path, monkeypatch)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_search_lab(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("there", "removed"), [(0, 0), (LOGS_KEPT - 1, 0), (LOGS_KEPT, 1), (25, 6)]
)
def test_a_start_says_how_many_old_logs_it_can_remove(track, logs, there, removed):
    _, w = track
    logs(there)
    found = w.plan_training_start()["old_logs"]
    assert found["state"] == "counted" and found["can_remove"] == removed
    assert (found["logs"], found["kept"], found["new"]) == (there, LOGS_KEPT, 1)
    assert "private-name" not in json.dumps(found)


def test_only_names_that_fizgig_counts_are_counted(track, logs):
    _, w = track
    folder = logs(LOGS_KEPT)
    (folder / "notes.txt").write_text("x", encoding="utf-8")
    (folder / "mine.log").write_text(
        "x", encoding="utf-8"
    )  # Fizgig counts every .log, however named
    assert w.plan_training_start()["old_logs"]["logs"] == LOGS_KEPT + 1


def test_a_resume_adds_a_log_of_its_own(track, logs):
    f, w = track
    logs(LOGS_KEPT)
    plan = w.plan_training_resume(w.run_handle(f.park()))
    assert plan["old_logs"]["can_remove"] == 1


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_pause_or_stop_removes_no_log(track, logs, action):
    f, w = track
    logs(LOGS_KEPT)
    plan = getattr(w, f"plan_training_{action}")(w.run_handle(f.train()))
    assert "old_logs" not in plan


def test_a_search_counts_every_training_it_can_start(lab, logs):
    _, w = lab
    logs(LOGS_KEPT - 1)
    found = w.plan_hyperparameter_search(**ask())["old_logs"]
    assert (found["new"], found["can_remove"]) == (3, 2)


def test_logs_that_cannot_be_counted_are_unknown(track, logs, monkeypatch):
    _, w = track
    shutil.rmtree(logs(0))
    found = w.plan_training_start()["old_logs"]
    assert found["state"] == "unknown" and "can_remove" not in found
    assert "not there" in found["reason"]
    monkeypatch.delenv("FIZGIG_SOURCE")
    found = w.plan_training_start()["old_logs"]
    assert found["state"] == "unknown" and "FIZGIG_PYTHON" in found["reason"]


def test_a_count_assumes_fizgigs_default_folder(track, logs, monkeypatch):
    """Fizgig keeps its logs elsewhere under FIZGIG_USER_DATA, which only it may have been given."""
    _, w = track
    logs(0)
    assert "default user_data" in w.plan_training_start()["old_logs"]["note"]
    monkeypatch.setenv("FIZGIG_USER_DATA", "elsewhere")
    found = w.plan_training_start()["old_logs"]
    assert found["state"] == "unknown" and "can_remove" not in found
    assert "FIZGIG_USER_DATA" in found["reason"] and "elsewhere" not in str(found)


def test_a_new_log_does_not_void_a_plan(track, logs):
    """The count informs; what is started, and when, does not depend on it."""
    _, w = track
    folder = logs(LOGS_KEPT)
    key = w.plan_training_start()["plan_id"]
    (folder / "2026-02-02_000000_another.log").write_text("x", encoding="utf-8")
    reply = w.run_experiment(key)
    assert reply["state"] == "submitted"
    assert settled(w, reply["experiment_id"])["state"] == "complete"


def test_a_new_log_does_not_void_a_resume(track, logs):
    f, w = track
    folder = logs(LOGS_KEPT)
    row = f.park()
    before = w.draft_lifecycle(dict(operation="train_resume", run=w.run_handle(row)))
    (folder / "2026-02-02_000001_another.log").write_text("x", encoding="utf-8")
    after = w.draft_lifecycle(dict(operation="train_resume", run=w.run_handle(row)))
    assert before.plan["old_logs"] != after.plan["old_logs"]
    assert before.binding == after.binding


def test_a_new_log_does_not_void_a_search(lab, logs, monkeypatch):
    f, w = lab
    folder = logs(LOGS_KEPT)
    real = w.plan_hyperparameter_search

    def then_a_log(**args):
        reply = real(**args)
        (folder / "2026-02-02_000000_another.log").write_text("x", encoding="utf-8")
        return reply

    monkeypatch.setattr(w, "plan_hyperparameter_search", then_a_log)
    _, view = approve(w)
    assert view["state"] == "active" and f.sent == ["start"]
