"""What a resume preview may say about time: loading is not training."""

import pytest
from lifecycle_fake import make_track

from fizgig_mcp.lifecycle_facts import resume_cost
from fizgig_mcp.search_facts import trial_cost


@pytest.fixture
def track(tmp_path, monkeypatch):
    return make_track(tmp_path, monkeypatch)


def paused(seconds, speed="3.00 s/it", step=18, total_steps=720, **row):
    progress = dict(epoch=3, step=step, total_steps=total_steps, speed=speed)
    return dict(started_at=1000.0, ended_at=1000.0 + seconds, progress=progress) | row


def test_an_early_pause_after_slow_loading_gives_no_whole_time():
    """3 epochs in 308 seconds, nearly all of it loading: 117 epochs are not 200 minutes."""
    cost = resume_cost(paused(308))
    assert cost["state"] == "unknown" and "minutes" not in cost
    assert "loading" in cost["reason"]
    assert cost["steps_only"]["minutes"] == 35  # 702 steps of 3 seconds
    assert "previews" in cost["steps_only"]["basis"]


@pytest.mark.parametrize("change", [{}, dict(resumed_at=5.0)])
def test_a_late_pause_gives_no_whole_time_either(change):
    """90 of 100 epochs, 270 of 1890 seconds loading: the next load is most of what is left."""
    cost = resume_cost(paused(1890, step=540, total_steps=600, **change))
    assert cost["state"] == "unknown" and "minutes" not in cost
    assert "loading" in cost["reason"]
    assert cost["steps_only"]["minutes"] == 3


@pytest.mark.parametrize(
    ("speed", "minutes"),
    [("2.00 it/s", 6), ("3.00 s/it", 35), ("", None), ("0.00 it/s", None), (7, None)],
)
def test_the_step_speed_is_read_as_fizgig_writes_it(speed, minutes):
    found = resume_cost(paused(308, speed)).get("steps_only")
    assert (found and found["minutes"]) == minutes


@pytest.mark.parametrize(
    "progress",
    [None, [], {}, dict(step=5, speed="1.00 it/s"), dict(step=9, total_steps=9)],
)
def test_a_record_without_steps_gives_no_step_time(progress):
    cost = resume_cost(paused(308) | dict(progress=progress))
    assert cost["state"] == "unknown" and "steps_only" not in cost


def test_the_preview_shows_it(track):
    f, w = track
    row = f.park()
    row.update(paused(308, total_steps=36, step=18))
    f.live["values"]["MAX_TRAIN_EPOCHS"] = "120"
    cost = w.plan_training_resume(w.run_handle(row))["cost"]
    assert cost["state"] == "unknown" and cost["steps_only"]["minutes"] == 1


def test_a_longer_trials_estimate_is_a_range():
    """One finished run cannot tell loading from training, so both ends are given."""
    values = dict(MAX_TRAIN_EPOCHS="10", SEED="1")
    row = dict(
        result="finished", family="test", image_folder="/d", values=values,
        started_at=0.5, ended_at=3600.5,
    )  # fmt: skip
    longer = trial_cost([row], "test", "/d", dict(values, MAX_TRAIN_EPOCHS="40"))
    assert longer["state"] == "estimated" and longer["minutes"] == [60, 240]
    assert "loading" in longer["basis"]
    shorter = trial_cost([row], "test", "/d", dict(values, MAX_TRAIN_EPOCHS="5"))
    assert shorter["minutes"] == [30, 30] and "shorter" in shorter["basis"]
