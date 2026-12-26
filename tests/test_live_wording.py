"""Wording and evidence gaps that the first live check of 0.26.0 found."""

import json

import pytest
import test_review_dataset
import test_run_compare
from lifecycle_fake import make_track
from search_fake import approve, go_on, make_search_lab, statuses, wait
from test_lifecycle import finish

from fizgig_mcp.client import Problem

tour = test_run_compare.tour
scoring = test_run_compare.scoring
two = test_run_compare.two
ds = test_review_dataset.ds
with_config = test_run_compare.with_config


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_search_lab(tmp_path, monkeypatch)


# -- compare_runs


def test_identical_copies_are_counted_and_said(two, tmp_path):
    w, _, _, (a, b), metas, _ = two
    folder = tmp_path / "photos-one"
    (folder / "copy.png").write_bytes((folder / "s0.png").read_bytes())
    metas["one"]["ss_num_train_images"] = "4"
    found = w.compare_runs(a, b)["dataset"]
    assert found["current"]["pictures"] == 3
    assert found["current"]["identical_copies"] == 1
    assert found["reference"]["identical_copies"] == 0
    assert "identical copies" in " ".join(found["current"]["unverified_reasons"])


def test_every_reason_for_doubt_is_given(two, tmp_path):
    w, _, _, (a, b), _, _ = two
    folder = tmp_path / "photos-two"
    (folder / "s0.txt").write_text("edited now", encoding="utf-8")
    (folder / "s2.png").unlink()
    found = w.compare_runs(a, b)["dataset"]
    side = found["reference"]
    assert found["status"] == "unknown" and len(side["unverified_reasons"]) == 2
    assert "changed after training" in side["unverified_reasons"][0]
    assert "records 3 training pictures" in side["unverified_reasons"][1]
    assert side["unverified"] == side["unverified_reasons"][0]
    assert found["current"]["unverified_reasons"] == []


def test_a_missing_training_folder_is_the_only_reason(two, tmp_path):
    w, _, _, (a, b), _, runs = two
    runs[0]["image_folder"] = str(tmp_path / "nowhere")
    side = w.compare_runs(a, b)["dataset"]["current"]
    assert side["pictures"] is None and side["identical_copies"] is None
    assert side["unverified_reasons"] == [side["unverified"]]


@pytest.mark.parametrize(
    ("mine", "theirs"),
    [("1024x1024", "768x768"), ([1024, 1024], [768, 768])],
)
def test_differing_resolutions_are_shown(two, mine, theirs):
    w, _, _, (a, b), metas, _ = two
    for name, value in (("one", mine), ("two", theirs)):
        metas[name] = with_config(metas[name], resolution=value)
    rows = {x["field"]: x for x in w.compare_runs(a, b)["training"]["different"]}
    assert rows["resolution"]["current"] == "1024x1024"
    assert rows["resolution"]["reference"] == "768x768"


def test_other_text_in_the_resolution_is_not_shown(two):
    w, _, _, (a, b), metas, _ = two
    metas["two"] = with_config(metas["two"], resolution="private words")
    out = w.compare_runs(a, b)
    assert "resolution" in out["training_differences"]
    assert "private words" not in json.dumps(out)


# -- review_dataset

SEVERAL = dict(
    CAPTION_TRIGGER_WORD="",
    FAMILY_MULTICONCEPT=True,
    FAMILY_CONCEPT_COUNT="2 subjects",
    FAMILY_DOP_TRIGGER="zwxem",
    FAMILY_DOP_TRIGGER2="qqother",
)


def test_the_first_subjects_trigger_belongs_to_the_training_folder(ds):
    f, w = ds
    f.trigger = ""
    f.times["values"] |= SEVERAL
    (f.folder / "e.txt").write_text("qqother, a photo", encoding="utf-8")
    out = w.review_dataset()
    assert out["coverage"]["trigger"]["state"] == "measured"
    missing = [
        c["image"]
        for c in out["candidates"]
        if "trigger_missing" in [x["signal"] for x in c["findings"]]
    ]
    assert missing == [test_review_dataset.IMG["e"]]
    assert "zwxem" not in json.dumps(out)


def test_a_subjects_box_does_not_count_for_a_single_subject(ds):
    f, w = ds
    f.trigger = ""
    f.times["values"] |= SEVERAL | dict(FAMILY_MULTICONCEPT=False)
    assert w.review_dataset()["coverage"]["trigger"]["state"] == "unknown"


# -- training control


def test_a_finished_pause_does_not_say_that_the_run_still_trains(tmp_path, monkeypatch):
    f, w = make_track(tmp_path, monkeypatch)
    row = f.train()
    record = finish(w, w.plan_training_pause(w.run_handle(row))["plan_id"])
    f.park(row)
    detail = w.get_experiment(record["experiment_id"])["detail"]
    assert "still training" not in detail and "get_training_status" in detail


@pytest.mark.parametrize("action", ["start", "pause", "resume", "stop"])
def test_a_refusal_names_the_missing_grant(tmp_path, monkeypatch, action):
    f, w = make_track(tmp_path, monkeypatch, enable="weights")
    if action == "start":
        plan = w.plan_training_start()
    else:
        row = f.park() if action == "resume" else f.train()
        plan = getattr(w, f"plan_training_{action}")(w.run_handle(row))
    with pytest.raises(Problem, match=f"FIZGIG_ENABLE: train_{action}\\."):
        w.run_experiment(plan["plan_id"])
    assert not f.sent


# -- searches


def test_a_search_cancelled_before_a_trial_finished_has_nothing_to_test(lab):
    f, w = lab
    search, _ = approve(w)
    w.cancel_search(search)
    f.fail()
    view = go_on(w, search)
    assert view["state"] == "cancelled"
    assert "No trial finished" in view["next"] and "Test the" not in view["next"]


def test_a_finished_baseline_alone_is_nothing_to_test(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    w.cancel_search(search)
    view = go_on(w, search)
    assert statuses(view)[0] == "finished" and "No trial finished" in view["next"]


def test_a_search_with_a_finished_trial_still_asks_for_tests(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    go_on(w, search)
    f.train_to_end()
    w.cancel_search(search)
    assert go_on(w, search)["next"].startswith("Test the finished trials")


def test_earlier_hours_stay_known_while_a_trial_starts(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end(hours=2.0)
    f.reply["start"] = dict(ok=True, queued=True)  # accepted, but not begun
    view = go_on(w, search)
    assert statuses(view)[:2] == ["finished", "waiting"]
    assert view["budget"]["gpu_hours_used"] == pytest.approx(2.0, abs=0.01)
    key = wait(w, search)["search"]
    record = w.store.get("srch", key)
    exp = record["trials"][1]["plan_id"].replace("plan-", "exp-", 1)
    start = w.store.get("exp", exp)
    with w.store.lock("train_start"):
        w.store.put(exp, dict(start, state="submitted"))
        view = w.get_search(search)
    assert statuses(view)[1] == "starting"
    assert view["budget"]["gpu_hours_used"] == pytest.approx(2.0, abs=0.01)
