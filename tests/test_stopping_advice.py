"""get_stopping_advice: the rules on made-up curves, then the tool on a synthetic Fizgig."""

import json
import os
import random
import time

import pytest
import test_royale
from dataset_fake import make_lab, private

from fizgig_mcp.client import Problem
from fizgig_mcp.server import TOOLS, WRITES
from fizgig_mcp.stopping_advice import Limits, judge, loss_trend

tour = test_royale.tour


def curve(*values, start=1):
    return [[e, v] for e, v in enumerate(values, start)]


def evidence(means=(), **kw):
    base = dict(
        active=True,
        means=list(means),
        nonfinite=[],
        nonfinite_now=False,
        previews=[],
        comparison=None,
        hours=None,
        dataset="unchanged",
        trainer_plateau=False,
    )
    return base | kw


def compared(*scenes):
    """Scenes of one saved epoch comparison: each a list of [epoch, points]."""
    epochs = [e for e, _ in scenes[0]]
    mean = [
        [e, sum(s[i][1] for s in scenes) / len(scenes)] for i, e in enumerate(epochs)
    ]
    return dict(series=mean, scenes=[list(s) for s in scenes])


def signals(out):
    return [s["signal"] for s in out["findings"]]


FALLING = curve(*(0.5 - 0.02 * e for e in range(12)))
FLAT = curve(*([0.5, 0.4, 0.35] + [0.3] * 12))


def test_a_falling_loss_continues():
    out = judge(evidence(FALLING), Limits())
    assert out["advice"] == "continue" and "loss_falling" in signals(out)


def test_too_few_epochs_is_insufficient_whatever_the_curve_does():
    out = judge(evidence(FALLING[:9]), Limits())
    assert out["advice"] == "insufficient_evidence"
    assert "9 of at least 10" in " ".join(out["missing"])
    assert judge(evidence(FALLING[:9]), Limits(min_epochs=8, patience=4))["advice"] == (
        "continue"
    )


def test_patience_raises_the_epochs_needed():
    assert judge(evidence(FALLING), Limits(patience=7))["advice"] == (
        "insufficient_evidence"
    )


def test_nothing_recorded_is_insufficient_not_good():
    out = judge(evidence(), Limits())
    assert out["advice"] == "insufficient_evidence" and out["missing"]


@pytest.mark.parametrize("seed", range(8))
def test_a_noisy_plateau_asks_for_an_evaluation_never_a_stop(seed):
    rng = random.Random(seed)
    noisy = curve(*(0.3 + rng.uniform(-0.03, 0.03) for _ in range(20)))
    out = judge(evidence(noisy), Limits())
    assert out["advice"] == "evaluate"


def test_a_drop_inside_the_noise_is_not_an_improvement():
    trend = loss_trend(
        curve(0.40, 0.20, 0.38, 0.22, 0.36, 0.38, 0.19, 0.36, 0.21, 0.35), 5
    )
    assert trend["direction"] == "flat" and trend["change"] < 0 < trend["noise"]


def test_one_spike_does_not_change_the_advice():
    spike = [*FALLING[:-1], [12, 0.9]]
    out = judge(evidence(spike), Limits())
    assert "loss_spike" in signals(out) and "loss_diverging" not in signals(out)
    assert out["advice"] not in ("pause", "stop")


def test_divergence_pauses_and_stops_only_after_patience():
    two = [*FLAT, [16, 0.6], [17, 0.8]]
    assert judge(evidence(two), Limits())["advice"] == "pause"
    five = [*FLAT, *curve(0.6, 0.7, 0.8, 0.9, 1.0, start=16)]
    out = judge(evidence(five), Limits())
    assert out["advice"] == "stop" and out["decided_by"] == "loss_diverging"
    finding = next(f for f in out["findings"] if f["signal"] == "loss_diverging")
    assert finding["evidence"]["count"] == 5


def test_a_changed_dataset_weakens_a_stop_to_a_pause():
    five = [*FLAT, *curve(0.6, 0.7, 0.8, 0.9, 1.0, start=16)]
    out = judge(evidence(five, dataset="changed"), Limits())
    assert out["advice"] == "pause" and "dataset_changed" in signals(out)


def test_nan_in_the_latest_epochs_needs_no_minimum():
    one = judge(evidence(FALLING[:3], nonfinite=[4]), Limits())
    two = judge(evidence(FALLING[:3], nonfinite=[4, 5]), Limits())
    assert (one["advice"], two["advice"]) == ("pause", "stop")
    recovered = judge(evidence(FALLING, nonfinite=[2]), Limits())
    assert recovered["advice"] == "continue"
    assert "loss_not_finite" in signals(recovered)


# -- previews never decide a stop


def test_sparse_previews_are_unknown():
    out = judge(evidence(FALLING, previews=[[2, 60.0], [12, 20.0]]), Limits())
    assert out["advice"] == "continue"
    assert any("2 of at least 3" in m for m in out["missing"])


@pytest.mark.parametrize("means", [FALLING, FLAT, []])
def test_falling_previews_alone_lead_to_an_evaluation(means):
    fading = [[2, 40.0], [4, 70.0], [6, 60.0], [10, 45.0], [12, 30.0]]
    out = judge(evidence(means, previews=fading), Limits())
    assert out["advice"] == "evaluate"
    assert "previews_declining" in signals(out)


# -- saved comparisons


DOWN = [[2, 40.0], [6, 25.0], [12, 24.0]]
UP = [[2, 10.0], [6, 15.0], [12, 45.0]]


def test_a_lasting_decline_in_every_scene_stops_when_the_loss_is_flat():
    out = judge(evidence(FLAT[:12], comparison=compared(DOWN, DOWN)), Limits())
    assert out["advice"] == "stop" and out["decided_by"] == "comparison_declining"
    falling = judge(evidence(FALLING, comparison=compared(DOWN, DOWN)), Limits())
    assert falling["advice"] == "pause"


@pytest.mark.parametrize(
    "comparison",
    [
        compared(DOWN),  # one scene
        compared(DOWN[1:], DOWN[1:]),  # two epochs
        compared(
            [[8, 20.0], [10, 40.0], [12, 25.0]], [[8, 20.0], [10, 40.0], [12, 25.0]]
        ),
    ],
)
def test_a_thin_or_recent_decline_does_not_stop(comparison):
    out = judge(evidence(FLAT[:12], comparison=comparison), Limits())
    assert out["advice"] == "evaluate"


OLD = [[1, 40.0], [3, 25.0], [9, 25.0]]


def test_an_old_comparison_does_not_stop_a_run_that_moved_on():
    out = judge(evidence(FLAT, comparison=compared(OLD, OLD)), Limits())  # fmt: skip
    assert out["advice"] == "evaluate"


def test_scenes_that_disagree_are_a_conflict():
    strong = [[2, 90.0], [6, 30.0], [12, 25.0]]
    out = judge(evidence(FLAT[:12], comparison=compared(strong, UP)), Limits())
    assert out["advice"] == "evaluate" and out["decided_by"] == "scores_conflict"


def test_previews_against_the_comparison_are_a_conflict():
    rising = [[2, 20.0], [6, 40.0], [12, 70.0]]
    out = judge(
        evidence(FLAT[:12], previews=rising, comparison=compared(DOWN, DOWN)), Limits()
    )
    assert out["advice"] == "evaluate" and out["decided_by"] == "scores_conflict"


def test_a_drop_seen_only_once_has_not_lasted():
    """The peak is old, but the epoch before the latest was still as good."""
    late = [[2, 40.0], [10, 39.0], [12, 20.0]]
    out = judge(evidence(FLAT[:12], comparison=compared(late, late)), Limits())
    assert out["advice"] == "evaluate"


def test_the_decline_must_last_in_every_prompt():
    """The average is low since epoch 6, but the second prompt dropped only once."""
    first = [[2, 40.0], [6, 25.0], [12, 24.0]]
    second = [[2, 40.0], [6, 40.0], [12, 24.0]]
    out = judge(evidence(FLAT[:12], comparison=compared(first, second)), Limits())
    assert out["advice"] == "evaluate"


def test_a_recovery_starts_the_decline_again():
    back = [[1, 40.0], [3, 20.0], [9, 39.0], [10, 20.0], [12, 20.0]]
    out = judge(evidence(FLAT[:12], comparison=compared(back, back)), Limits())
    assert out["advice"] == "evaluate"


@pytest.mark.parametrize("means", [curve(*[0.0] * 12), curve(0.0, *[0.3] * 14)])
def test_a_zero_loss_is_no_baseline_for_divergence(means):
    out = judge(evidence(means), Limits())
    assert out["advice"] == "evaluate" and "loss_diverging" not in signals(out)


def test_divergence_is_still_seen_after_one_zero():
    means = [*FLAT, [16, 0.0], [17, 0.9], [18, 0.9]]
    assert judge(evidence(means), Limits())["advice"] == "pause"


def test_a_broken_loss_in_the_running_epoch_warns_without_counting():
    out = judge(evidence(FALLING, nonfinite_now=True), Limits(max_epochs=13))
    assert out["advice"] == "evaluate"
    assert out["decided_by"] == "loss_not_finite_now"


# -- the budget


def test_a_reached_budget_stops_and_says_what_speaks_against_it():
    out = judge(evidence(FALLING), Limits(max_epochs=12))
    assert out["advice"] == "stop" and out["decided_by"] == "budget_reached"
    finding = next(f for f in out["findings"] if f["signal"] == "budget_reached")
    assert any("still falling" in a for a in finding["against"])
    assert judge(evidence(FALLING), Limits(max_epochs=13))["advice"] == "continue"
    assert judge(evidence(FALLING, hours=2.5), Limits(max_hours=2))["advice"] == "stop"


def test_an_epoch_budget_without_a_recorded_epoch_is_missing():
    out = judge(evidence(), Limits(max_epochs=5))
    assert out["advice"] == "insufficient_evidence"
    assert any("Epoch budget" in m for m in out["missing"])


def test_a_reached_budget_outranks_one_broken_epoch():
    out = judge(evidence(FALLING, nonfinite=[13]), Limits(max_epochs=12))
    assert out["advice"] == "stop" and out["decided_by"] == "budget_reached"


def test_a_time_budget_without_a_known_time_is_missing():
    out = judge(evidence(FALLING), Limits(max_hours=2))
    assert out["advice"] == "continue" and any("time" in m for m in out["missing"])


def test_an_ended_run_is_never_told_to_pause_or_stop():
    five = [*FLAT, *curve(0.6, 0.7, 0.8, 0.9, 1.0, start=16)]
    for ev in (
        evidence(five, active=False),
        evidence(FALLING, active=False),
        evidence(FALLING, active=False, nonfinite=[13, 14]),
    ):
        assert judge(ev, Limits(max_epochs=5))["advice"] == "evaluate"


# -- the tool


@pytest.fixture
def ds(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch)
    monkeypatch.delenv("FIZGIG_SOURCE", raising=False)
    monkeypatch.delenv("FIZGIG_PYTHON", raising=False)
    old = time.time() - 9000
    for p in f.folder.iterdir():
        os.utime(p, (old, old))
    os.utime(f.folder, (old, old))
    f.times = dict(
        started_at=time.time() - 7200,
        ended_at=None,
        values=dict(DATASET_CAPTION_EXT=".txt"),
    )
    f.epoch_means = [[10 * e, e, 0.5 - 0.02 * e] for e in range(1, 13)]
    f.image_loss = False
    return f, w


def test_the_live_run_is_advised_without_any_write(ds):
    f, w = ds
    f.train_here()
    f.run_state["progress"]["epoch"] = 13
    out = w.get_stopping_advice()
    assert out["advice"] == "continue" and out["acted"] is False
    assert out["live"] is True and out["run"].startswith("run-")
    assert out["dataset_drift"]["status"] == "unchanged"
    assert out["thresholds"]["min_epochs"] == 10
    assert not f.posts
    private(f, out)
    json.dumps(out, allow_nan=False)
    for finding in out["findings"]:
        assert finding["finding_id"].startswith("find-") and finding["meaning"]
        assert finding["about"] == dict(scope="run", run=out["run"])
        assert finding["against"] and finding["evidence"]["count"] >= 1


def test_the_epoch_in_progress_is_left_out(ds):
    f, w = ds
    f.train_here()
    f.run_state["progress"]["epoch"] = 12
    assert w.get_stopping_advice()["evidence"]["loss"]["epochs"] == 11
    f.train_here(paused=True)
    f.run_state["progress"]["epoch"] = 12
    assert w.get_stopping_advice()["evidence"]["loss"]["epochs"] == 12


def test_a_run_of_more_than_a_week_is_live_by_handle_too(ds, monkeypatch):
    f, w = ds
    f.train_here()
    record = f.run_record
    monkeypatch.setattr(f, "run_record", lambda: record() | dict(result="unknown"))
    f.run_state["history_id"] = f.run_record()["id"]
    run = w.list_runs()["runs"][0]["run"]
    assert w.get_training_signals("live")["live"] is True
    assert w.get_training_signals(run)["live"] is True
    f.run_state = dict(state="idle", running=False)
    assert w.get_training_signals(run)["live"] is False


def test_no_run_is_insufficient(ds):
    _, w = ds
    out = w.get_stopping_advice()
    assert out["advice"] == "insufficient_evidence" and out["run"] is None


def test_an_older_runs_loss_that_a_newer_run_replaced_is_unknown(ds):
    f, w = ds
    f.times["ended_at"] = time.time() - 3600
    f.more_runs = [f.run_record() | dict(id="run02", started_at=time.time())]
    mine = w.list_runs()["runs"][-1]["run"]
    out = w.get_stopping_advice(run=mine)
    assert out["advice"] == "insufficient_evidence"
    assert out["evidence"]["loss"]["epochs"] == 0
    assert any("cannot be tied" in m for m in out["missing"])
    seen = w.get_training_signals(run=mine)
    assert seen["availability"]["loss_tied_to_run"] is False
    assert seen["availability"]["loss"] is False and not seen["loss"]["epoch_mean"]


def test_a_new_run_is_not_credited_with_the_log_it_has_not_replaced_yet(ds):
    """Same name and folder as a finished run, still caching: the log is the old run's."""
    f, w = ds
    f.train_here()
    f.run_state["progress"] = None
    before = f.times["started_at"] - 600
    f.more_runs = []
    for log in f.logs.values():
        os.utime(log, (before, before))
    f.image_loss = True
    out = w.get_stopping_advice(max_epochs=12)
    assert out["advice"] == "insufficient_evidence"
    assert out["evidence"]["loss"]["epochs"] == 0
    seen = w.get_training_signals()
    assert seen["availability"]["loss"] is False and "per_image" not in seen
    assert seen["availability"]["image_loss_tied_to_run"] is False


def test_the_running_epoch_is_never_finished_even_when_broken(ds):
    f, w = ds
    f.train_here()
    f.run_state["progress"]["epoch"] = 2
    f.epoch_means = [[10, 1, 0.5], [15, 2, float("nan")]]
    out = w.get_stopping_advice(max_epochs=2)
    assert out["decided_by"] == "loss_not_finite_now" and out["advice"] == "evaluate"
    assert "budget_reached" not in signals(out)
    f.run_state["progress"] = None
    assert "budget_reached" not in signals(w.get_stopping_advice(max_epochs=2))


def test_another_runs_picture_log_is_no_drift(ds):
    f, w = ds
    f.train_here()
    f.image_loss = True  # holds a caption applied at epoch 3
    assert w.get_stopping_advice()["dataset_drift"]["status"] == "changed"
    os.utime(f.logs["picture"], (f.times["started_at"] - 30,) * 2)
    assert w.get_stopping_advice()["dataset_drift"]["status"] == "unchanged"


def test_files_changed_during_the_run_are_drift(ds):
    f, w = ds
    f.train_here()
    (f.folder / "b.txt").write_text("changed while training", encoding="utf-8")
    out = w.get_stopping_advice()
    assert out["dataset_drift"]["status"] == "changed"
    assert "dataset_changed" in signals(out)


def test_a_time_budget_counts_only_an_uninterrupted_run(ds):
    f, w = ds
    f.train_here()
    f.run_state["progress"]["epoch"] = 13
    assert w.get_stopping_advice(max_hours=1.0)["advice"] == "stop"
    f.times["resumed_at"] = time.time() - 60
    out = w.get_stopping_advice(max_hours=1.0)
    assert out["advice"] == "continue" and any("time" in m for m in out["missing"])


def test_saved_previews_and_comparisons_are_read(tour, monkeypatch):
    f, w, run = tour
    real = w.api

    def api(route, *args, **kw):
        data = real(route, *args, **kw)
        if route == "runs":
            data["runs"][0]["started_at"] = time.time() - 600
        return data

    monkeypatch.setattr(w, "api", api)
    done = test_royale.finish(w, test_royale.plan(w, run)["plan_id"])
    assert done["state"] == "complete"
    before = len(f.posts)
    out = w.get_stopping_advice(run=run)
    assert out["evidence"]["previews"]["epochs"] == [1, 2, 3, 4]
    assert out["evidence"]["comparison"]["experiment_id"] == done["experiment_id"]
    assert out["evidence"]["comparison"]["epochs"] == [1, 2, 3, 4]
    assert len(f.posts) == before


@pytest.fixture
def compared_run(tour):
    """A complete comparison with two seeds of one prompt pair, as compare_epochs renders."""
    f, w, run = tour
    p = w.compare_epochs(run, "token, a person", "a person", [5, 6], width=256, height=256, limit=4)  # fmt: skip
    record = test_royale.finish(w, p["plan_id"])
    assert record["state"] == "complete"
    return w, run, record


def test_two_seeds_of_one_prompt_are_one_scene(compared_run):
    w, run, _ = compared_run
    assert len(w.comparison_series(run)["scenes"]) == 1


def test_only_the_pairs_a_person_accepted_are_used(compared_run):
    w, run, record = compared_run
    raw = w.comparison_series(run)
    targets = w.get_epoch_results(record["experiment_id"])["visual_review"]["targets"]

    def vote(decisions):
        return [
            dict(evidence_id=t["evidence_id"], source="human", **d)
            for t, d in zip(targets, decisions, strict=True)
        ]

    accept, wrong = dict(decision="accept", confidence="high", reasons=["checked"]), dict(decision="exclude", confidence="high", reasons=["wrong_subject"])  # fmt: skip
    first = w.get_epoch_results(record["experiment_id"], visual_reviews=vote([accept, wrong]), save_review="new")  # fmt: skip
    kept = w.comparison_series(run)
    assert [v for _, v in kept["series"]] == [s["separation"] for s in first["reviewed"]["scores"]]  # fmt: skip
    assert kept["pairs"] == [1] and raw["pairs"] == [1, 2]
    w.get_epoch_results(record["experiment_id"], visual_reviews=vote([wrong, wrong]), save_review=first["review_memory"]["revision"])  # fmt: skip
    assert w.comparison_series(run) is None


def test_previews_an_earlier_run_left_behind_are_not_used(tour):
    f, w, run = tour
    record = w.api("runs")["runs"][0]
    now = time.time()
    assert len(w.preview_series(run, record | dict(started_at=now - 60))[0]) == 4
    for p in (f.root / "sample").glob("subject_e00000[34]*"):
        os.utime(p, (now - 600, now - 600))
    kept, _ = w.preview_series(run, record | dict(started_at=now - 60))
    assert [e for e, _ in kept] == [1, 2]


def test_inputs_and_annotation(ds):
    _, w = ds
    assert "get_stopping_advice" in TOOLS and "get_stopping_advice" not in WRITES
    with pytest.raises(Problem, match="Unknown handle"):
        w.get_stopping_advice(run="run-" + "0" * 24)
