"""Approving, advancing and cancelling a search (simulated trials on a synthetic Fizgig)."""

import threading
import time

import httpx
import pytest
from lifecycle_fake import reopen
from search_fake import (
    HOUR,
    approve,
    ask,
    go_on,
    make_search_lab,
    statuses,
    wait,
)
from test_gpu_policy import in_worker
from waiting import LONGEST, settled

from fizgig_mcp import search_facts, search_run
from fizgig_mcp.client import Problem
from fizgig_mcp.gpu_busy import Busy
from fizgig_mcp.grants import NAMES
from fizgig_mcp.search_facts import check_unused


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_search_lab(tmp_path, monkeypatch)


def rewrite(w, search, **change):
    record = w.store.get("srch", search)
    record.update(change)
    w.store.put(search, record)
    return record


# -- the ordinary course


def test_trials_run_one_at_a_time_from_one_approval(lab):
    f, w = lab
    form = dict(f.saved)
    search, view = approve(w)
    assert statuses(view) == ["running", "pending", "pending"]
    for _ in range(3):  # while a trial trains, a step only reads
        view = go_on(w, search)
    assert f.sent == ["start"]
    f.train_to_end()
    assert statuses(w.get_search(search))[0] == "ended"
    view = go_on(w, search)
    assert statuses(view) == ["finished", "running", "pending"]
    f.train_to_end()
    view = go_on(w, search)
    f.train_to_end(hours=0.5)
    view = go_on(w, search)
    assert view["state"] == "complete" and statuses(view) == ["finished"] * 3
    assert view["budget"]["gpu_hours_used"] == pytest.approx(2.5, abs=0.01)
    assert view["budget"]["trainings_started"] == 3
    assert not go_on(w, search).get("waiting_for") and f.sent == ["start"] * 3
    bodies = [b["values"] for p, b in f.posts if p == "start"]
    assert [b["NETWORK_DIM"] for b in bodies] == ["4", "8", "4"]
    assert [b["LEARNING_RATE"] for b in bodies] == ["4e-4", "4e-4", "2e-4"]
    assert len({b["LORA_NAME"] for b in bodies}) == 3
    assert {b["SEED"] for b in bodies} == {"42"}
    assert f.saved == form and not f.writes  # the person's saved form is untouched


def test_a_trial_never_starts_in_a_folder_that_holds_something(lab):
    f, w = lab
    search, view = approve(w)
    f.train_to_end()
    folder = f.output / view["trials"][1]["name"]
    folder.mkdir()
    (folder / "mine.safetensors").write_bytes(b"x")
    view = w.continue_search(search)
    assert "already holds files" in view["waiting_for"] and f.sent == ["start"]
    (folder / "mine.safetensors").unlink()
    folder.rmdir()
    elsewhere = f.root / "elsewhere"
    elsewhere.mkdir()
    folder.symlink_to(elsewhere, target_is_directory=True)
    assert "is a link" in w.continue_search(search)["waiting_for"]
    folder.unlink()
    folder.mkdir()  # an empty folder is no obstacle
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]


def at_the_last_read(f, change):
    """Call change once, during the worker's repeated dry run: after every other check."""
    dry_runs = []

    def hook(_):
        if threading.current_thread() is not threading.main_thread():
            dry_runs.append(1)
            if len(dry_runs) == 2:
                change()

    f.on_plan = hook


def submit(f, w, **change):
    """(plan id, search, the trials' folders) of a reviewed plan, not yet approved."""
    plan = w.plan_hyperparameter_search(**ask(**change))
    folders = [f.output / t["name"] for t in plan["trials"]]
    return plan["plan_id"], plan["plan_id"].replace("plan-", "srch-"), folders


@pytest.mark.parametrize("number", [0, 1], ids=["baseline", "candidate"])
@pytest.mark.parametrize("how", ["file", "link"])
def test_a_folder_taken_at_the_last_moment_holds_the_trial_back(lab, number, how):
    f, w = lab
    key, search, folders = submit(f, w)
    folder, elsewhere = folders[number], f.root / "elsewhere"
    elsewhere.mkdir()

    def take():
        if how == "link":
            folder.symlink_to(elsewhere, target_is_directory=True)
        else:
            folder.mkdir()
            (folder / "mine.safetensors").write_bytes(b"x")

    if number:
        w.run_experiment(key)
        wait(w, search)
        f.train_to_end()
    at_the_last_read(f, take)
    view = go_on(w, search) if number else (w.run_experiment(key), wait(w, search))[1]
    assert f.sent == ["start"] * number and view["state"] == "active"
    assert statuses(view)[number] == "pending"
    f.on_plan = None
    if how == "link":
        folder.unlink()
    else:
        (folder / "mine.safetensors").unlink()
    assert statuses(go_on(w, search))[number] == "running"
    go_on(w, search)
    assert f.sent == ["start"] * (number + 1)


@pytest.mark.parametrize("read", [1, 2])
def test_a_start_that_ends_unsent_during_a_step_is_not_used_up(lab, monkeypatch, read):
    """The step finds the worker running, and the worker gives up before that read returns."""
    f, w = lab
    key, search, (folder, *_) = submit(f, w)
    reached, go = threading.Event(), threading.Event()
    at_the_last_read(f, lambda: (reached.set(), go.wait(LONGEST)))
    w.run_experiment(key)
    assert reached.wait(LONGEST)
    real, reads = w.get_experiment, []

    def late(exp):
        reads.append(exp)
        if len(reads) == read:
            folder.mkdir()
            (folder / "mine.safetensors").write_bytes(b"x")
            go.set()
            assert settled(w, exp)["state"] == "busy"
        return real(exp)

    monkeypatch.setattr(w, "get_experiment", late)
    view = w.continue_search(search)
    assert go.is_set() and not f.sent
    assert view["state"] == "active" and statuses(view)[0] == "pending"
    (folder / "mine.safetensors").unlink()
    assert statuses(go_on(w, search))[0] == "running" and f.sent == ["start"]


def lose_a_read():
    raise httpx.ReadTimeout("lost read")


@pytest.mark.parametrize("why", ["lost read", "foreign run", "dead worker"])
def test_no_start_that_sent_nothing_uses_up_its_trial(lab, why):
    f, w = lab
    key, search, _ = submit(f, w)
    change = dict([("lost read", lose_a_read), ("foreign run", lambda: f.train("x"))])
    at_the_last_read(f, change.get(why, lose_a_read))
    w.run_experiment(key)
    view = wait(w, search)
    if why == "dead worker":
        exp = w.store.get("srch", search)["trials"][0]["plan_id"].replace("plan", "exp")
        w.store.put(exp, dict(w.store.get("exp", exp), state="running"))
        w = reopen(f)
        view = w.get_search(search)
    assert not f.sent and view["trials"][0]["status"] in ("pending", "unknown")
    if why == "foreign run":
        f.finish_run()
    assert statuses(go_on(w, search))[0] == "running"
    go_on(w, search)
    assert f.sent == ["start"]


@pytest.mark.parametrize("timing", ["at once", "later"])
def test_every_step_says_why_the_last_start_sent_nothing(lab, monkeypatch, timing):
    f, w = lab
    key, search, _ = submit(f, w)
    go = threading.Event()

    def refuse(_):
        if threading.current_thread() is not threading.main_thread():
            assert go.wait(LONGEST)
            lose_a_read()

    f.on_plan = refuse
    if timing == "at once":  # the worker has given up before the step reads its record
        go.set()
        real = w.run_experiment

        def prompt(plan_id):
            reply = real(plan_id)
            if "experiment_id" in reply:
                settled(w, reply["experiment_id"])
            return reply

        monkeypatch.setattr(w, "run_experiment", prompt)
    first = w.run_experiment(key)["trials"][0]
    assert bool(first["detail"]) == (timing == "at once")
    for _ in range(3):
        go.set()
        wait(w, search)
        if timing == "later":
            go.clear()  # the next attempt is still under way when the step replies
        trial = w.continue_search(search)["trials"][0]
        assert trial["status"] == ("pending" if timing == "at once" else "starting")
        assert "Connection lost" in trial["detail"]
    go.set()
    wait(w, search)
    f.on_plan = None
    assert not f.sent
    trial = go_on(w, search)["trials"][0]
    assert trial["status"] == "running" and trial["detail"] is None
    w.continue_search(search)
    assert not w.store.get("srch", search)["trials"][0].get("detail")
    assert f.sent == ["start"]


def test_a_start_that_fizgig_refused_stays_used_up(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    f.code["start"] = 400
    assert statuses(go_on(w, search))[1] == "failed"
    f.code.clear()
    assert statuses(go_on(w, search)) == ["finished", "failed", "running"]
    names = [b["values"]["LORA_NAME"] for p, b in f.posts if p == "start"]
    assert len(set(names)) == len(names) == 3  # never the refused one again


def test_only_a_missing_folder_counts_as_unused(tmp_path, monkeypatch):
    new, file = str(tmp_path / "new"), tmp_path / "file"
    check_unused(new)
    file.write_bytes(b"x")
    with pytest.raises(Busy, match="cannot be read"):
        check_unused(str(file))

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(search_facts, "is_link", denied)
    with pytest.raises(Busy, match="cannot be read"):
        check_unused(new)


@pytest.mark.parametrize("late", [False, True], ids=["before approval", "last read"])
def test_a_redirected_output_folder_ends_the_search(lab, late):
    f, w = lab
    f.previews = False  # no prompt file in the command names the output folder
    volumes = [f.root / "volume1", f.root / "volume2"]
    for v in volumes:
        v.mkdir()
    out = f.root / "out"
    out.symlink_to(volumes[0], target_is_directory=True)
    f.saved["LORA_OUTPUT_DIR"] = str(out)
    key, search, _ = submit(f, w)

    def redirect():
        out.unlink()
        out.symlink_to(volumes[1], target_is_directory=True)

    if late:
        at_the_last_read(f, redirect)
        w.run_experiment(key)
        view = wait(w, search)
        assert "output folder leads elsewhere" in view["trials"][0]["detail"]
        assert go_on(w, search)["state"] == "stopped"
    else:
        redirect()
        with pytest.raises(Problem, match="Preview again"):
            w.run_experiment(key)
    assert not f.sent and not list(volumes[1].iterdir())


def test_an_edit_of_the_saved_form_neither_stops_nor_reaches_a_trial(lab):
    f, w = lab
    search, _ = approve(w)
    f.saved["LEARNING_RATE"] = "9e-4"
    f.train_to_end()
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]
    assert f.posts[-1][1].get("values", {}).get("LEARNING_RATE") != "9e-4"
    assert f.saved["LEARNING_RATE"] == "9e-4"


def test_submitting_the_plan_again_only_reads(lab):
    f, w = lab
    plan = w.plan_hyperparameter_search(**ask())
    search = w.run_experiment(plan["plan_id"])["search"]
    wait(w, search)
    f.train_to_end()
    again = w.run_experiment(plan["plan_id"])
    assert again["search"] == search and f.sent == ["start"]


# -- permission


@pytest.mark.parametrize("missing", ["search", "train_start"])
def test_both_grants_are_needed(tmp_path, monkeypatch, missing):
    f, w = make_search_lab(tmp_path, monkeypatch, ",".join(NAMES - {missing}))
    plan = w.plan_hyperparameter_search(**ask())
    assert plan["enabled"] is False
    with pytest.raises(Problem, match=f"disabled.*{missing}"):
        w.run_experiment(plan["plan_id"])
    assert not f.sent


def test_a_grant_withdrawn_later_starts_nothing_more(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    w.enabled = {"train_start"}
    with pytest.raises(Problem, match="disabled"):
        w.continue_search(search)
    assert statuses(w.get_search(search)) == ["finished", "pending", "pending"]
    assert f.sent == ["start"]


def test_an_expired_or_stale_search_plan_is_refused(lab):
    f, w = lab
    key = w.plan_hyperparameter_search(**ask())["plan_id"]
    f.saved["LEARNING_RATE"] = "3e-4"
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    key = w.plan_hyperparameter_search(**ask())["plan_id"]
    w.store.put(key, dict(w.store.get("plan", key), expires=0))
    with pytest.raises(Problem, match="expired"):
        w.run_experiment(key)
    assert not f.sent


# -- budgets


def test_used_gpu_hours_end_the_search(lab):
    f, w = lab
    search, _ = approve(w, gpu_hours=2.0)
    f.train_to_end(hours=2.1)
    view = go_on(w, search)
    assert view["state"] == "stopped" and "GPU-hour budget is used" in view["reason"]
    assert statuses(view) == ["finished", "pending", "pending"] and f.sent == ["start"]


def test_a_trial_that_would_not_fit_is_not_started(lab):
    f, w = lab
    search, _ = approve(w, gpu_hours=3.0, trials=[dict(MAX_TRAIN_EPOCHS=24)])
    f.train_to_end(hours=1.2)  # its pace now estimates 2.4 more hours
    view = go_on(w, search)
    assert view["state"] == "stopped" and "estimated to exceed" in view["reason"]
    assert f.sent == ["start"]


@pytest.mark.parametrize("left, reason", [(-1, "is used up"), (HOUR / 2, "estimated")])
def test_the_wall_clock_ends_the_search(lab, left, reason):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    rewrite(w, search, deadline=time.time() + left)
    view = go_on(w, search)
    assert view["state"] == "stopped" and reason in view["reason"]
    assert f.sent == ["start"]


class Clock:
    """search_run's clock, which a test can move on."""

    ahead = 0.0

    def time(self):
        return time.time() + self.ahead


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda w, s, clock: setattr(clock, "ahead", 21 * HOUR), "is used up"),
        # One hour is estimated for the next trial, and half an hour is left.
        (lambda w, s, clock: setattr(clock, "ahead", 19.5 * HOUR), "estimated to end"),
        (lambda w, s, clock: w.cancel_search(s), "cancelled"),
        (lambda w, s, clock: setattr(w, "enabled", {"train_start"}), "disabled"),
    ],
    ids="deadline estimate cancel grant".split(),
)
def test_a_limit_reached_during_the_workers_last_reads_sends_nothing(
    lab, monkeypatch, change, reason
):
    f, w = lab
    clock = Clock()
    monkeypatch.setattr(search_run, "time", clock)
    search, _ = approve(w)
    f.train_to_end()
    at_the_last_read(f, lambda: change(w, search, clock))
    view = go_on(w, search)
    assert f.sent == ["start"]
    assert reason in view["trials"][1]["detail"]
    assert "Nothing was sent" in view["trials"][1]["detail"]


def test_the_last_gate_counts_only_ended_trials_as_spent():
    trials = [dict(state="finished", hours=1.5), dict(state="starting")]
    assert search_run.used_hours([*trials, dict(state="pending")]) == 1.5
    assert search_run.used_hours([dict(state="failed", hours=None)]) is None


def test_a_running_trial_is_never_cut_off_by_a_budget(lab):
    f, w = lab
    search, _ = approve(w)
    f.history[0]["started_at"] -= 100 * HOUR
    rewrite(w, search, deadline=1)
    view = go_on(w, search)
    assert statuses(view)[0] == "running" and view["state"] == "active"
    assert view["budget"]["gpu_hours_used"] > 99 and f.sent == ["start"]


def test_time_that_cannot_be_read_ends_the_search(lab):
    f, w = lab
    search, _ = approve(w)
    f.fail()["started_at"] = None
    f.history[0]["result"] = "finished"
    record = w.store.get("srch", search)
    record["trials"][0].update(state="finished", hours=None)
    w.store.put(search, record)
    view = go_on(w, search)
    assert view["state"] == "stopped" and "cannot be read" in view["reason"]


# -- failures and invalid evidence


def test_a_failed_baseline_ends_the_search(lab):
    f, w = lab
    search, _ = approve(w)
    f.fail()
    view = go_on(w, search)
    assert view["state"] == "stopped" and "baseline failed" in view["reason"]
    assert f.sent == ["start"]


def test_two_failed_trials_end_the_search_and_none_is_repeated(lab):
    f, w = lab
    three = [dict(NETWORK_DIM=n) for n in (8, 16, 32)]
    search, _ = approve(w, trials=three, max_trials=4)
    f.train_to_end()
    go_on(w, search)
    f.fail()
    assert statuses(go_on(w, search)) == ["finished", "failed", "running", "pending"]
    f.finish_run("stopped")  # by a person: also no result
    view = go_on(w, search)
    assert view["state"] == "stopped" and "2 trials failed" in view["reason"]
    assert f.sent == ["start"] * 3


def test_a_fresh_failure_waits_for_fizgigs_own_recovery(lab):
    f, w = lab
    search, _ = approve(w)
    row = f.fail(ago=5)
    assert statuses(go_on(w, search))[0] == "settling"
    f.train(row=row)  # Fizgig continues the run by itself
    row["oom"] = [dict(kind="gpu")]
    assert statuses(go_on(w, search))[0] == "running"
    f.train_to_end()
    view = go_on(w, search)
    assert view["state"] == "stopped" and "out of memory" in view["reason"]
    assert statuses(view)[0] == "invalid" and f.sent == ["start"]


@pytest.mark.parametrize(
    "spoil, reason",
    [
        (lambda f: f.train_to_end(network=dict(rank=32)), "other values for rank"),
        (lambda f: f.train_to_end(seed="7"), "other values for seed"),
        (lambda f: f.train_to_end(epoch=5), "other values for epoch"),
        (lambda f: (f.train_to_end(), f.metas.clear()), "no saved LoRA"),
        (
            lambda f: f.train_to_end()["values"].update(LEARNING_RATE="1e-5"),
            "not the approved ones",
        ),
        (
            lambda f: (
                f.train_to_end(),
                (f.root / "dataset" / "pic0.txt").write_text("x", encoding="utf-8"),
            ),
            "training files changed",
        ),
        (lambda f: (f.train_to_end(), f.history.pop(0)), "no longer in Fizgig's"),
    ],
    ids="rank seed unfinished no-file settings dataset deleted".split(),
)
def test_invalid_evidence_ends_the_search(lab, spoil, reason):
    f, w = lab
    search, _ = approve(w)
    spoil(f)
    view = go_on(w, search)
    assert view["state"] == "stopped" and reason in view["reason"]
    assert statuses(view)[0] == "invalid" and f.sent == ["start"]


# -- what changed since the approval


@pytest.mark.parametrize(
    "edit, reason",
    [
        (
            lambda f: (f.root / "dataset" / "new.png").write_bytes(b"x"),
            "training files changed",
        ),
        (lambda f: f.prefs.update(cuda_device="GPU-b"), "a preference"),
        (lambda f: (f.root / "model.safetensors").write_bytes(b"other"), "model file"),
        (lambda f: f.warnings.append("new"), "a warning"),
    ],
    ids="dataset preference model warning".split(),
)
@pytest.mark.parametrize("late", [False, True], ids=["before", "in the worker"])
def test_a_change_between_trials_ends_the_search(lab, monkeypatch, edit, reason, late):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    if late:
        in_worker(w, monkeypatch, lambda: edit(f))
        view = go_on(w, search)
        assert statuses(view)[1] == "pending"
        assert "Nothing was sent" in view["trials"][1]["detail"]
        view = go_on(w, search)
    else:
        record = w.store.get("srch", search)
        w.settle_trial(record, record["trials"][0], w.api("runs")["runs"], time.time())
        w.store.put(search, record)
        edit(f)
        view = go_on(w, search)
    assert view["state"] == "stopped" and reason in view["reason"]
    assert f.sent == ["start"]


def test_another_fizgig_version_ends_the_search(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    rewrite(w, search, commit="another")
    view = go_on(w, search)
    assert view["state"] == "stopped" and "version changed" in view["reason"]
    assert f.sent == ["start"]


def test_a_busy_gpu_or_a_foreign_run_only_delays_the_next_trial(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    foreign = f.train("someone else")
    view = w.continue_search(search)
    assert "training" in view["waiting_for"] and view["state"] == "active"
    assert statuses(view) == ["finished", "pending", "pending"]
    f.finish_run()
    f.park(f.train("paused one"))
    assert "paused" in w.continue_search(search)["waiting_for"]
    assert foreign["result"] == "finished" and f.sent == ["start"]
    f.live.update(state="idle", resume="")
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]


def test_a_gpu_that_gets_busy_in_the_worker_leaves_the_trial_pending(lab, monkeypatch):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    in_worker(w, monkeypatch, lambda: f.jobs.update({"extract/status": "running"}))
    assert statuses(go_on(w, search)) == ["finished", "pending", "pending"]
    f.jobs["extract/status"] = "idle"
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]
    assert f.sent == ["start"] * 2


# -- cancelling


def test_cancel_stops_scheduling_and_leaves_the_running_trial(lab):
    f, w = lab
    search, _ = approve(w)
    view = w.cancel_search(search)
    assert view["state"] == "cancelled" and statuses(view)[0] == "running"
    assert f.live["running"] and f.sent == ["start"]
    assert view["trials"][0]["run"]  # the handle for plan_training_stop
    f.train_to_end()
    view = go_on(w, search)
    assert view["state"] == "cancelled"
    assert statuses(view) == ["finished", "pending", "pending"]
    assert w.cancel_search(search)["state"] == "cancelled" and f.sent == ["start"]


def test_a_cancel_reaches_a_start_that_was_not_sent_yet(lab, monkeypatch):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    in_worker(w, monkeypatch, lambda: w.cancel_search(search))
    view = go_on(w, search)
    assert view["state"] == "cancelled" and f.sent == ["start"]
    assert "cancelled" in view["trials"][1]["detail"]


# -- restarts, lost replies and two clients


def test_a_restart_carries_on_without_a_second_start(lab):
    f, w = lab
    search, _ = approve(w)
    w = reopen(f)
    assert statuses(go_on(w, search))[0] == "running" and f.sent == ["start"]
    f.train_to_end()
    w = reopen(f)
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]
    assert f.sent == ["start"] * 2


@pytest.mark.parametrize("point", ["before the plan", "before the start"])
def test_a_crash_before_the_start_is_submitted_sends_it_once(lab, monkeypatch, point):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()

    class Crash(BaseException):
        pass

    def crash(*args, **kw):
        raise Crash

    name = "register" if point == "before the plan" else "run_experiment"
    monkeypatch.setattr(w, name, crash)
    with pytest.raises(Crash):
        w.continue_search(search)
    assert w.store.get("srch", search)["trials"][1]["state"] == "starting"
    old = w.store.get("srch", search)["trials"][1]["plan_id"]
    w = reopen(f)
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]
    assert f.sent == ["start"] * 2
    if old:  # the abandoned plan can never start the trial a second time
        f.train_to_end()
        with pytest.raises(Problem, match="replaced|busy"):
            w.run_experiment(old)
        assert f.sent == ["start"] * 2


def test_a_worker_that_died_after_the_request_is_read_back(lab):
    f, w = lab
    search, _ = approve(w)
    key = w.store.get("srch", search)["trials"][0]["plan_id"]
    exp = key.replace("plan-", "exp-")
    record = w.store.get("exp", exp)
    for gone in ("observed", "outcome", "detail"):
        record.pop(gone)
    w.store.put(exp, dict(record, state="running", request="sent"))
    w = reopen(f)
    assert statuses(go_on(w, search))[0] == "running" and f.sent == ["start"]


@pytest.mark.parametrize("lost", ["before", "after"])
def test_a_lost_reply_is_never_sent_again(lab, lost):
    f, w = lab
    f.lost["start"] = lost
    search, view = approve(w)
    f.lost.clear()
    if lost == "after":
        assert statuses(view)[0] == "running"
    else:
        for _ in range(3):
            view = go_on(w, search)
        assert statuses(view) == ["unknown", "pending", "pending"]
        assert view["budget"]["gpu_hours_used"] is None
    assert f.sent == ["start"]


def test_a_postponed_start_is_waited_for(lab):
    f, w = lab
    f.reply["start"] = dict(ok=True, queued=True)
    search, view = approve(w)
    assert statuses(view)[0] == "waiting"
    assert statuses(go_on(w, search))[0] == "waiting" and f.sent == ["start"]


def test_two_clients_advance_a_search_once(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    clients = [w, *(reopen(f) for _ in range(3))]
    threads = [
        threading.Thread(target=c.continue_search, args=(search,)) for c in clients
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert statuses(wait(w, search)) == ["finished", "running", "pending"]
    assert f.sent == ["start"] * 2


def test_a_history_read_before_the_run_began_never_invalidates_it(lab):
    f, w = lab
    before = w.api("runs")["runs"]  # another client read this before the request
    search, _ = approve(w)
    record = w.store.get("srch", search)
    trial = record["trials"][0]
    w.settle_trial(record, trial, before, time.time())
    assert trial["state"] == "starting" and trial["run"]


def test_a_finished_run_settles_until_fizgig_lists_its_last_file(lab):
    f, w = lab
    search, _ = approve(w)
    row = f.train_to_end(ago=1)
    f.hide_files = True
    view = go_on(w, search)
    assert view["state"] == "active" and statuses(view)[0] == "settling"
    assert f.sent == ["start"]
    f.hide_files = False
    row["ended_at"] -= 60
    assert statuses(go_on(w, search)) == ["finished", "running", "pending"]


def test_reading_a_search_changes_nothing(lab):
    f, w = lab
    search, _ = approve(w)
    f.train_to_end()
    record = w.store.get("srch", search)
    posts = len(f.posts)
    w.get_search(search)
    assert w.store.get("srch", search) == record and len(f.posts) == posts
