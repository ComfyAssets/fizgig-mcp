"""Start, pause, resume and stop training by reviewed plan (synthetic Fizgig only)."""

import json
import os
import threading
import time

import httpx
import pytest
from lifecycle_fake import GRANTS, make_track, reopen
from settings_fake import PRIVATE_PROMPT
from test_gpu_policy import HOLDS, in_worker
from waiting import LONGEST

from fizgig_mcp import launch_command, lifecycle
from fizgig_mcp.client import Problem, check_post
from fizgig_mcp.grants import NAMES
from fizgig_mcp.lifecycle_facts import saved_epoch
from fizgig_mcp.training_settings import CROPS_SWITCH

CONTROLS = ("pause", "resume", "stop")
ACTIONS = ("start", *CONTROLS)


@pytest.fixture
def track(tmp_path, monkeypatch):
    return make_track(tmp_path, monkeypatch)


def handle(w, row):
    return w.run_handle(row)


def finish(w, key):
    """The settled record, once its worker has let go of its lock too."""
    reply = w.run_experiment(key)
    if "experiment_id" not in reply:
        return reply
    end = time.monotonic() + LONGEST
    while time.monotonic() < end:
        r = w.get_experiment(reply["experiment_id"])
        if r["state"] not in ("running", "submitted"):
            with w.store.lock(r["plan"]["operation"]).acquire(timeout=LONGEST):
                return r
        time.sleep(0.005)
    pytest.fail("runner stalled")


def arrange(f, w, action):
    """(target row or None, a function that previews the action)."""
    if action == "start":
        return None, w.plan_training_start
    row = f.park() if action == "resume" else f.train()
    tool = getattr(w, f"plan_training_{action}")
    return row, lambda: tool(handle(w, row))


def assert_private(f, value):
    text = json.dumps(value)
    for secret in (str(f.root), PRIVATE_PROMPT, "zwxem"):
        assert secret not in text


# -- grants


def test_grants_are_separate_and_off_by_default(tmp_path, monkeypatch):
    assert set(GRANTS.split(",")) <= NAMES
    others = ",".join(sorted(NAMES - set(GRANTS.split(","))))
    for enable in ("", others):
        root = tmp_path / (enable[:4] or "none")
        root.mkdir()
        f, w = make_track(root, monkeypatch, enable)
        plan = w.plan_training_start()
        assert plan["enabled"] is False
        with pytest.raises(Problem, match="disabled"):
            w.run_experiment(plan["plan_id"])
        assert not f.sent


@pytest.mark.parametrize("action", ACTIONS)
def test_each_action_needs_its_own_grant(tmp_path, monkeypatch, action):
    own = f"train_{action}"
    f, w = make_track(
        tmp_path, monkeypatch, ",".join(sorted(NAMES - {own}))
    )  # every other grant, settings included
    _, preview = arrange(f, w, action)
    plan = preview()
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(plan["plan_id"])
    assert not f.sent
    w.enabled = {own}
    assert finish(w, plan["plan_id"])["state"] == "complete"
    assert f.sent == [action]


# -- the four actions


def test_start_sends_the_reviewed_form_once(track):
    f, w = track
    plan = w.plan_training_start()
    assert not f.sent
    assert plan["will_run"]["source"] == "trainer command"
    assert plan["dataset_pictures"] == 3 and plan["warnings_to_accept"] == []
    assert plan["cost"]["state"] == "unknown"
    assert_private(f, plan)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["outcome"] == "started"
    assert r["request"] == "acknowledged" and r["completed"] == 1
    body = next(b for p, b in f.posts if p == "start")
    assert set(body) == {"family", "values", "image_folder"}
    assert body["values"]["MAX_TRAIN_EPOCHS"] == "12"  # defaults as the page fills them
    assert body["values"]["FUTURE_SETTING"] == "kept"
    assert r["observed"]["run"] == handle(w, f.history[0])
    assert_private(f, r)
    assert w.run_experiment(plan["plan_id"]) == r and f.sent == ["start"]


def test_start_says_what_it_unloads(track):
    _, w = track
    text = " ".join(w.plan_training_start()["effects"])
    assert "Studio" in text and "caption model" in text and "helper" in text


def test_pause_is_a_request_that_ends_with_the_epoch(track):
    f, w = track
    row = f.train()
    f.save_state(row, 4)
    plan = w.plan_training_pause(handle(w, row))
    assert plan["now"]["saved_epoch"] == 4 and plan["now"]["epoch"] == 5
    assert "end of" in plan["checkpoints"] and "id" in plan["race"]
    assert_private(f, plan)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["outcome"] == "pause_requested"
    assert "then pauses" in r["detail"] and f.live["running"]
    with pytest.raises(Problem, match="already"):
        w.plan_training_pause(handle(w, row))


@pytest.mark.parametrize("paused", [False, True])
def test_stop_ends_a_running_or_paused_run(track, paused):
    f, w = track
    row = f.park() if paused else f.train()
    plan = w.plan_training_stop(handle(w, row))
    assert plan["target_state"] == ("paused" if paused else "running")
    assert ("may not show yet" in plan["checkpoints"]) is not paused
    assert ("a pause can save a state alone" in plan["checkpoints"]) is not paused
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["outcome"] == "stopped"
    assert row["result"] == "stopped" and f.sent == ["stop"]


def test_resume_carries_on_the_same_record(track):
    f, w = track
    row = f.park()
    plan = w.plan_training_resume(handle(w, row))
    assert plan["from_epoch"] == 6 and plan["to_epoch"] == 12
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["outcome"] == "resumed"
    assert f.live["running"] and row["result"] == "running"


def test_resume_after_fizgig_restarted_without_a_history_id(track):
    f, w = track
    row = f.park()
    f.restart()
    assert (
        finish(w, w.plan_training_resume(handle(w, row))["plan_id"])["outcome"]
        == "resumed"
    )


# -- the wrong run or state


@pytest.mark.parametrize("action", CONTROLS)
def test_another_run_is_never_the_target(track, action):
    f, w = track
    old = f.record("older")
    arrange(f, w, action)
    with pytest.raises(Problem, match="not the run"):
        getattr(w, f"plan_training_{action}")(handle(w, old))
    assert not f.sent


@pytest.mark.parametrize(
    "action, wrong", [("pause", "paused"), ("resume", "running"), ("stop", "completed")]
)
def test_the_state_must_fit_the_action(track, action, wrong):
    f, w = track
    row = f.train()
    if wrong == "paused":
        f.park(row)
    elif wrong == "completed":
        f.finish_run()
    with pytest.raises(Problem):
        getattr(w, f"plan_training_{action}")(handle(w, row))


@pytest.mark.parametrize("late", [False, True], ids=["before submit", "in the worker"])
@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_new_run_after_the_preview_is_left_alone(track, monkeypatch, action, late):
    f, w = track
    _, preview = arrange(f, w, action)
    key = preview()["plan_id"]

    def swap():
        f.finish_run()
        f.train("next")

    if late:
        in_worker(w, monkeypatch, swap)
        r = finish(w, key)
        assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    else:
        swap()
        with pytest.raises(Problem):
            w.run_experiment(key)
    assert not f.sent and f.live["running"]


def test_stop_planned_for_a_running_run_refuses_once_it_paused(track):
    f, w = track
    row = f.train()
    key = w.plan_training_stop(handle(w, row))["plan_id"]
    f.park(row)
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.sent and row["result"] == "paused"


@pytest.mark.parametrize("action", ACTIONS)
def test_the_run_is_the_last_read_before_the_request(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    finish(w, key)
    names = [p for _, p in f.log]
    assert names[names.index(action) - 1] == "run"


def test_a_change_at_the_very_last_read_sends_nothing(track):
    f, w = track
    row = f.train()
    key = w.plan_training_stop(handle(w, row))["plan_id"]
    f.run_reads = 0
    f.on_run_read = lambda n: n == 3 and (f.finish_run(), f.train("next"))
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_run_that_ended_in_the_race_is_reported_as_unknown(track, action):
    f, w = track
    _, preview = arrange(f, w, action)
    key = preview()["plan_id"]
    f.before[action] = lambda: (f.finish_run(), f.train("next"))
    r = finish(w, key)
    assert r["state"] == "unknown" and "another run" in r["detail"]
    assert r["observed"]["result"] == "finished"


def test_between_two_steps_keeps_the_plan(track):
    f, w = track
    row = f.train()
    key = w.plan_training_stop(handle(w, row))["plan_id"]
    f.live["running"] = False  # one process ended, the next has not begun
    assert w.run_experiment(key)["state"] == "busy" and not f.sent
    f.live["running"] = True
    assert finish(w, key)["outcome"] == "stopped"


def test_nothing_to_stop_is_a_failure(track):
    f, w = track
    row = f.train()
    f.reply["stop"] = dict(ok=False)
    r = finish(w, w.plan_training_stop(handle(w, row))["plan_id"])
    assert r["state"] == "failed" and "nothing to stop" in r["detail"].lower()


# -- stale plans


@pytest.mark.parametrize("action", ACTIONS)
def test_expired_plans_are_refused(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    w.store.put(key, dict(w.store.get("plan", key), expires=0))
    with pytest.raises(Problem, match="expired"):
        w.run_experiment(key)
    assert not f.sent


@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f.saved.update(MAX_TRAIN_EPOCHS="13"),
        lambda f: f.state.update(family="second"),
        lambda f: (f.root / "dataset" / "pic0.txt").write_text(
            "other caption", encoding="utf-8"
        ),
        lambda f: (f.root / "dataset" / "extra.png").write_bytes(b"new"),
        lambda f: (
            (f.root / "dataset" / "sub").mkdir(),
            (f.root / "dataset" / "sub" / "x.png").write_bytes(b"new"),
        ),
        lambda f: (f.root / "private-reg").mkdir(),
        lambda f: setattr(f, "folder_trigger", "other"),
        lambda f: f.warnings.append("a new warning"),
        lambda f: f.schema["sections"][1]["rows"][1].update(hint="reworded"),
    ],
    ids="setting model caption picture subfolder regularisation trigger warning schema".split(),
)
def test_start_refuses_any_change_after_review(track, edit):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    edit(f)
    with pytest.raises(Problem):
        w.run_experiment(key)
    assert not f.sent


def test_a_changed_trainer_command_voids_the_plan(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    real = f.plan
    f.plan = lambda body: {**real(body), "dataset_toml": "batch_size = 9\n"}
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


def test_resume_refuses_a_changed_dataset(track):
    f, w = track
    key = w.plan_training_resume(handle(w, f.park()))["plan_id"]
    (f.root / "dataset" / "pic1.png").write_bytes(b"swapped picture")
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.sent


def test_resume_needs_its_saved_state(track):
    f, w = track
    row = f.park()
    f.live["resume"] = str(f.root / "gone")
    with pytest.raises(Problem, match="saved state"):
        w.plan_training_resume(handle(w, row))


# -- upstream's own checks


def test_warnings_need_exact_acceptance(track):
    f, w = track
    f.warnings = ["2 of 3 pictures have no caption (pic0.png, pic1.png).", "Rate high."]
    seen = w.plan_training_start()
    assert seen["plan_id"] is None and seen["state"] == "warnings"
    ids = [x["id"] for x in seen["warnings_to_accept"]]
    assert len(ids) == 2 and "pic0.png" not in json.dumps(seen)
    for wrong in (ids[:1], [*ids, "warn-" + "0" * 12]):
        assert w.plan_training_start(wrong)["plan_id"] is None
    r = finish(w, w.plan_training_start(ids)["plan_id"])
    assert r["outcome"] == "started"
    assert next(b for p, b in f.posts if p == "start")["anyway"] is True


def test_accepting_warnings_that_are_gone_gives_no_plan(track):
    _, w = track
    assert w.plan_training_start(["warn-" + "0" * 12])["plan_id"] is None


def test_a_warning_that_appears_at_the_post_starts_nothing(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.reply["start"] = dict(warnings=["New: pic0.png has no caption"])
    r = finish(w, key)
    assert r["state"] == "failed" and "warning" in r["detail"]
    assert "pic0.png" not in json.dumps(r)


def test_upstream_problems_and_name_clashes_block_a_start(track):
    f, w = track
    f.problems = [f"A run named subject already has files in {f.output}. Rename it."]
    with pytest.raises(Problem, match="already has files") as e:
        w.plan_training_start()
    assert str(f.root) not in str(e.value)
    f.problems = []
    f.reply["start"] = dict(problems=["name taken"])
    r = finish(w, w.plan_training_start()["plan_id"])
    assert r["state"] == "failed" and "name taken" in r["detail"]


@pytest.mark.parametrize(
    "reply, outcome",
    [
        (dict(ok=True, queued=True, note="Studio is finishing"), "queued"),
        (dict(fetching=True, family="test"), "downloading"),
    ],
)
def test_a_start_that_waits_is_not_called_started(track, reply, outcome):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.reply["start"] = reply
    r = finish(w, key)
    assert r["state"] == "partial" and r["outcome"] == outcome
    # It starts later: the same plan only reads, and finds it.
    f.act("start", next(b for p, b in f.posts if p == "start"))
    r = w.run_experiment(key)
    assert r["state"] == "complete" and r["outcome"] == "started"
    assert f.sent == ["start"]


@pytest.mark.parametrize(
    "case, words",
    [
        ("resume box", "Resume Training"),
        ("crops", "[Dd]etail crops"),
        ("form rules", "form rules"),
        ("no name", "name"),
        ("paused", "paused"),
        ("startup", "interrupted"),
        ("moving", "moving"),
        ("slider", "Standard LoRA"),
    ],
)
def test_a_form_that_cannot_be_bound_is_refused(track, case, words):
    f, w = track
    if case == "resume box":
        f.saved["RESUME_TRAINING"] = str(f.root)
    elif case == "crops":
        (f.root / "dataset" / CROPS_SWITCH).write_text('{"on": true}', encoding="utf-8")
    elif case == "form rules":
        f.saved.update(FAMILY_DOP=True)
    elif case == "no name":
        f.saved["LORA_NAME"] = " "
    elif case == "paused":
        f.park()
    elif case == "startup":
        f.live["startup"] = dict(id="x")
    elif case == "moving":
        f.live["move"] = dict(state="moving")
    else:
        f.saved["FAMILY_KIND"] = "Slider"
    with pytest.raises(Problem, match=words):
        w.plan_training_start()


# -- the GPU and the queue


@pytest.mark.parametrize("reason", [r for r in HOLDS if r not in ("training",)])
@pytest.mark.parametrize("action", ["start", "resume"])
def test_start_and_resume_wait_for_the_gpu(track, action, reason):
    f, w = track
    _, preview = arrange(f, w, action)
    key = preview()["plan_id"]
    if reason == "queued run":
        f.live["web_queue"]["items"].append(dict(id="q"))
    else:
        HOLDS[reason](f)
    assert w.run_experiment(key)["busy"] == [reason]
    assert not f.sent


@pytest.mark.parametrize("reason", [r for r in HOLDS if r not in ("training",)])
@pytest.mark.parametrize("action", ["pause", "stop"])
def test_pause_and_stop_work_while_the_gpu_is_busy(track, action, reason):
    f, w = track
    _, preview = arrange(f, w, action)
    HOLDS[reason](f)
    f.live["web_queue"]["items"].append(dict(id="q"))
    assert finish(w, preview()["plan_id"])["state"] == "complete"


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_pause_and_stop_do_not_wait_for_another_experiment(track, action):
    f, w = track
    _, preview = arrange(f, w, action)
    key, seen = preview()["plan_id"], []
    with w.store.lock(), w.submit_lock:
        t = threading.Thread(target=lambda: seen.append(finish(w, key)), daemon=True)
        t.start()
        t.join(LONGEST)
    assert seen and seen[0]["state"] == "complete"


def test_start_waits_for_a_running_run_and_keeps_the_plan(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.train("other")
    assert w.run_experiment(key)["busy"] == ["training"]
    f.finish_run()
    assert finish(w, key)["outcome"] == "started"


def test_a_download_that_will_start_a_run_is_in_the_way(track):
    f, w = track
    f.fetch["then_start"] = True
    plan = w.plan_training_start()
    assert plan["busy"] == ["model download, then a run"]
    assert w.run_experiment(plan["plan_id"])["state"] == "busy"


def test_busy_in_the_worker_keeps_the_plan(track, monkeypatch):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    in_worker(w, monkeypatch, lambda: f.jobs.update({"look/status": "running"}))
    assert finish(w, key)["state"] == "busy" and not f.sent
    f.jobs["look/status"] = "idle"
    assert finish(w, key)["outcome"] == "started"


def test_a_queue_held_for_the_pause_does_not_block_resume(track):
    f, w = track
    row = f.park()
    f.live["web_queue"].update(items=[dict(id="q")], held=True)
    plan = w.plan_training_resume(handle(w, row))
    assert plan["busy"] == [] and any("queue" in x for x in plan["effects"])
    assert finish(w, plan["plan_id"])["outcome"] == "resumed"


# -- lost replies, retries and restarts


@pytest.mark.parametrize("action", ACTIONS)
def test_a_lost_reply_is_reconciled_by_reads(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    f.lost[action] = "after"
    r = finish(w, key)
    assert r["state"] == "complete" and r["request"] == "sent"
    assert "reply was lost" in r["note"]
    assert w.run_experiment(key) == r and f.sent == [action]


@pytest.mark.parametrize("action", ACTIONS)
def test_a_request_that_never_arrived_stays_unknown(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    f.lost[action] = "before"
    r = finish(w, key)
    assert r["state"] == "unknown" and "not sent again" in r["detail"]
    again = w.run_experiment(key)
    assert again["state"] == "unknown" and f.sent == [action]


@pytest.mark.parametrize("action", ACTIONS)
def test_a_server_error_is_unknown_and_a_rejection_failed(track, action):
    f, w = track
    _, preview = arrange(f, w, action)
    f.code[action] = 400
    r = finish(w, preview()["plan_id"])
    assert r["state"] == "failed" and r["request"] == "rejected"
    f.code[action] = 500
    assert finish(w, preview()["plan_id"])["state"] == "unknown"


@pytest.mark.parametrize("action", ACTIONS)
def test_an_mcp_restart_reads_and_never_sends_again(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    r = finish(w, key)
    for field in ("outcome", "observed", "detail"):
        r.pop(field, None)
    w.store.put(r["experiment_id"], dict(r, state="running", request="sent"))
    w = reopen(f)
    assert w.get_experiment(r["experiment_id"])["state"] == "unknown"
    again = w.run_experiment(key)
    assert again["state"] == "complete" and again["outcome"]
    assert f.sent == [action]


def test_an_mcp_restart_before_the_request_says_nothing_was_sent(track):
    f, w = track
    plan = w.plan_training_start()
    exp = plan["plan_id"].replace("plan-", "exp-", 1)
    body = dict(operation="train_start")
    w.store.put(
        exp, dict(experiment_id=exp, state="submitted", plan=body, pairs=[], total=1)
    )
    r = reopen(f).run_experiment(plan["plan_id"])
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


def test_a_fizgig_restart_voids_the_plan(track):
    f, w = track
    row = f.train()
    key = w.plan_training_stop(handle(w, row))["plan_id"]
    w.client.session = "another"
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.sent


def test_the_same_plan_submitted_together_acts_once(track):
    f, w = track
    key = w.plan_training_stop(handle(w, f.train()))["plan_id"]
    other = reopen(f)
    threads = [
        threading.Thread(target=x.run_experiment, args=(key,))
        for x in (w, other, w, other)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert finish(w, key)["state"] == "complete" and f.sent == ["stop"]


def test_a_failed_read_before_the_request_is_not_unknown(track, monkeypatch):
    f, w = track
    key = w.plan_training_stop(handle(w, f.train()))["plan_id"]

    def broken():
        raise httpx.ReadTimeout("gone")

    in_worker(w, monkeypatch, lambda: setattr(f, "on_run_read", lambda n: broken()))
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]


def test_a_run_that_starts_and_fails_is_reported_failed(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    real = f.act

    def act(route, body):
        reply = real(route, body)
        f.finish_run("failed")
        return reply

    f.act = act
    r = finish(w, key)
    assert r["state"] == "failed" and r["outcome"] == "started"


# -- versions and shapes


@pytest.mark.parametrize("commit", ["a" * 40, None])
@pytest.mark.parametrize("action", ACTIONS)
def test_other_versions_are_unsupported(track, action, commit):
    f, w = track
    f.commit = commit
    _, preview = arrange(f, w, action)
    with pytest.raises(Problem, match="unsupported"):
        preview()
    assert not f.sent


def test_the_checked_later_version_is_supported(track):
    f, w = track
    f.commit = "bf6ccddcad98e96a632c554d148b984cff8a4881"
    assert w.plan_training_start()["plan_id"]


@pytest.mark.parametrize("field", ["running", "pause", "values", "startup"])
def test_an_unexpected_run_shape_is_unsupported(track, field):
    f, w = track
    row = f.train()
    del f.live[field]
    with pytest.raises(Problem, match="unsupported"):
        w.plan_training_stop(handle(w, row))


def test_an_unexpected_reply_is_unknown(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.reply["start"] = dict(started="maybe")
    assert finish(w, key)["state"] == "unknown"


# -- recorded cost


def test_cost_comes_from_matching_finished_runs_only(track):
    f, w = track
    values = w.form_schema("test")[0].complete(f.saved)
    f.record("a", values={**values, "LORA_NAME": "a"}, started_at=0, ended_at=3600)
    f.record("b", values={**values, "LORA_NAME": "b"}, started_at=0, ended_at=5400)
    f.record("c", values={**values, "SEED": "9"}, started_at=0, ended_at=60)
    f.record("d", "stopped", values=values, started_at=0, ended_at=60)
    f.record("e", values=values, started_at=0, ended_at=9e6, resumed_at=5)
    cost = w.plan_training_start()["cost"]
    assert cost["state"] == "recorded" and cost["runs"] == 2
    assert cost["minutes"] == [60, 90]


# -- the client, the server and the records


FORM = dict(family="test", values=dict(LORA_NAME="a"), image_folder="/data")


@pytest.mark.parametrize(
    "route, body",
    [
        ("start", dict(FORM, anyway=False)),
        ("start", dict(FORM, resume="x")),
        ("start", dict(FORM, image_folder="")),
        ("start", dict(FORM, values={})),
        ("start", dict(FORM, values=dict(RESUME_TRAINING="/state"))),
        ("start", dict(FORM, values=dict(__continue="run01"))),
        ("start", {}),
        ("pause", dict(id="x")),
        ("stop", dict(id="x")),
        ("resume", dict(samples={})),
    ],
)
def test_the_client_refuses_other_bodies(route, body):
    with pytest.raises(Problem, match="not permitted"):
        check_post(route, body)


def test_the_client_permits_the_reviewed_bodies():
    check_post("start", FORM)
    check_post("start", dict(FORM, anyway=True))
    for route in CONTROLS:
        check_post(route, {})


def test_the_action_is_listed_with_its_operation(track):
    f, w = track
    r = finish(w, w.plan_training_stop(handle(w, f.train()))["plan_id"])
    (item,) = w.list_experiments(operation="train_stop")["experiments"]
    assert item["experiment_id"] == r["experiment_id"] and item["state"] == "complete"


# -- guards that only one thing protects


def test_a_dataset_edit_after_submission_sends_nothing(track, monkeypatch):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    caption = f.root / "dataset" / "pic0.txt"
    in_worker(
        w, monkeypatch, lambda: caption.write_text("edited late", encoding="utf-8")
    )
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_namesake_in_the_same_folder_is_not_the_target(track, action):
    f, w = track
    namesake = f.record("active", "running")  # left behind by a crash
    f.train("active")
    with pytest.raises(Problem, match="not the run"):
        getattr(w, f"plan_training_{action}")(handle(w, namesake))


def test_an_earlier_run_with_the_same_settings_is_no_proof_of_a_start(track):
    f, w = track
    values = w.form_schema("test")[0].complete(f.saved)
    f.record("subject", values=values)
    f.lost["start"] = "before"
    r = finish(w, w.plan_training_start()["plan_id"])
    assert r["state"] == "unknown" and "outcome" not in r


def test_a_running_run_is_not_resumed(track):
    f, w = track
    row = f.train(resume=str(f.root))
    with pytest.raises(Problem, match="not paused"):
        w.plan_training_resume(handle(w, row))


# -- crash recovery (Store.recover) beside the separate pause and stop locks


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_reading_a_live_pause_or_stop_never_marks_it_unknown(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    seen = []

    def poll():  # mid-request: its worker is alive and worker.lock is free
        exp = key.replace("plan-", "exp-", 1)
        seen.append(w.get_experiment(exp)["state"])
        seen.append(reopen(f).get_experiment(exp)["state"])

    f.before[action] = poll
    assert finish(w, key)["state"] == "complete"
    assert seen == ["running", "running"]


@pytest.mark.parametrize("action", ACTIONS)
def test_a_dead_action_is_marked_unknown_even_beside_live_work(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    r = finish(w, key)
    dead = dict(r, state="running")
    other = "train_pause" if action == "stop" else "train_stop"
    w.store.put(r["experiment_id"], dead)
    with w.store.lock(other):  # another action's worker is alive
        assert w.get_experiment(r["experiment_id"])["state"] == "unknown"
    if action in ("pause", "stop"):
        w.store.put(r["experiment_id"], dead)
        with w.store.lock():  # so is a render's
            assert w.get_experiment(r["experiment_id"])["state"] == "unknown"


def test_a_live_render_is_left_alone_when_a_stop_is_read(track):
    f, w = track
    render = "exp-" + "a" * 32
    body = dict(state="running", plan=dict(operation="sweep"), pairs=[])
    r = finish(w, w.plan_training_stop(handle(w, f.train()))["plan_id"])
    w.store.put(r["experiment_id"], dict(r, state="running"))
    w.store.put(render, body)
    with w.store.lock():
        w.store.recover()
        assert w.store.get("exp", render)["state"] == "running"
    assert w.store.get("exp", r["experiment_id"])["state"] == "unknown"


# -- review round 1


@pytest.mark.parametrize("action", ["resume", "stop"])
@pytest.mark.parametrize("restarted", [True, False])
def test_a_paused_handle_must_own_the_newest_namesake(track, action, restarted):
    """Fizgig stops or resumes the newest record of that name and folder, whatever its id."""
    f, w = track
    stale = f.record("active", "paused", image_folder=str(f.root))
    row = f.park(f.train("active"))
    if restarted:
        f.restart()
    preview = getattr(w, f"plan_training_{action}")
    for handle_of in (stale, row):  # two paused namesakes: ambiguous
        with pytest.raises(Problem, match="not the run"):
            preview(handle(w, handle_of))
    stale["result"] = "stopped"
    with pytest.raises(Problem, match="not the run"):
        preview(handle(w, stale))
    assert preview(handle(w, row))["plan_id"]
    f.record("ACTIVE", "failed")  # newer, and the same run to Fizgig
    with pytest.raises(Problem, match="not the run"):
        preview(handle(w, row))


@pytest.mark.parametrize("field", ["family", "image_folder"])
def test_a_restored_pause_must_match_its_record(track, field):
    f, w = track
    row = f.park()
    f.restart()
    f.live[field] = "second" if field == "family" else str(f.root)
    with pytest.raises(Problem, match="not the run"):
        w.plan_training_stop(handle(w, row))


@pytest.mark.parametrize("case", ["content", "extra file", "model", "preference"])
def test_resume_binds_the_saved_state_and_the_recipe(track, case):
    f, w = track
    row = f.park()
    key = w.plan_training_resume(handle(w, row))["plan_id"]
    state = f.output / "active-000006-state"
    if case == "content":
        (state / "training_state.json").write_text("[]", encoding="utf-8")
    elif case == "extra file":
        (state / "optimizer.bin").write_bytes(b"x")
    elif case == "model":
        f.model = str(f.root / "another.safetensors")
        (f.root / "another.safetensors").write_bytes(b"weights")
    else:
        f.int8 = "1"
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.sent


@pytest.mark.parametrize("case", ["fine-tune", "crops", "problem", "incomplete"])
def test_a_resume_that_cannot_be_verified_is_refused(track, case):
    f, w = track
    row = f.park()
    if case == "fine-tune":
        f.live["resume_mode"] = "ft"
    elif case == "crops":
        (f.root / "dataset" / CROPS_SWITCH).write_text('{"on": true}', encoding="utf-8")
    elif case == "problem":
        f.problems = ["The model file does not exist"]
    else:
        (f.output / "active-000006-state" / "training_state.json").unlink()
    with pytest.raises(Problem):
        w.plan_training_resume(handle(w, row))


def test_an_accepted_warning_does_not_cover_a_later_one(track):
    f, w = track
    f.warnings = ["Warning A."]
    ids = [x["id"] for x in w.plan_training_start()["warnings_to_accept"]]
    plan = w.plan_training_start(ids)
    assert "every warning" in plan["race"]
    first = f.plans
    # Dry runs of a submission: the submit check, the worker's own, the one before the POST.
    f.on_plan = lambda n: n == first + 3 and f.warnings.append("Warning B.")
    r = finish(w, plan["plan_id"])
    assert f.plans == first + 3
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


@pytest.mark.parametrize("action", ["start", "resume"])
def test_the_dry_run_is_the_last_check_but_the_run(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    finish(w, key)
    names = [p for _, p in f.log]
    assert names[: names.index(action)][-2:] == ["plan", "run"]


def test_a_same_size_edit_with_kept_times_voids_the_plan(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    caption = f.root / "dataset" / "pic0.txt"
    s, text = caption.stat(), caption.read_text(encoding="utf-8")
    caption.write_text(text.replace("caption", "NOITPAC"), encoding="utf-8")
    os.utime(caption, ns=(s.st_atime_ns, s.st_mtime_ns))
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


@pytest.mark.parametrize("case", ["caption", "folder", "dataset"])
def test_linked_training_files_are_refused(track, case):
    f, w = track
    folder = f.root / "dataset"
    (f.root / "elsewhere").mkdir()
    (f.root / "note.txt").write_text("zwxem linked", encoding="utf-8")
    if case == "caption":
        (folder / "pic0.txt").unlink()
        (folder / "pic0.txt").symlink_to(f.root / "note.txt")
    elif case == "folder":
        (folder / "more").symlink_to(f.root / "elsewhere")
    else:
        folder.rename(f.root / "real")
        folder.symlink_to(f.root / "real")
    with pytest.raises(Problem, match="link"):
        w.plan_training_start()


def test_an_unreadable_subfolder_is_refused(track, monkeypatch):
    f, w = track
    hidden = f.root / "dataset" / "sub"
    hidden.mkdir()
    real = os.scandir

    def scandir(path="."):
        if os.fspath(path) == str(hidden):
            raise PermissionError
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(Problem, match="cannot be read"):
        w.plan_training_start()


def lost_resume(f, w):
    row = f.park()
    key = w.plan_training_resume(handle(w, row))["plan_id"]
    f.lost["resume"] = "before"
    assert finish(w, key)["state"] == "unknown"
    return row, key


def test_a_later_resume_is_not_credited_to_a_lost_request(track):
    f, w = track
    row, key = lost_resume(f, w)
    row["resumed_at"] = time.time() + 3600
    f.train(row=row)
    r = w.run_experiment(key)
    assert r["state"] == "unknown" and "outcome" not in r
    assert "training now" in r["detail"] and "cannot tell" in r["detail"]


@pytest.mark.parametrize("result", ["stopped", "finished"])
def test_a_resumed_run_that_ended_is_not_called_training(track, result):
    f, w = track
    row, key = lost_resume(f, w)
    row["resumed_at"] = time.time()
    f.train(row=row)
    f.finish_run(result)
    r = w.run_experiment(key)
    assert r["outcome"] == "resumed" and r["observed"]["live"] is False
    assert "training" not in r["detail"] and result in r["detail"]


def test_a_later_start_of_the_same_form_is_not_credited(track):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.lost["start"] = "before"
    finish(w, key)
    f.act("start", next(b for p, b in f.posts if p == "start"))
    f.history[0]["started_at"] = time.time() + 3600
    r = w.run_experiment(key)
    assert r["state"] == "unknown" and "cannot tell" in r["detail"]


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_run_older_than_a_week_can_still_be_paused_and_stopped(track, action):
    """Fizgig then lists a training run's result as unknown."""
    f, w = track
    row = f.train()
    row["result"] = "unknown"
    seen = w.get_training_status()["training"]["run"]
    assert seen == handle(w, row)
    plan = getattr(w, f"plan_training_{action}")(seen)
    assert finish(w, plan["plan_id"])["state"] == "complete"


def test_another_actions_request_does_not_use_up_a_busy_plan(track, monkeypatch):
    f, w = track
    key = w.plan_training_start()["plan_id"]

    def overlap():
        row = f.train("other")
        done = finish(w, w.plan_training_stop(handle(w, row))["plan_id"])
        assert done.get("outcome") == "stopped", done
        f.jobs["look/status"] = "running"

    in_worker(w, monkeypatch, overlap)
    assert finish(w, key)["state"] == "busy" and f.sent == ["stop"]


def test_the_approval_texts_promise_no_more_than_fizgig_does(track):
    f, w = track
    start = w.plan_training_start()
    row = f.train()
    pause = w.plan_training_pause(handle(w, row))
    f.park(row)
    resume = w.plan_training_resume(handle(w, row))
    assert "request" in pause["checkpoints"] and "if" in pause["checkpoints"]
    assert "Nothing trained is lost" not in pause["checkpoints"]
    for plan in (start, resume):
        text = " ".join(plan["effects"])
        assert "out of memory" in text and "lighter" in text


@pytest.mark.parametrize(
    "commit", ["56dfb58", "56dfb585b36097ca7ae6d6469b87bb8992097cb"]
)
def test_an_abbreviated_commit_is_unsupported(track, commit):
    f, w = track
    f.commit = commit
    with pytest.raises(Problem, match="unsupported"):
        w.plan_training_start()


def test_a_late_problem_of_a_resume_stays_private(track):
    f, w = track
    row = f.train()
    row["values"]["CAPTION_TRIGGER_WORD"] = "zwxem"
    key = w.plan_training_resume(handle(w, f.park(row)))["plan_id"]
    f.reply["resume"] = dict(problems=[f"No picture of zwxem in {f.dataset}"])
    r = finish(w, key)
    assert r["state"] == "failed" and "No picture" in r["detail"]
    assert_private(f, r)


def test_recovery_takes_no_lock_that_has_nothing_to_recover(track, monkeypatch):
    """Else a poll of any experiment could turn a stop away at the wrong moment."""
    f, w = track
    w.store.put(
        "exp-" + "a" * 32, dict(state="running", plan=dict(operation="sweep"), pairs=[])
    )
    taken, real = [], w.store.lock
    monkeypatch.setattr(
        w.store, "lock", lambda op="": (taken.append(op or "worker"), real(op))[1]
    )
    w.store.recover()
    assert taken == ["sweep"]  # which is worker.lock, not a pause's or a stop's


def test_a_stop_outwaits_a_lock_held_for_a_moment(track):
    f, w = track
    key = w.plan_training_stop(handle(w, f.train()))["plan_id"]
    held = w.store.lock("train_stop")
    held.acquire()
    threading.Timer(0.2, held.release).start()
    assert finish(w, key)["outcome"] == "stopped"


def test_an_identical_run_from_before_the_preview_is_not_the_start(track):
    f, w = track
    values = w.form_schema("test")[0].complete(f.saved)
    f.record("subject", values=values, started_at=time.time())
    f.lost["start"] = "before"
    r = finish(w, w.plan_training_start()["plan_id"])
    assert r["state"] == "unknown" and "observed" not in r


@pytest.mark.parametrize("action", ["start", "resume"])
def test_the_gpu_is_checked_again_after_the_files(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    first = f.plans
    # The worker's own dry run follows its first GPU check: work that appears then is seen.
    f.on_plan = lambda n: n == first + 2 and f.jobs.update({"look/status": "running"})
    assert finish(w, key)["state"] == "busy" and not f.sent


@pytest.mark.parametrize("action", ["resume", "stop"])
def test_a_paused_slot_needs_a_paused_record(track, action):
    f, w = track
    row = f.park()
    row["result"] = "finished"
    with pytest.raises(Problem, match="not the run"):
        getattr(w, f"plan_training_{action}")(handle(w, row))


def test_a_dead_render_does_not_take_a_live_stop_with_it(track):
    _, w = track
    keys = {op: "exp-" + c * 32 for op, c in (("sweep", "a"), ("train_stop", "b"))}
    for op, key in keys.items():
        w.store.put(key, dict(state="running", plan=dict(operation=op), pairs=[]))
    with w.store.lock("train_stop"):  # only the stop's worker is alive
        w.store.recover()
    states = [w.store.get("exp", key)["state"] for key in keys.values()]
    assert states == ["unknown", "running"]


@pytest.mark.parametrize("action", ["pause", "stop"])
def test_a_running_run_without_an_id_is_refused(track, action):
    f, w = track
    row = f.train()
    del f.live["history_id"]
    with pytest.raises(Problem, match="not the run"):
        getattr(w, f"plan_training_{action}")(handle(w, row))


# -- review round 2


def test_a_resume_must_write_to_the_paused_runs_own_folder(track):
    """Without a folder in the form, Fizgig takes the one in Preferences now."""
    f, w = track
    row = f.park()  # its form names no output folder
    assert w.plan_training_resume(handle(w, row))["plan_id"]
    f.prefs["output_default"] = str(f.root / "elsewhere")  # before the preview
    with pytest.raises(Problem, match="output folder"):
        w.plan_training_resume(handle(w, row))


@pytest.mark.parametrize("case", ["name", "relative", "linked", "missing"])
def test_a_resume_with_an_unverified_destination_is_refused(track, monkeypatch, case):
    f, w = track
    monkeypatch.chdir(f.root)  # where the relative folder would look right by chance
    row = f.park()
    real = f.plan

    def plan(body):
        reply = real(body)
        cmd = reply["stages"][-1]["cmd"]
        if case == "name":
            cmd[cmd.index("--output_name") + 1] = "other"
        elif case == "relative":
            cmd[cmd.index("--output_dir") + 1] = "private-output"
        elif case == "linked":  # the same place, but another record to Fizgig
            link = f.root / "link"
            link.is_symlink() or link.symlink_to(f.output)
            cmd[cmd.index("--output_dir") + 1] = str(link)
        else:
            cmd.remove("--output_dir")
        return reply

    f.plan = plan
    with pytest.raises(Problem, match="output folder"):
        w.plan_training_resume(handle(w, row))


@pytest.mark.parametrize("action", ["start", "resume"])
@pytest.mark.parametrize(
    "case", ["replaced", "retargeted", "shard", "joined", "folder"]
)
def test_a_model_swapped_at_the_same_path_voids_the_plan(track, action, case):
    f, w = track
    base = f.root / "models"
    base.mkdir()
    old, new = base / "old.safetensors", base / "new.safetensors"
    old.write_bytes(b"old"), new.write_bytes(b"new")
    target = old
    if case == "retargeted":
        f.model = str(base / "link.safetensors")
        os.symlink(old, f.model)
    elif case == "shard":
        f.model = str(base / "m-00001-of-00002.safetensors")
        (base / "m-00001-of-00002.safetensors").write_bytes(b"one")
        target = base / "m-00002-of-00002.safetensors"
        target.write_bytes(b"two")
    elif case == "joined":
        f.flags = [f"--vae={old}"]
    elif case == "folder":
        f.flags = ["--text_encoder", str(base)]
    else:
        f.model = str(old)
    key = arrange(f, w, action)[1]()["plan_id"]
    if case == "retargeted":
        os.remove(f.model)
        os.symlink(new, f.model)
    elif case == "folder":
        old.write_bytes(b"rewritten in place")  # the folder's own times stay
    else:
        os.replace(new, target)
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.sent


@pytest.mark.parametrize("action", ["start", "resume"])
def test_a_launch_without_a_checkable_model_is_refused(track, action):
    f, w = track
    f.model = "models/relative.safetensors"
    _, preview = arrange(f, w, action)
    with pytest.raises(Problem, match="base model"):
        preview()


@pytest.mark.parametrize("action", ["start", "resume"])
def test_the_chosen_gpu_is_bound(track, action):
    f, w = track
    key = arrange(f, w, action)[1]()["plan_id"]
    f.prefs["cuda_device"] = "GPU-b"
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


@pytest.mark.parametrize("change", ["detector", "model file"])
def test_face_boost_binds_the_face_finder(track, change):
    f, w = track
    yolo = f.root / "faces.onnx"
    yolo.write_bytes(b"one")
    f.faces["yolo_model"] = str(yolo)
    f.flags = ["--face_weight", "2", "--face_area", "head"]
    key = w.plan_training_start()["plan_id"]
    if change == "detector":
        f.faces["detector"] = "yolo"
    else:
        yolo.write_bytes(b"other")
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


@pytest.mark.parametrize("action", ["start", "resume"])
def test_training_shared_with_a_helper_is_refused(track, action):
    f, w = track
    f.flags = ["--gradient_checkpointing", "on"]  # only a helper's share sets it
    _, preview = arrange(f, w, action)
    with pytest.raises(Problem, match="helper"):
        preview()


def test_a_relative_file_setting_is_refused(track):
    f, w = track
    f.saved["CONTEXT_LORA_PATH"] = "loras/context.safetensors"
    with pytest.raises(Problem, match="relative"):
        w.plan_training_start()


@pytest.mark.parametrize("reply", [dict(ok=True, queued=True), dict(fetching=True)])
def test_a_postponed_start_outside_the_window_is_not_credited(track, reply):
    f, w = track
    key = w.plan_training_start()["plan_id"]
    f.reply["start"] = reply
    assert finish(w, key)["state"] == "partial"
    f.act("start", next(b for p, b in f.posts if p == "start"))
    f.history[0]["started_at"] = time.time() + 3600
    r = w.run_experiment(key)
    assert r["state"] == "partial" and r["outcome"] != "started"
    assert "cannot tell" in r["detail"]


@pytest.mark.parametrize("action, result", [("stop", "stopped"), ("pause", "paused")])
@pytest.mark.parametrize("settles", [True, False])
def test_contradictory_reads_are_retried_then_unknown(track, action, result, settles):
    f, w = track
    row, preview = arrange(f, w, action)
    key = preview()["plan_id"]
    real, reads = f.act, []

    def act(route, body):
        f.live["pause"] = False
        row["result"] = result  # the history says so, but the slot trains that very run
        return dict(ok=True)

    def settle(_):
        if f.sent:
            reads.append(1)
            if settles and len(reads) == 3:
                f.live.update(state=result, running=False)

    f.act, f.on_run_read = act, settle
    r = finish(w, key)
    f.act = real
    if settles:
        assert r["state"] == "complete" and r["outcome"] == result
    else:
        assert r["state"] == "unknown" and "outcome" not in r
        assert len(reads) == lifecycle.READ_TRIES


@pytest.mark.parametrize("restarted", [True, False])
def test_a_stopped_record_of_a_paused_slot_is_not_settled(track, restarted):
    """After a restart Fizgig restores a pause without the record's id, even one whose record
    says stopped, when its pause file could not be removed."""
    f, w = track
    row = f.train()
    key = w.plan_training_stop(handle(w, row))["plan_id"]

    def act(route, body):
        f.park(row)
        row["result"] = "stopped"
        if restarted:
            f.restart()
        return dict(ok=True)

    f.act = act
    r = finish(w, key)
    assert r["state"] == "unknown" and "outcome" not in r


@pytest.mark.parametrize("restarted", [True, False])
@pytest.mark.parametrize("slot", ["stopped", "another run"])
def test_a_paused_record_without_its_paused_slot_is_not_settled(track, slot, restarted):
    f, w = track
    row = f.train()
    key = w.plan_training_pause(handle(w, row))["plan_id"]

    def act(route, body):
        f.park(row)
        if slot == "stopped":
            f.live.update(state="stopped", resume="")
        else:
            f.live["lora"] = "other"
        if restarted:
            f.restart()
        return dict(ok=True)

    f.act = act
    r = finish(w, key)
    assert r["state"] == "unknown" and "outcome" not in r


@pytest.mark.parametrize("restarted", [True, False])
def test_a_pause_that_was_reached_is_reported_paused(track, restarted):
    f, w = track
    row = f.train()
    key = w.plan_training_pause(handle(w, row))["plan_id"]

    def act(route, body):
        f.park(row)
        if restarted:
            f.restart()
        return dict(ok=True)

    f.act = act
    assert finish(w, key)["outcome"] == "paused"


def test_the_dry_run_flags_read_both_spellings():
    cmd = ["python", "train.py", "--dit", "/a", "--dit=/b", "--vae"]
    assert launch_command.flags(cmd, "--dit") == ["/a", "/b"]
    assert launch_command.flags(cmd, "--vae") == []


def test_a_face_finder_file_with_a_relative_path_is_refused(track):
    f, w = track
    f.faces["yolo_model"] = "models/faces.onnx"
    f.flags = ["--face_weight", "2"]
    with pytest.raises(Problem, match="full path"):
        w.plan_training_start()


def test_a_face_finder_file_that_appears_later_voids_the_plan(track):
    """Fizgig's default file may be absent, which is no reason to refuse."""
    f, w = track
    f.faces["local_model"] = str(f.root / "default.onnx")
    f.flags = ["--face_weight", "2"]
    key = w.plan_training_start()["plan_id"]
    (f.root / "default.onnx").write_bytes(b"downloaded")
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


# -- files Fizgig writes at every start


def written(f):
    """The prompt file the trainer command names."""
    path = f.output / "sample" / "test_prompts.txt"
    path.parent.mkdir()
    path.write_text("earlier", encoding="utf-8")
    f.flags += ["--sample_prompts", str(path)]
    return path


@pytest.mark.parametrize("action", ["start", "resume"])
def test_rewriting_a_file_fizgig_writes_itself_keeps_the_plan(track, action):
    f, w = track
    path = written(f)
    key = arrange(f, w, action)[1]()["plan_id"]
    path.write_text("another run's prompts", encoding="utf-8")
    assert finish(w, key)["state"] == "complete"


@pytest.mark.parametrize("how", ["link", "hard link", "linked folder"])
@pytest.mark.parametrize("action", ["start", "resume"])
def test_a_redirected_file_fizgig_would_overwrite_voids_the_plan(track, action, how):
    f, w = track
    path = written(f)
    key = arrange(f, w, action)[1]()["plan_id"]
    precious = f.root / "elsewhere" / path.name
    precious.parent.mkdir()
    precious.write_text("precious", encoding="utf-8")
    path.unlink()
    if how == "link":
        path.symlink_to(precious)
    elif how == "hard link":
        os.link(precious, path)
    else:
        path.parent.rmdir()
        path.parent.symlink_to(precious.parent, target_is_directory=True)
    with pytest.raises(Problem, match="link|Preview again"):
        w.run_experiment(key)
    assert not f.sent and precious.read_text(encoding="utf-8") == "precious"


@pytest.mark.parametrize("link", [os.symlink, os.link], ids=["link", "hard link"])
def test_a_file_that_already_leads_elsewhere_gets_no_plan(track, link):
    f, w = track
    path = written(f)
    precious = f.root / "precious.txt"
    path.rename(precious)
    link(precious, path)
    with pytest.raises(Problem, match="is a link, or shares"):
        w.plan_training_start()


def test_a_written_file_that_is_also_an_input_stays_bound(track):
    f, w = track
    path = written(f)
    f.flags += ["--context_lora_path", str(path)]
    key = w.plan_training_start()["plan_id"]
    path.write_text("changed input", encoding="utf-8")
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)


def test_a_relative_output_folder_is_never_looked_up_here(track, monkeypatch):
    f, _ = track
    row = f.train()
    f.save_state(row, 4)
    assert saved_epoch(row) == 4
    monkeypatch.chdir(f.root)
    assert saved_epoch(dict(row, output_dir=f.output.name)) is None
