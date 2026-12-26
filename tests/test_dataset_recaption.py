"""plan_recaption and plan_caption_restore against a synthetic Fizgig folder."""

import json
import os

import httpx
import pytest
from dataset_fake import PRIVATE, finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import file_sha, image_id

IDS = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda s: None)
    return make_lab(tmp_path, monkeypatch)


def plan(w, *stems, **options):
    return w.plan_recaption("current", [IDS[s] for s in stems], **options)


def recaption(w, *stems, **options):
    return finish(w, plan(w, *stems, **options)["plan_id"])


def restore(w, r, **options):
    return finish(w, w.plan_caption_restore(r["experiment_id"], **options)["plan_id"])


def captions(f):
    return {p.name: file_sha(p) for p in f.folder.rglob("*.txt")}


def crops(f):
    for size in ("0.5mp", "1mp"):
        d = f.folder / "fizgig_detail_crops" / size
        d.mkdir(parents=True)
        (d / "a.png").write_bytes(b"crop")
        (d / "a.txt").write_text(f"zwxem, crop {size}", encoding="utf-8")


# -- planning


def test_preview_writes_nothing_and_shows_no_text(ds):
    f, w = ds
    before = captions(f)
    p = plan(w, "a", "f")
    assert (
        p["model"] == "qwen3vl" and p["task"] == "training" and p["max_tokens"] == 120
    )
    assert p["pictures"] == 2 and p["without_caption"] == 1 and p["gpu"] is True
    assert p["trigger_set"] is True and p["enabled"] and p["backup_mb"] > 0
    assert captions(f) == before and f.posts == []
    private(f, p)
    assert f.instruction not in json.dumps(p)


def test_needs_its_own_grant(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch, enable="captions,masks,remove")
    p = plan(w, "a")
    assert p["enabled"] is False
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(p["plan_id"])
    assert not writes(f)


@pytest.mark.parametrize("route", ["profile", "royale", "refmod"])
def test_refused_while_a_fizgig_gpu_job_runs(ds, route, monkeypatch):
    f, w = ds
    real = w.api

    def request(path, *args, **kw):
        reply = real(path, *args, **kw)
        return dict(reply, state="running") if path == route + "/status" else reply

    monkeypatch.setattr(w, "api", request)
    with pytest.raises(Problem, match="GPU"):
        plan(w, "a")


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.train_elsewhere(),
        lambda f: f.train_here(paused=True),
        lambda f: f.run_state["web_queue"]["items"].append(dict(id="q")),
        lambda f: f.status.update(state="ready", rendering=True),
        lambda f: f.job.update(state="running"),
        lambda f: f.look.update(state="running"),
        lambda f: setattr(f, "caption_state", "running"),
        lambda f: setattr(f, "caption_state", "loading"),
    ],
    ids=["elsewhere", "paused", "queued", "studio", "prep", "look", "captions", "load"],
)
def test_refused_while_anything_uses_the_gpu(ds, change):
    f, w = ds
    change(f)
    with pytest.raises(Problem):
        plan(w, "a")
    assert f.posts == []


HOLDS_GPU = {
    "studio model loaded": lambda f: f.status.update(state="ready"),
    "lora extraction": lambda f: setattr(f, "extract", "running"),
    "helper previews": lambda f: f.helper["worker"].update(state="ready"),
    "helper training share": lambda f: f.helper["sharing"].append("lead"),
}


@pytest.mark.parametrize("reason", HOLDS_GPU)
def test_refused_for_the_same_reasons_as_a_render(ds, reason):
    f, w = ds
    p = plan(w, "a")
    HOLDS_GPU[reason](f)
    with pytest.raises(Problem, match=reason):
        plan(w, "a")
    assert w.run_experiment(p["plan_id"])["busy"] == [reason]
    assert f.posts == []


def test_a_loaded_caption_model_does_not_refuse_a_recaption(ds):
    f, w = ds
    f.caption_state = "loaded"
    assert plan(w, "a")["plan_id"]


def test_refused_while_comfyui_renders(ds):
    f, w = ds
    f.comfy_running, f.comfy_queue = True, ["someone"]
    with pytest.raises(Problem, match="ComfyUI"):
        plan(w, "a")
    f.comfy_queue = []
    assert plan(w, "a")["plan_id"]


def test_an_unclear_comfyui_is_never_idle(ds):
    f, w = ds
    f.comfy_error = httpx.ReadTimeout("slow")
    with pytest.raises(Problem, match="ComfyUI"):
        plan(w, "a")


def test_worker_refuses_work_that_appears_before_the_post(ds):
    f, w = ds
    p = plan(w, "a")

    def flip():
        f.comfy_running, f.comfy_queue = True, ["someone"]

    f.on_worker_read = flip
    r = finish(w, p["plan_id"])
    assert r["state"] == "busy" and not writes(f)


# -- the model must be on this computer


def test_a_model_not_downloaded_is_refused(ds):
    f, w = ds
    f.downloaded["florence2_base"] = False
    with pytest.raises(Problem, match="not downloaded"):
        plan(w, "a", model="florence2_base")
    del f.downloaded["florence2_base"]
    with pytest.raises(Problem, match="not downloaded"):
        plan(w, "a", model="florence2_base")


def test_a_split_model_counts_only_when_loaded(ds):
    # Fizgig calls a model downloaded once any weight file is there, so an interrupted
    # download of a model in several files looks complete.
    f, w = ds
    with pytest.raises(Problem, match="cannot tell"):
        plan(w, "a", model="joycaption_beta_one")
    f.caption_state = "loaded"
    f.cap.update(loaded=True, model="JoyCaption")
    assert plan(w, "a", model="joycaption_beta_one")["model"] == "joycaption_beta_one"


def test_qwen_needs_its_file(ds):
    f, w = ds
    f.qwen = False
    with pytest.raises(Problem, match="offers no such captioner"):
        plan(w, "a", model="qwen3vl")
    assert plan(w, "a")["model"] == "florence2_base"


def test_worker_refuses_a_model_that_went_away(ds):
    f, w = ds
    p = plan(w, "a", model="florence2_base")
    f.on_worker_read = lambda: f.downloaded.update(florence2_base=False)
    r = finish(w, p["plan_id"])
    assert r["state"] == "failed" and not writes(f)


# -- tasks and instructions


def test_task_and_instruction_follow_the_captioner(ds):
    f, w = ds
    assert plan(w, "a", task="short")["max_tokens"] == 60
    assert plan(w, "a", model="florence2_base")["task"] == "<CAPTION>"
    for bad in (
        dict(task="nonsense"),
        dict(model="florence2_base", task="short"),
        dict(model="florence2_base", instruction="Say more."),
        dict(task="short", instruction="Say more."),
        dict(task="concept"),
    ):
        with pytest.raises(Problem):
            plan(w, "a", **bad)


def test_own_instruction_is_sent_and_never_returned(ds):
    f, w = ds
    r = recaption(w, "a", instruction="Name the clothes.", max_tokens=80)
    body = writes(f)[0][1]
    assert body["instruction"] == "Name the clothes." and body["max_tokens"] == 80
    assert "Name the clothes" not in json.dumps(r) and r["plan"]["task"] == "own"


def test_an_instruction_edited_in_fizgig_breaks_the_plan(ds):
    f, w = ds
    p = plan(w, "a")
    f.instruction = "Something else."
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(p["plan_id"])


def test_shared_stems_and_odd_names_are_refused(ds):
    f, w = ds
    (f.folder / "a.jpg").write_bytes(b"x")
    with pytest.raises(Problem, match="share a name"):
        plan(w, "a")
    # A line separator splits lines as a newline does, and Windows allows it in a name.
    names = ["g\u2028h.png"] + (["g\nh.png"] if os.name == "posix" else [])
    for name in names:
        (f.folder / name).write_bytes(b"x")
        with pytest.raises(Problem, match="line break"):
            w.plan_recaption("current", [image_id(name)])


# -- running


def test_only_the_chosen_captions_change(ds):
    f, w = ds
    crops(f)
    before = captions(f)
    r = recaption(w, "a", "f")
    assert r["state"] == "complete", r
    (route, body), unload = writes(f)
    assert route == "captions/ai" and unload == ("captions/unload", {})
    assert body["only"] == [str(f.folder / "a.png"), str(f.folder / "f.png")]
    assert body["trigger"] == "zwxem" and body["instruction"] == f.instruction
    assert r["result"] == dict(
        changed=2, unchanged=0, failed=0, others_changed=0, trigger_lost=0, backup=True
    )
    dest = w.store.root / "backups" / r["experiment_id"]
    assert {p.name for p in dest.glob("*.txt")} == {f"{s}.txt" for s in "abcde"}
    assert len(list(dest.rglob("fizgig_detail_crops/*/a.txt"))) == 2
    assert (f.folder / "b.txt").read_text(encoding="utf-8").startswith(PRIVATE)
    assert {k: v for k, v in captions(f).items() if k in ("b.txt", "c.txt")} == {
        k: before[k] for k in ("b.txt", "c.txt")
    }
    private(f, r)
    assert f.ai_text not in json.dumps(r)


def test_follows_the_job_to_its_end(ds):
    f, w = ds
    p = plan(w, "a")
    steps = [("loading", "loading"), ("running", "loading"), ("running", "loading")]
    f.after_write = lambda route: route == "captions/ai" and f.ai_steps.extend(steps)
    assert finish(w, p["plan_id"])["state"] == "complete"
    assert f.ai_steps == []


def test_finished_progress_is_not_stale(ds):
    f, w = ds
    p = plan(w, "a", "b")
    f.after_write = lambda route: (
        route == "captions/ai" and f.ai_steps.append(("running", "loading"))
    )
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["progress"] == dict(done=2, total=2)
    assert (r["completed"], r["total"]) == (1, 1)


def test_a_stopped_job_keeps_its_last_count(ds):
    f, w = ds
    f.ai_stop_after = 1
    r = recaption(w, "a", "b")
    assert r["state"] == "partial" and r["completed"] == 0
    assert r["progress"] == dict(done=1, total=2)


def downloading(f):
    steps = [("loading", "downloading")] * 2
    f.after_write = lambda route: route == "captions/ai" and f.ai_steps.extend(steps)


def test_a_download_that_starts_anyway_is_reported(ds):
    f, w = ds
    p = plan(w, "a")
    downloading(f)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["note"].count("download") == 1


def test_an_earlier_note_does_not_hide_a_download(ds):
    f, w = ds
    f.ai_skips = {"b"}
    p = plan(w, "a", "b")
    downloading(f)
    note = finish(w, p["plan_id"])["note"]
    assert "another number of files" in note and note.count("download") == 1


def test_fewer_files_than_asked_is_followed_to_its_end(ds):
    # Fizgig's status counts the files of its reply, not of the request.
    f, w = ds
    f.ai_skips = {"b"}
    r = recaption(w, "a", "b")
    assert r["state"] == "partial" and r["result"]["changed"] == 1
    assert "another number of files" in r["note"] and "1 of 2" in r["detail"]


def test_counts_captions_that_lost_the_trigger(ds):
    f, w = ds
    f.ai_drops_trigger = True
    r = recaption(w, "a", "b", "f")
    # Synthetic captions open with "zwxem-private": the trigger as a whole word.
    assert r["result"]["trigger_lost"] == 2
    assert [i["trigger_lost"] for i in r["images"]] == [True, True, False]


def test_a_trigger_saved_with_a_comma_is_sent_without_it(ds):
    f, w = ds
    f.trigger = "zwxem, "
    assert recaption(w, "a")["result"]["trigger_lost"] == 0
    assert (
        (f.folder / "a.txt").read_text(encoding="utf-8").startswith("zwxem, a person")
    )


def test_without_a_saved_trigger_nothing_is_claimed(ds):
    f, w = ds
    f.trigger = ""
    p = plan(w, "a")
    assert p["trigger_set"] is False and any("trigger" in e for e in p["effects"])
    assert finish(w, p["plan_id"])["result"]["trigger_lost"] is None


def test_failed_and_stopped_jobs_are_partial(ds):
    f, w = ds
    f.ai_fails = {"b"}
    r = recaption(w, "a", "b")
    assert r["state"] == "partial" and r["result"]["failed"] == 1
    assert r["result"]["changed"] == 1
    f.ai_fails, f.ai_stop_after = set(), 1
    f.ai_text = "someone indoors"
    r = recaption(w, "a", "b")
    assert r["state"] == "partial" and r["result"]["changed"] == 1


def test_a_job_that_writes_nothing_is_failed(ds):
    f, w = ds
    f.ai_fails = {"a"}
    r = recaption(w, "a")
    assert r["state"] == "failed" and r["result"]["changed"] == 0


@pytest.mark.parametrize("crop", [False, True])
def test_another_caption_changing_is_reported(ds, crop):
    f, w = ds
    crops(f)
    target = f.folder / ("fizgig_detail_crops/1mp/a.txt" if crop else "c.txt")
    f.after_write = lambda route: target.write_text("unexpected", encoding="utf-8")
    r = recaption(w, "a")
    assert r["state"] == "partial" and r["result"]["others_changed"] == 1


def test_a_lost_start_is_unknown_and_never_resent(ds):
    f, w = ds
    f.fault, f.fault_route = "timeout_after_send", "captions/ai"
    r = recaption(w, "a")
    assert r["state"] == "unknown" and len(writes(f)) == 1
    f.fault = ""
    assert restore(w, r)["state"] == "complete"
    assert (f.folder / "a.txt").read_text(encoding="utf-8").startswith(PRIVATE)


def test_another_job_taking_over_is_unknown(ds):
    f, w = ds
    p = plan(w, "a")
    f.after_write = lambda route: f.cap.update(total=9)
    assert finish(w, p["plan_id"])["state"] == "unknown"


def test_fizgig_restarting_during_the_job_is_unknown(ds):
    f, w = ds
    p = plan(w, "a")
    f.after_write = lambda route: setattr(w.client, "session", "another")
    r = finish(w, p["plan_id"])
    assert r["state"] == "unknown" and "restarted" in r["detail"]


def test_a_caption_with_several_lines_is_announced(ds):
    f, w = ds
    (f.folder / "a.txt").write_text("zwxem, one\nzwxem, two", encoding="utf-8")
    p = plan(w, "a")
    assert p["several_lines"] == 1 and any("several lines" in e for e in p["effects"])


def test_a_caption_changed_before_the_post_is_refused(ds):
    f, w = ds
    p = plan(w, "a")
    f.on_worker_read = lambda: (f.folder / "notes.txt").write_text(
        "new file", encoding="utf-8"
    )
    r = finish(w, p["plan_id"])
    assert r["state"] == "failed" and not writes(f)


def no_way_back(w, r):
    with pytest.raises(Problem, match="wrote nothing"):
        w.get_experiment(r["experiment_id"], include_text=True)
    with pytest.raises(Problem, match="wrote nothing"):
        w.plan_caption_restore(r["experiment_id"])


def test_a_run_refused_before_the_post_has_nothing_to_restore(ds):
    f, w = ds
    p = plan(w, "a")
    f.on_worker_read = lambda: (
        setattr(f, "comfy_running", True) or f.comfy_queue.append("someone")
    )
    r = finish(w, p["plan_id"])
    assert r["state"] == "busy" and "backup" not in r and not writes(f)
    no_way_back(w, r)


def test_a_run_fizgig_refused_has_nothing_to_restore(ds):
    f, w = ds
    f.fault, f.fault_route = "error_400", "captions/ai"
    r = recaption(w, "a")
    assert r["state"] == "failed" and len(writes(f)) == 1
    no_way_back(w, r)


# -- the caption model afterwards


def unloads(f):
    return [p for p, _ in writes(f)].count("captions/unload")


@pytest.mark.parametrize(
    ("fails", "state"), [((), "complete"), ("b", "partial"), ("ab", "failed")]
)
def test_the_model_it_loaded_is_unloaded(ds, fails, state):
    f, w = ds
    f.ai_fails = set(fails)
    r = recaption(w, "a", "b")
    assert r["state"] == state and r["model_unloaded"] is True and "note" not in r
    assert unloads(f) == 1 and f.cap["loaded"] is False


def test_a_model_already_loaded_stays_loaded(ds):
    f, w = ds
    p = plan(w, "a")
    # Loaded by the user after the preview: what counts is the start of the run.
    f.caption_state = "loaded"
    f.cap.update(loaded=True, model="Qwen3-VL")
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["model_unloaded"] is False
    assert unloads(f) == 0 and f.cap["loaded"] is True


def test_another_loaded_captioner_does_not_keep_this_one(ds):
    f, w = ds
    f.caption_state = "loaded"
    f.cap.update(loaded=True, model="JoyCaption")
    assert recaption(w, "a")["model_unloaded"] is True and unloads(f) == 1


@pytest.mark.parametrize("kind", ["timeout_after_send", "no_ok", "error_400"])
def test_a_lost_unload_only_adds_a_note(ds, kind):
    f, w = ds
    f.fault, f.fault_route = kind, "captions/unload"
    r = recaption(w, "a")
    assert r["state"] == "complete" and r["write"] == "acknowledged"
    assert r["model_unloaded"] is None and "unload" in r["note"]
    assert unloads(f) == 1


def after_the_job(f, monkeypatch, w, hook):
    """Call hook once the recaption's outcome is checked, just before the unload."""
    real = w.verify_recaption

    def verify(*args):
        real(*args)
        hook()

    monkeypatch.setattr(w, "verify_recaption", verify)


@pytest.mark.parametrize(
    "change",
    [
        lambda f: setattr(f, "caption_state", "running"),
        lambda f: f.cap.update(total=7, done=7, ok=7),
        lambda f: f.cap.update(model="JoyCaption"),
    ],
    ids=["busy", "finished", "model"],
)
def test_a_model_someone_else_uses_since_is_left_alone(ds, monkeypatch, change):
    f, w = ds
    after_the_job(f, monkeypatch, w, lambda: change(f))
    r = recaption(w, "a")
    assert r["state"] == "complete" and r["model_unloaded"] is False
    assert "left loaded" in r["note"] and unloads(f) == 0


def test_a_restart_before_the_unload_sends_nothing(ds, monkeypatch):
    f, w = ds
    after_the_job(f, monkeypatch, w, lambda: setattr(w.client, "session", "another"))
    r = recaption(w, "a")
    assert r["state"] == "complete" and "left loaded" in r["note"]
    assert unloads(f) == 0


def test_a_model_already_gone_needs_no_unload(ds, monkeypatch):
    f, w = ds

    def gone():
        f.caption_state = "idle"
        f.cap.update(loaded=False, model="")

    after_the_job(f, monkeypatch, w, gone)
    assert recaption(w, "a")["model_unloaded"] is True and unloads(f) == 0


def test_an_unknown_job_is_never_unloaded(ds):
    f, w = ds
    p = plan(w, "a")
    f.after_write = lambda route: f.cap.update(total=9)
    assert finish(w, p["plan_id"])["state"] == "unknown" and unloads(f) == 0


# -- review, then keep or restore


def test_text_only_on_request(ds):
    f, w = ds
    r = recaption(w, "a", "f")
    shown = w.get_experiment(r["experiment_id"], include_text=True)["texts"]
    assert shown[0]["image"] == IDS["a"] and shown[0]["before"].startswith(PRIVATE)
    assert shown[0]["after"] == "zwxem, a person outdoors a"
    assert shown[1]["before"] is None and shown[1]["after"].endswith("f")
    assert "texts" not in w.get_experiment(r["experiment_id"])


def test_include_text_needs_a_recaption(ds):
    f, w = ds
    r = finish(w, w.plan_masks("current", kind="person")["plan_id"])
    with pytest.raises(Problem, match="recaption"):
        w.get_experiment(r["experiment_id"], include_text=True)


def test_restore_brings_back_the_exact_captions(ds):
    f, w = ds
    before = captions(f)
    r = recaption(w, "a", "b", "f")
    p = w.plan_caption_restore(r["experiment_id"])
    assert p["changes"] == 2 and p["no_earlier_caption"] == 1 and p["gpu"] is False
    assert "texts" not in p
    private(f, p)
    back = finish(w, p["plan_id"])
    assert back["state"] == "complete", back
    now = captions(f)
    assert now.pop("f.txt") and now == before
    private(f, back)
    with pytest.raises(Problem, match="nothing"):
        w.plan_caption_restore(r["experiment_id"])


def test_restore_a_choice_with_text(ds):
    f, w = ds
    r = recaption(w, "a", "b")
    p = w.plan_caption_restore(r["experiment_id"], [IDS["b"]], include_text=True)
    assert p["texts"][0]["after"].startswith(PRIVATE)
    assert finish(w, p["plan_id"])["state"] == "complete"
    assert (f.folder / "a.txt").read_text(
        encoding="utf-8"
    ) == "zwxem, a person outdoors a"
    with pytest.raises(Problem, match="not part of"):
        w.plan_caption_restore(r["experiment_id"], [IDS["c"]])


def test_restore_says_what_was_edited_since(ds):
    f, w = ds
    r = recaption(w, "a", "b")
    (f.folder / "a.txt").write_text("zwxem, my own edit", encoding="utf-8")
    assert w.plan_caption_restore(r["experiment_id"])["edited_since"] == [IDS["a"]]


def test_a_damaged_backup_is_refused(ds):
    f, w = ds
    r = recaption(w, "a")
    (w.store.root / "backups" / r["experiment_id"] / "a.txt").write_text(
        "damaged", encoding="utf-8"
    )
    with pytest.raises(Problem, match="backup"):
        w.plan_caption_restore(r["experiment_id"])


def test_restore_needs_a_recaption(ds):
    f, w = ds
    r = finish(w, w.plan_masks("current", kind="person")["plan_id"])
    with pytest.raises(Problem, match="recaption"):
        w.plan_caption_restore(r["experiment_id"])
