"""One GPU policy (gpu_busy.py) for every operation that uses the GPU, against synthetic fakes."""

import socket
import threading
import time

import httpx
import pytest
from comfy_fake import finish as finish_render
from comfy_fake import make_lab as make_comfy_lab
from dataset_fake import finish as finish_dataset
from dataset_fake import make_lab as make_dataset_lab
from dataset_fake import writes
from test_comfy_render import plan as comfy_plan
from test_royale import plan as royale_plan
from test_royale import tour  # noqa: F401
from test_workbench import finish, lab, preview  # noqa: F401

from fizgig_mcp import gpu_busy
from fizgig_mcp.client import Problem
from fizgig_mcp.comfy_client import ComfyClient, NotRunning
from fizgig_mcp.datasets import image_id

QUEUE = "comfyui queue"
SILENT = "comfyui not answering"
STOPPED = (
    "ComfyUI is not running at the configured address, so its queue was not checked."
)


def refused():
    error = httpx.ConnectError("refused")
    error.__cause__ = ConnectionRefusedError()
    return error


class Queue:
    """ComfyUI's GET /queue, the only thing the policy may ask of it."""

    def __init__(self, running=(), pending=(), error=None, code=200, rows=None):
        self.running, self.pending = list(running), list(pending)
        self.error, self.code, self.rows = error, code, rows
        self.reads = 0

    def __call__(self, req):
        assert (req.method, req.url.path) == ("GET", "/queue")
        self.reads += 1
        if self.error:
            raise self.error
        rows = lambda ids: [[0, i, {}, {}, []] for i in ids]  # noqa: E731
        if self.rows is not None:
            return httpx.Response(200, json=self.rows)
        return httpx.Response(
            self.code,
            json=dict(
                queue_running=rows(self.running), queue_pending=rows(self.pending)
            ),
        )


def use_comfy(w, monkeypatch, queue):
    monkeypatch.setenv("FIZGIG_COMFY_URL", "http://127.0.0.1:9188")
    w.comfy = ComfyClient(httpx.MockTransport(queue))
    return queue


def clear_comfy(w, monkeypatch):
    monkeypatch.delenv("FIZGIG_COMFY_URL")

    def handler(req):
        raise AssertionError("ComfyUI is not configured")

    w.comfy = ComfyClient(httpx.MockTransport(handler))


def in_worker(w, monkeypatch, hook):
    """Call hook once, at the worker's first read: after run_experiment's own checks."""
    real, todo = w.api, [hook]

    def api(*args, **kw):
        if todo and threading.current_thread() is not threading.main_thread():
            todo.pop()()
        return real(*args, **kw)

    monkeypatch.setattr(w, "api", api)


# -- Studio, the Profiler and Royale


@pytest.fixture(params=["studio", "quick", "royale"])
def gpu_op(request):
    """(fake, workbench, plan id) of a GPU operation that Fizgig itself runs."""
    if request.param == "royale":
        f, w, run = request.getfixturevalue("tour")
        return f, w, royale_plan(w, run)["plan_id"]
    f, w, ck = request.getfixturevalue("lab")
    if request.param == "studio":
        return f, w, preview(w, ck)
    return f, w, w.profile_lora(ck, "quick", "token person")["plan_id"]


HOLDS = {
    "training": lambda f: setattr(f, "busy", True),
    "queued run": lambda f: f.queued.append(dict(id="q")),
    "image prep": lambda f: f.jobs.update({"prep/status": "running"}),
    "ai captions": lambda f: f.jobs.update({"captions/status": "running"}),
    "lora extraction": lambda f: f.jobs.update({"extract/status": "running"}),
    "helper previews": lambda f: f.helper["worker"].update(state="ready"),
    "helper training share": lambda f: f.helper["sharing"].append("lead"),
}


@pytest.mark.parametrize("reason", HOLDS)
def test_other_gpu_work_leaves_the_plan_unused(gpu_op, reason):
    f, w, key = gpu_op
    HOLDS[reason](f)
    reply = w.run_experiment(key)
    assert reply["state"] == "busy" and reply["busy"] == [reason]
    assert reason in reply["detail"] and "try again" in reply["detail"]
    assert not f.posts


@pytest.mark.parametrize("part", ["running", "pending"])
def test_comfyui_work_leaves_the_plan_unused(gpu_op, monkeypatch, part):
    f, w, key = gpu_op
    queue = use_comfy(w, monkeypatch, Queue(**{part: ["someone"]}))
    assert w.run_experiment(key)["busy"] == [QUEUE]
    assert not f.posts
    getattr(queue, part).clear()
    assert finish(w, key)["state"] == "complete"


@pytest.mark.parametrize(
    "queue",
    [
        Queue(error=httpx.ConnectError("no route")),
        Queue(error=httpx.ReadTimeout("slow")),
        Queue(code=500),
        Queue(code=403),
        Queue(rows={}),
    ],
    ids=["unreachable", "timeout", "500", "403", "bad-reply"],
)
def test_a_configured_comfyui_that_does_not_answer_is_not_idle(
    gpu_op, monkeypatch, queue
):
    f, w, key = gpu_op
    use_comfy(w, monkeypatch, queue)
    reply = w.run_experiment(key)
    assert reply["busy"] == [SILENT] and "FIZGIG_COMFY_" in reply["detail"]
    assert not f.posts


def test_an_invalid_comfyui_address_is_not_idle(gpu_op, monkeypatch):
    f, w, key = gpu_op
    monkeypatch.setenv("FIZGIG_COMFY_URL", "http://10.0.0.1:8188")
    assert w.run_experiment(key)["busy"] == [SILENT]
    assert not f.posts


def test_a_stopped_comfyui_does_not_block(gpu_op, monkeypatch):
    f, w, key = gpu_op
    use_comfy(w, monkeypatch, Queue(error=refused()))
    assert finish(w, key)["state"] == "complete"


def test_a_stopped_comfyui_only_adds_a_warning(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    queue = use_comfy(w, monkeypatch, Queue())
    assert "warnings" not in w.profile_lora(ck, "quick", "token person")
    queue.error, queue.reads = refused(), 0
    p = w.profile_lora(ck, "quick", "token person")
    assert queue.reads == 1
    assert p["busy"] == [] and p["warnings"] == [STOPPED]
    assert "warnings" not in w.profile_lora(ck, "weights")
    queue.error = None  # started since: the plan stays valid
    assert finish(w, p["plan_id"])["state"] == "complete"


def test_a_closed_port_reads_as_not_running(monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("FIZGIG_COMFY_URL", f"http://127.0.0.1:{port}")
    with pytest.raises(NotRunning):
        ComfyClient().queue()


def test_idle_runs_and_needs_no_comfyui(gpu_op):
    f, w, key = gpu_op
    assert not gpu_busy.comfy_configured()
    assert finish(w, key)["state"] == "complete"
    assert "comfy" not in vars(w)  # no client was even made


def test_what_fizgig_frees_itself_does_not_block(gpu_op):
    # studio/load, profile/run and royale/render unload a loaded caption model, and each
    # replaces or stops Studio's own loaded model (server.py 56dfb585).
    f, w, key = gpu_op
    f.jobs["captions/status"] = "loaded"
    assert finish(w, key)["state"] == "complete"


def test_a_paused_run_does_not_block(gpu_op, monkeypatch):
    f, w, key = gpu_op
    real = w.api
    paused = dict(running=False, state="paused", web_queue=dict(items=[]))
    monkeypatch.setattr(
        w,
        "api",
        lambda route, *a, **k: paused if route == "run" else real(route, *a, **k),
    )
    assert finish(w, key)["state"] == "complete"


# -- the recheck in the worker


def test_work_that_appears_before_the_dispatch_keeps_the_plan(gpu_op, monkeypatch):
    f, w, key = gpu_op
    queue = use_comfy(w, monkeypatch, Queue())
    in_worker(w, monkeypatch, lambda: queue.running.append("someone"))
    r = finish(w, key)
    assert r["state"] == "busy" and r["busy"] == [QUEUE] and QUEUE in r["detail"]
    assert not f.posts and r["completed"] == 0
    again = until_free(w, key)
    assert again["busy"] == [QUEUE] and not f.posts
    queue.running.clear()
    r = finish(w, key)
    assert r["state"] == "complete" and "busy" not in r and "detail" not in r
    sent = len(f.posts)
    assert w.run_experiment(key) == r and len(f.posts) == sent


def until_free(w, key):
    """run_experiment once the worker has given its lock back."""
    for _ in range(3000):
        reply = w.run_experiment(key)
        if "Another MCP" not in reply.get("detail", ""):
            return reply
        time.sleep(0.01)
    pytest.fail("the worker kept the lock")


def test_work_that_appears_after_the_dispatch_uses_the_plan_up(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    queue = use_comfy(w, monkeypatch, Queue())
    f.hold = lambda path: path == "studio/load" and queue.running.append("someone")
    key = preview(w, ck)
    r = finish(w, key)
    assert r["state"] == "failed" and QUEUE in r["detail"]
    assert w.run_experiment(key) == r and [p for p, _ in f.posts] == ["studio/load"]


def test_a_caption_model_left_loaded_during_a_sweep_stops_it(lab):  # noqa: F811
    # studio/load unloads the caption model, studio/render does not (server.py 56dfb585).
    f, w, ck = lab
    f.jobs["captions/status"] = "loaded"

    def caption(path):
        if path == "studio/render":
            f.jobs["captions/status"] = "loaded"

    f.hold = caption
    r = finish(w, preview(w, ck))
    assert r["state"] == "partial" and r["completed"] == 1
    assert "ai captions" in r["detail"]
    assert [p for p, _ in f.posts] == ["studio/load", "studio/render"]


def test_a_lost_reply_is_never_sent_again(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    f.fault = "timeout"
    key = w.profile_lora(ck, "quick", "token person")["plan_id"]
    r = finish(w, key)
    f.busy = True
    assert r["state"] == "unknown" and w.run_experiment(key) == r
    assert len(f.posts) == 1


def test_a_busy_record_can_be_listed_and_survives_a_restart(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    key = preview(w, ck)
    in_worker(w, monkeypatch, lambda: setattr(f, "busy", True))
    exp = finish(w, key)["experiment_id"]
    rows = w.list_experiments(state="busy")["experiments"]
    assert [x["experiment_id"] for x in rows] == [exp] and rows[0]["state"] == "busy"


def test_parallel_submissions_after_a_busy_result_dispatch_once(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    key = w.profile_lora(ck, "quick", "token person")["plan_id"]
    in_worker(w, monkeypatch, lambda: setattr(f, "busy", True))
    assert finish(w, key)["state"] == "busy"
    f.busy = False
    with w.store.lock():
        pass
    threads = [threading.Thread(target=w.run_experiment, args=(key,)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert finish(w, key)["state"] == "complete"
    assert [p for p, _ in f.posts] == ["profile/run"]


# -- weights profiles use the CPU


def test_a_weights_profile_ignores_the_gpu(lab, monkeypatch):  # noqa: F811
    f, w, ck = lab
    use_comfy(w, monkeypatch, Queue(running=["someone"]))
    f.busy = True
    f.status.update(state="ready", rendering=True)
    key = w.profile_lora(ck, "weights")["plan_id"]
    f.status.update(shown=7)
    assert finish(w, key)["state"] == "complete"


def test_a_weights_profile_waits_for_the_profiler(lab):  # noqa: F811
    f, w, ck = lab
    plan = w.profile_lora(ck, "weights")
    f.profile = dict(state="running")
    assert w.run_experiment(plan["plan_id"])["busy"] == ["profile"]
    assert not f.posts


# -- SAM masks


@pytest.fixture
def ds(tmp_path, monkeypatch):
    f, w = make_dataset_lab(tmp_path, monkeypatch)
    f.sam = "/models/sam3.1.pt"
    return f, w


def sam(w, **options):
    return w.plan_masks("current", sam_include=["person"], **options)


SAM_HOLDS = {
    "studio model loaded": lambda f: f.status.update(state="ready"),
    "studio": lambda f: f.status.update(state="loading"),
    "profile": lambda f: setattr(f, "profile", dict(state="running")),
    "ai captions": lambda f: setattr(f, "caption_state", "running"),
    "lora extraction": lambda f: setattr(f, "extract", "running"),
    "helper previews": lambda f: f.helper["worker"].update(state="ready"),
    "helper training share": lambda f: f.helper["sharing"].append("lead"),
    QUEUE: lambda f: f.comfy_queue.append("someone"),
    SILENT: lambda f: setattr(f, "comfy_error", httpx.ReadTimeout("slow")),
    "training": lambda f: f.train_elsewhere(),
    "queued run": lambda f: f.run_state["web_queue"]["items"].append(dict(id="q")),
}


@pytest.mark.parametrize("reason", SAM_HOLDS)
def test_sam_is_refused_for_the_same_reasons_as_a_render(ds, reason):
    f, w = ds
    key = sam(w)["plan_id"]
    SAM_HOLDS[reason](f)
    # The caption job has its own refusal, shared with the CPU masks.
    text = "AI caption job" if reason == "ai captions" else f"needs the GPU.*{reason}"
    with pytest.raises(Problem, match=text):
        sam(w)
    reply = w.run_experiment(key)
    assert reply["state"] == "busy" and reply["busy"] == [reason]
    assert reply["detail"] and not writes(f)


@pytest.mark.parametrize("op", ["masks", "sam", "recaption", "prep"])
def test_a_dataset_in_use_at_submission_is_a_busy_reply(ds, op):
    f, w = ds
    make = dict(
        UNLOADS,
        sam=sam,
        recaption=lambda w: w.plan_recaption("current", [image_id("a.png")]),
        prep=lambda w: w.plan_image_prep("current", "Resize Only"),
    )
    key = make[op](w)["plan_id"]
    f.train_here()
    reply = w.run_experiment(key)
    assert reply["state"] == "busy" and reply["busy"] == ["run on this dataset"]
    assert "on this dataset" in reply["detail"] and not writes(f)
    f.run_state.update(running=False, state="idle", image_folder="")
    assert finish_dataset(w, key)["state"] == "complete"


def test_sam_is_refused_for_a_run_paused_elsewhere(ds):
    f, w = ds
    f.train_elsewhere()
    f.run_state.update(running=False, state="paused")
    with pytest.raises(Problem, match="paused run"):
        sam(w)


def test_a_loaded_caption_model_does_not_refuse_sam(ds):
    f, w = ds
    f.caption_state = "loaded"  # masks/make unloads it (server.py 56dfb585)
    assert finish_dataset(w, sam(w)["plan_id"])["state"] == "complete"


@pytest.mark.parametrize("op", ["sam", "recaption"])
def test_dataset_steps_go_ahead_without_a_running_comfyui(ds, op):
    f, w = ds
    f.comfy_running = False
    p = sam(w) if op == "sam" else w.plan_recaption("current", [image_id("a.png")])
    assert p["warnings"] == [STOPPED]
    f.comfy_running = True
    assert finish_dataset(w, p["plan_id"])["state"] == "complete"


def test_sam_without_a_configured_comfyui(ds, monkeypatch):
    f, w = ds
    clear_comfy(w, monkeypatch)
    assert finish_dataset(w, sam(w)["plan_id"])["state"] == "complete"


@pytest.mark.parametrize("reason", SAM_HOLDS)
def test_sam_refused_in_the_worker_keeps_the_plan(ds, reason):
    f, w = ds
    key = sam(w, overwrite=True)["plan_id"]
    f.on_worker_read = lambda: SAM_HOLDS[reason](f)
    r = finish_dataset(w, key)
    assert r["state"] == "busy" and r["busy"] == [reason]
    assert not writes(f) and "backup" not in r


def test_sam_rechecks_after_its_backup(ds, monkeypatch):
    f, w = ds
    key = sam(w, overwrite=True)["plan_id"]
    real = w.backup

    def backup(*args):
        real(*args)
        f.comfy_queue.append("someone")

    monkeypatch.setattr(w, "backup", backup)
    r = finish_dataset(w, key)
    assert r["state"] == "busy" and "backup" not in r and not writes(f)
    assert not list((w.store.root / "backups").iterdir())
    monkeypatch.setattr(w, "backup", real)
    f.comfy_queue.clear()
    with w.store.lock():
        pass
    r = finish_dataset(w, key)
    assert r["state"] == "complete" and r["backup"]["files"] == 4
    assert [p for p, _ in writes(f)] == ["masks/make"]


def test_a_run_on_the_same_dataset_keeps_a_sam_plan(ds):
    f, w = ds
    key = sam(w)["plan_id"]
    f.on_worker_read = f.train_here
    r = finish_dataset(w, key)
    assert r["state"] == "busy" and "on this dataset" in r["detail"]
    assert not writes(f)


# masks/make and look/scan end the caption worker, even mid-job (server.py 56dfb585).
UNLOADS = {
    "masks": lambda w: w.plan_masks("current", kind="person", overwrite=True),
    "look": lambda w: w.plan_dataset_screen(
        "current", "scan", baselines=[image_id(f"{s}.png") for s in "abc"]
    ),
}


@pytest.mark.parametrize("state", ["loading", "running", "translating"])
@pytest.mark.parametrize("op", UNLOADS)
def test_a_cpu_step_never_ends_a_caption_job(ds, op, state):
    f, w = ds
    key = UNLOADS[op](w)["plan_id"]
    f.on_worker_read = lambda: setattr(f, "caption_state", state)
    r = finish_dataset(w, key)
    assert r["state"] == "busy" and r["busy"] == ["ai captions"]
    with pytest.raises(Problem, match="AI caption job is busy"):
        UNLOADS[op](w)
    assert not writes(f)


@pytest.mark.parametrize("op", UNLOADS)
def test_a_loaded_caption_model_does_not_refuse_a_cpu_step(ds, op):
    f, w = ds
    f.caption_state = "loaded"
    assert finish_dataset(w, UNLOADS[op](w)["plan_id"])["state"] == "complete"


@pytest.mark.parametrize("op", UNLOADS)
def test_a_cpu_step_rechecks_captions_after_its_backup(ds, monkeypatch, op):
    f, w = ds
    if op == "look":
        (f.folder / "fizgig_look_scores.json").write_text("{}", encoding="utf-8")
    key = UNLOADS[op](w)["plan_id"]
    real = w.backup

    def backup(*args):
        real(*args)
        f.caption_state = "running"

    monkeypatch.setattr(w, "backup", backup)
    r = finish_dataset(w, key)
    assert r["state"] == "busy" and "backup" not in r and not writes(f)


def test_steps_that_leave_captions_alone_ignore_a_caption_job(ds):
    f, w = ds
    f.caption_state = "running"
    assert w.plan_image_prep("current", "Resize Only")["plan_id"]
    assert w.plan_dataset_screen("current", "scan", checks=["duplicates"])["plan_id"]


@pytest.mark.parametrize("reason", [r for r in SAM_HOLDS if r != "ai captions"])
def test_cpu_dataset_steps_ignore_the_gpu(ds, reason):
    f, w = ds
    SAM_HOLDS[reason](f)
    assert w.plan_masks("current", kind="person")["plan_id"]
    assert w.plan_image_prep("current", "Resize Only")["plan_id"]
    assert w.plan_dataset_screen("current", "scan", checks=["duplicates"])["plan_id"]


def test_recaption_without_a_configured_comfyui(ds, monkeypatch):
    f, w = ds
    clear_comfy(w, monkeypatch)
    assert w.plan_recaption("current", [image_id("a.png")])["plan_id"]


# -- "configured"


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("URL", "http://127.0.0.1:8188", True),
        ("PROFILES", "/p/profiles.json", True),
        ("LORAS", '["/c/loras"]', True),
        ("LORAS", "[]", False),
        ("URL", " ", False),
        ("PROFILES", "", False),
    ],
)
def test_comfyui_is_configured_by_any_of_its_settings(
    monkeypatch, name, value, expected
):
    assert not gpu_busy.comfy_configured()
    monkeypatch.setenv("FIZGIG_COMFY_" + name, value)
    assert gpu_busy.comfy_configured() is expected


# -- ComfyUI renders


def test_a_comfyui_render_refused_in_the_worker_keeps_the_plan(tmp_path, monkeypatch):
    f, comfy, w, _ = make_comfy_lab(tmp_path, monkeypatch)
    key = comfy_plan(w)["plan_id"]
    in_worker(w, monkeypatch, lambda: comfy.pending.append("someone"))
    r = finish_render(w, key)
    assert r["state"] == "busy" and r["busy"] == [QUEUE] and not comfy.prompts
    assert not comfy.frees
    comfy.pending.clear()
    with w.store.lock():
        pass
    assert finish_render(w, key)["state"] == "complete"


def test_a_comfyui_closed_before_the_submission_is_a_busy_reply(tmp_path, monkeypatch):
    f, comfy, w, _ = make_comfy_lab(tmp_path, monkeypatch)
    key = comfy_plan(w)["plan_id"]
    comfy.fault = "down"
    reply = w.run_experiment(key)
    assert reply["state"] == "busy" and reply["busy"] == [SILENT] and reply["detail"]
    with pytest.raises(Problem, match="No answer from ComfyUI"):
        comfy_plan(w)
    comfy.fault = ""
    assert finish_render(w, key)["state"] == "complete"


def test_a_comfyui_that_stops_before_the_first_render_keeps_the_plan(
    tmp_path, monkeypatch
):
    f, comfy, w, _ = make_comfy_lab(tmp_path, monkeypatch)
    key = comfy_plan(w)["plan_id"]
    in_worker(w, monkeypatch, lambda: setattr(comfy, "fault", "down"))
    r = finish_render(w, key)
    assert r["state"] == "busy" and r["busy"] == [SILENT] and not comfy.prompts


def test_the_check_only_reads(ds):
    f, w = ds
    f.train_here()
    f.posts.clear()
    studio, busy, warnings = w.gpu_use()
    assert warnings == [] and busy == ["training"] and studio["state"] == "idle"
    assert not f.posts
