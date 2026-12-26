"""plan_full_quality_test, its execution and get_full_quality_renders on a fake ComfyUI."""

import io
import json

import pytest
from comfy_fake import SIZE, edit_profiles, finish, make_lab
from PIL import Image

from fizgig_mcp.client import Problem
from fizgig_mcp.server import build
from fizgig_mcp.store import Store

LORAS = ["set/subjecta-000001.safetensors", "set/subjecta-000002.safetensors"]
PROMPTS = [
    dict(text="photo of subjecta", label="solo"),
    dict(text="photo of a person", label="no-trigger"),
]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda _: None)
    return make_lab(tmp_path, monkeypatch)


def plan(w, **changes):
    args = dict(profile="moss-full", loras=LORAS, prompts=PROMPTS, seeds=[11])
    return w.plan_full_quality_test(**{**args, **changes})


def statuses(r):
    return [x["status"] for x in r["results"]]


def posts(comfy):
    return [p for m, p in comfy.calls if m == "POST"]


# -- profiles


def test_list_profiles_reports_readiness_without_writing(lab):
    _, comfy, w, _ = lab
    r = w.list_render_profiles()
    assert r["comfyui"] == dict(reachable=True, version="0.49.0")
    moss = next(p for p in r["profiles"] if p["name"] == "moss-full")
    assert moss["ready"] is True and moss["problems"] == []
    assert (moss["width"], moss["seconds_per_render"]) == (SIZE, 40)
    assert moss["settings"]["KSampler#9.sampler_name"] == "er_sde"
    assert moss["settings"]["UNETLoader#1.unet_name"] == (
        "moss_image_base_bf16.safetensors"
    )
    assert not posts(comfy)


def test_list_profiles_works_while_comfyui_is_down(lab):
    _, comfy, w, _ = lab
    comfy.fault = "down"
    r = w.list_render_profiles()
    assert r["comfyui"] == dict(reachable=False, version=None)
    assert {p["ready"] for p in r["profiles"]} == {None}


def test_list_profiles_names_broken_and_unready_ones(lab, tmp_path):
    _, _, w, _ = lab

    def change(p):
        p["moss-full"]["graph"]["9"]["inputs"]["sampler_name"] = "nope"
        p["krea2-muse"]["slots"].pop("seed")

    edit_profiles(tmp_path, change)
    rows = {p["name"]: p for p in w.list_render_profiles()["profiles"]}
    assert rows["moss-full"]["ready"] is False
    assert "sampler_name" in rows["moss-full"]["problems"][0]
    assert rows["krea2-muse"]["ready"] is False


# -- planning


def test_plan_counts_renders_and_time_and_sends_nothing(lab):
    f, comfy, w, loras = lab
    p = plan(w, seeds=[11, 12], strength=0.9)
    assert p["renders"] == 8 and len(p["cases"]) == 8
    assert p["estimate"] == dict(
        seconds_per_render=40, minutes=5.3, basis="profile, model loading not included"
    )
    assert p["plan_id"].startswith("plan-") and p["enabled"] and p["busy"] == []
    assert p["strength"] == 0.9 and p["comfyui_version"] == "0.49.0"
    assert [x["epoch"] for x in p["loras"]] == [1, 2]
    assert p["cases"][0] == dict(
        render=1, lora="L1", prompt="P1", label="solo", seed=11
    )
    text = json.dumps(p)
    assert str(loras) not in text and "set/" not in text
    assert not posts(comfy) and not f.posts


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(profile="gone"), "Unknown render profile"),
        (dict(loras=["set/gone.safetensors"]), "not found"),
        (dict(loras=["../runs/subject-000001.safetensors"]), "relative"),
        (dict(loras=["/etc/x.safetensors"]), "relative"),
        (dict(loras=[LORAS[0], LORAS[0]]), "once"),
        (dict(prompts=[PROMPTS[0], PROMPTS[0]]), "once"),
        (dict(seeds=[1, 1]), "once"),
        (dict(seeds=list(range(1, 9)), prompts=[dict(text=f"p{i}") for i in range(16)]), "at most"),
    ],
)  # fmt: skip
def test_plan_refuses_bad_inputs(lab, changes, message):
    with pytest.raises(Problem, match=message):
        plan(lab[2], **changes)


def test_plan_refuses_a_profile_this_comfyui_cannot_run(lab, tmp_path):
    edit_profiles(
        tmp_path,
        lambda p: p["moss-full"]["graph"]["9"]["inputs"].update(sampler_name="nope"),
    )
    with pytest.raises(Problem, match="sampler_name"):
        plan(lab[2])


def test_plan_refuses_a_linked_lora(lab):
    _, _, w, loras = lab
    (loras / "set" / "link.safetensors").symlink_to(loras / LORAS[0])
    with pytest.raises(Problem, match="not found"):
        plan(w, loras=["set/link.safetensors"])


def test_plan_refuses_a_lora_comfyui_does_not_list(lab):
    from comfy_fake import node_infos

    _, comfy, w, _ = lab
    comfy.infos = node_infos([LORAS[0]])
    with pytest.raises(Problem, match="does not list"):
        plan(w)


def test_windows_style_names_are_sent_as_comfyui_lists_them(lab):
    from comfy_fake import node_infos

    _, comfy, w, _ = lab
    comfy.infos = node_infos([LORAS[0].replace("/", "\\")])
    r = finish(w, plan(w, loras=LORAS[:1], prompts=PROMPTS[:1])["plan_id"])
    assert r["state"] == "complete"
    sent = comfy.prompts[0]["prompt"]["4"]["inputs"]["lora_name"]
    assert sent == "set\\subjecta-000001.safetensors"


def test_a_checkpoint_handle_needs_a_copy_first(lab):
    _, _, w, _ = lab
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    with pytest.raises(Problem, match="plan_comfy_loras"):
        plan(w, loras=[ck])


# -- running


def test_a_run_queues_each_render_once_and_keeps_verified_images(lab):
    _, comfy, w, loras = lab
    p = plan(w, strength=0.9)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["completed"] == r["total"] == 4
    assert statuses(r) == ["complete"] * 4 and len(comfy.prompts) == 4
    ids = [x["prompt_id"] for x in r["results"]]
    assert len(set(ids)) == 4 and ids == [b["prompt_id"] for b in comfy.prompts]
    graph = comfy.prompts[1]["prompt"]
    assert graph["6"]["inputs"]["text"] == "photo of a person"
    assert graph["9"]["inputs"]["seed"] == 11
    assert graph["4"]["inputs"]["strength_model"] == 0.9
    assert graph["4"]["inputs"]["lora_name"] == LORAS[0]
    assert comfy.prompts[2]["prompt"]["4"]["inputs"]["lora_name"] == LORAS[1]
    assert w.store.damaged([x["sha256"] for x in r["results"]]) == 0
    assert comfy.frees == [dict(unload_models=True, free_memory=True)]
    assert r["models_freed"] is True
    text = json.dumps(r)
    assert str(loras) not in text and "set/" not in text and "filename" not in text
    assert w.run_experiment(p["plan_id"]) == r and len(comfy.prompts) == 4


def test_size_and_negative_can_be_set_per_plan(lab):
    _, comfy, w, _ = lab
    p = plan(w, loras=LORAS[:1], width=320, height=384, negative="haze")
    assert finish(w, p["plan_id"])["state"] == "complete"
    graph = comfy.prompts[0]["prompt"]
    assert graph["8"]["inputs"]["width"] == 320 and graph["7"]["inputs"]["text"] == (
        "haze"
    )


def test_execution_needs_the_comfy_grant(lab):
    _, comfy, w, _ = lab
    w.enabled = {"studio", "sweep"}
    p = plan(w)
    assert p["enabled"] is False
    with pytest.raises(Problem, match="FIZGIG_ENABLE"):
        w.run_experiment(p["plan_id"])
    assert not posts(comfy)


def worker(state):
    return lambda f, c: f.helper["worker"].update(state=state)


def queue_a_run(f, c):
    f.run_state["web_queue"]["items"].append(dict(id="q"))


BUSY = {
    "running": (
        lambda f, c: f.run_state.update(running=True, state="running"),
        ["training"],
    ),
    "starting": (
        lambda f, c: f.run_state.update(state="starting"),
        ["training starting"],
    ),
    "unknown-state": (
        lambda f, c: f.run_state.update(state="new-state"),
        ["unknown training state"],
    ),
    # Pausing: the state may change before the process has ended.
    "pausing": (
        lambda f, c: f.run_state.update(running=True, state="paused"),
        ["training"],
    ),
    "queued": (queue_a_run, ["queued run"]),
    "comfy-running": (lambda f, c: c.running.append("x"), ["comfyui queue"]),
    "comfy-pending": (lambda f, c: c.pending.append("x"), ["comfyui queue"]),
    "sam-masks": (
        lambda f, c: f.jobs.update({"prep/status": "running"}),
        ["image prep"],
    ),
    "look-filter": (
        lambda f, c: f.jobs.update({"look/status": "running"}),
        ["look filter"],
    ),
    "captioning": (
        lambda f, c: f.jobs.update({"captions/status": "running"}),
        ["ai captions"],
    ),
    "caption-model-loaded": (
        lambda f, c: f.jobs.update({"captions/status": "loaded"}),
        ["ai captions"],
    ),
    "studio-loaded": (
        lambda f, c: f.status.update(state="ready"),
        ["studio model loaded"],
    ),
    "studio-loading": (lambda f, c: f.status.update(state="loading"), ["studio"]),
    "studio-rendering": (
        lambda f, c: f.status.update(state="ready", rendering=True),
        ["studio", "studio model loaded"],
    ),
    "extracting": (
        lambda f, c: f.jobs.update({"extract/status": "running"}),
        ["lora extraction"],
    ),
    "helper-loading": (worker("loading"), ["helper previews"]),
    "helper-idle-but-loaded": (worker("ready"), ["helper previews"]),
    "helper-rendering": (worker("rendering"), ["helper previews"]),
    "helper-sharing": (
        lambda f, c: f.helper["sharing"].append("lead"),
        ["helper training share"],
    ),
}


@pytest.mark.parametrize(("change", "reasons"), BUSY.values(), ids=BUSY)
def test_a_busy_gpu_leaves_the_plan_unused(lab, change, reasons):
    f, comfy, w, _ = lab
    p = plan(w)
    change(f, comfy)
    reply = w.run_experiment(p["plan_id"])
    assert reply["state"] == "busy" and reply["busy"] == reasons
    assert not posts(comfy)
    assert plan(w)["busy"] == reasons


@pytest.mark.parametrize("state", ["done", "failed", "stopped"])
def test_a_finished_extraction_does_not_block(lab, state):
    f, _, w, _ = lab
    f.jobs["extract/status"] = state
    assert plan(w)["busy"] == []


@pytest.mark.parametrize("state", ["", "stopped", "failed"])
def test_an_ended_helper_worker_does_not_block(lab, state):
    f, _, w, _ = lab
    f.helper["worker"]["state"] = state
    assert plan(w)["busy"] == []


def test_a_paused_run_warns_and_does_not_block(lab):
    f, _, w, _ = lab
    assert "warnings" not in plan(w)
    f.run_state.update(state="paused")
    p = plan(w)
    assert p["busy"] == []
    assert p["warnings"] == [
        "A paused run is waiting in Fizgig; resuming it while renders run would share "
        "the GPU."
    ]
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["plan"]["warnings"] == p["warnings"]


@pytest.mark.parametrize(("before", "after"), [("idle", "paused"), ("paused", "idle")])
def test_pausing_or_clearing_a_run_keeps_the_plan_valid(lab, before, after):
    f, _, w, _ = lab
    f.run_state.update(state=before)
    p = plan(w)
    f.run_state.update(state=after)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete"
    assert ("warnings" in r["plan"]) is (after == "paused")


def test_a_plan_reads_the_run_once(lab):
    f, _, w, _ = lab
    plan(w)
    assert f.calls.count(("GET", "run")) == 1


def test_a_paused_run_with_a_queue_still_blocks(lab):
    f, comfy, w, _ = lab
    f.run_state.update(state="paused")
    queue_a_run(f, comfy)
    p = plan(w)
    assert p["busy"] == ["queued run"] and p["warnings"]


def test_resuming_a_paused_run_stops_before_the_next_render(lab):
    f, comfy, w, _ = lab
    f.run_state.update(state="paused")
    comfy.after_prompt = lambda n: f.run_state.update(running=True, state="running")
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "partial" and len(comfy.prompts) == 1
    assert "busy with training." in r["detail"]


@pytest.mark.parametrize("what", ["lora", "profile"])
def test_a_change_after_the_preview_stops_the_run(lab, tmp_path, what):
    _, comfy, w, loras = lab
    p = plan(w)
    if what == "lora":
        (loras / LORAS[0]).write_bytes(b"retrained")
    else:
        edit_profiles(
            tmp_path,
            lambda x: x["moss-full"]["graph"]["9"]["inputs"].update(steps=8),
        )
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(p["plan_id"])
    assert not posts(comfy)


def test_a_lost_prompt_is_unknown_and_never_sent_again(lab):
    _, comfy, w, _ = lab
    comfy.fault = "lost"
    p = plan(w)
    r = finish(w, p["plan_id"])
    assert r["state"] == "unknown" and len(comfy.prompts) == 1
    assert statuses(r) == ["unknown"] + ["not_sent"] * 3
    assert r["results"][0]["prompt_id"] == comfy.prompts[0]["prompt_id"]
    assert w.run_experiment(p["plan_id"]) == r and len(comfy.prompts) == 1
    assert len(comfy.frees) == 1


@pytest.mark.parametrize("fault", ["lost", "other_id", "vanish"])
def test_losing_a_later_render_keeps_the_verified_ones(lab, fault):
    _, comfy, w, _ = lab
    comfy.fault, comfy.fault_at = fault, 3
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "partial" and r["completed"] == 2
    assert statuses(r) == ["complete", "complete", "unknown", "not_sent"]
    assert w.store.damaged([x["sha256"] for x in r["results"][:2]]) == 0
    assert len(comfy.prompts) == 3


def test_a_rejected_graph_stops_the_run(lab):
    _, comfy, w, _ = lab
    comfy.fault = "rejected"
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "failed" and len(comfy.prompts) == 1
    assert "prompt_outputs_failed_validation" in r["detail"]
    assert "/x/y" not in json.dumps(r)


def test_one_failed_node_does_not_stop_the_others(lab):
    _, comfy, w, _ = lab
    comfy.fault, comfy.fault_at = "error_once", 2
    r = finish(w, plan(w)["plan_id"])
    assert statuses(r) == ["complete", "failed", "complete", "complete"]
    assert r["state"] == "partial" and r["completed"] == 3
    assert "KSampler" in r["results"][1]["detail"]
    assert "secret" not in json.dumps(r)


def test_repeated_failures_stop_the_run(lab):
    _, comfy, w, _ = lab
    comfy.fault = "error"
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "failed" and len(comfy.prompts) == 2
    assert statuses(r) == ["failed", "failed", "not_sent", "not_sent"]


def test_an_interrupt_in_comfyui_stops_the_run(lab):
    _, comfy, w, _ = lab
    comfy.fault, comfy.fault_at = "interrupted", 2
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "partial" and len(comfy.prompts) == 2
    assert statuses(r) == ["complete", "failed", "not_sent", "not_sent"]
    assert "interrupted" in r["detail"]


@pytest.mark.parametrize("fault", ["two_images", "bad_image"])
def test_an_unusable_image_is_not_kept(lab, fault):
    _, comfy, w, _ = lab
    comfy.fault = fault
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "failed" and not list(w.store.root.glob("*.png"))


def test_an_image_of_another_size_is_not_kept(lab):
    _, comfy, w, _ = lab
    comfy.render_size = (64, 64)
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "failed" and "size" in r["results"][0]["detail"]


def test_a_slow_status_read_is_repeated_without_a_second_post(lab):
    _, comfy, w, _ = lab
    p = plan(w)
    comfy.fault = "flaky_history"
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and len(comfy.prompts) == 4


@pytest.mark.parametrize("what", ["foreign", "training"])
def test_work_that_appears_mid_run_stops_it_untouched(lab, what):
    f, comfy, w, _ = lab

    def appear(n):
        if n == 2 and what == "foreign":
            comfy.pending.append("someone")
        elif n == 2:
            f.run_state.update(running=True, state="running")

    comfy.after_prompt = appear
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "partial" and r["completed"] == 2
    assert statuses(r)[2:] == ["not_sent", "not_sent"]
    # Nothing but renders and /free: no job is ever cancelled or deleted.
    assert set(posts(comfy)) == {"/prompt", "/free"}


def test_a_lora_replaced_mid_run_stops_it(lab):
    _, comfy, w, loras = lab
    comfy.after_prompt = lambda n: n == 2 and (loras / LORAS[1]).write_bytes(b"new")
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "partial" and len(comfy.prompts) == 2
    assert "changed" in r["detail"]


def test_failing_to_free_models_is_reported_only(lab):
    _, comfy, w, _ = lab
    comfy.fault = "free"
    r = finish(w, plan(w)["plan_id"])
    assert r["state"] == "complete" and r["models_freed"] is False


def test_a_restart_marks_the_run_unknown(lab):
    _, _, w, _ = lab
    r = finish(w, plan(w)["plan_id"])
    w.store.put(r["experiment_id"], dict(r, state="running"))
    again = Store(w.client.url).get("exp", r["experiment_id"])
    assert again["state"] == "unknown" and again["results"] == r["results"]


def test_a_bad_comfy_url_only_breaks_the_comfy_tools(lab, monkeypatch):
    _, _, w, _ = lab
    del w.comfy
    monkeypatch.setenv("FIZGIG_COMFY_URL", "http://10.0.0.1:8188")
    assert w.list_runs()["runs"]
    with pytest.raises(Problem, match="FIZGIG_COMFY_URL"):
        plan(w)


# -- reading results


def test_renders_carry_pictures_only_on_request(lab):
    _, _, w, _ = lab
    exp = finish(w, plan(w)["plan_id"])["experiment_id"]
    data, images = w.get_full_quality_renders(exp)
    assert len(data["results"]) == 4 and images == []
    data, images = w.get_full_quality_renders(exp, renders=[3, 1], previews=True)
    assert [x["render"] for x in data["results"]] == [3, 1] and len(images) == 2
    assert Image.open(io.BytesIO(images[0])).size == (SIZE, SIZE)
    assert data["image_labels"] == ["Render 3", "Render 1"]
    with pytest.raises(Problem, match="render"):
        w.get_full_quality_renders(exp, renders=[9])
    with pytest.raises(Problem, match="at most 4"):
        w.get_full_quality_renders(exp, renders=[1, 2, 3, 4, 1], previews=True)


def test_unfinished_renders_have_no_picture(lab):
    _, comfy, w, _ = lab
    comfy.fault, comfy.fault_at = "lost", 2
    exp = finish(w, plan(w)["plan_id"])["experiment_id"]
    data, images = w.get_full_quality_renders(exp, previews=True)
    assert data["image_labels"] == ["Render 1"] and len(images) == 1


def test_renders_belong_to_a_full_quality_test(lab):
    _, _, w, _ = lab
    w.store.put("exp-" + "a" * 32, dict(plan=dict(operation="studio"), state="x"))
    with pytest.raises(Problem, match="full-quality"):
        w.get_full_quality_renders("exp-" + "a" * 32)


def test_history_lists_the_test(lab):
    _, _, w, _ = lab
    exp = finish(w, plan(w)["plan_id"])["experiment_id"]
    row = w.list_experiments(operation="full_quality")["experiments"][0]
    assert row["experiment_id"] == exp and row["renders_planned"] == 4
    assert row["progress"] == dict(unit="renders", completed=4, planned=4)


def test_the_server_labels_every_picture(lab):
    import asyncio

    from mcp import types

    _, _, w, _ = lab
    exp = finish(w, plan(w)["plan_id"])["experiment_id"]
    server = build(w)

    def call(name, arguments):
        request = types.CallToolRequest(
            method="tools/call",
            params=types.CallToolRequestParams(name=name, arguments=arguments),
        )
        handler = server.request_handlers[types.CallToolRequest]
        return asyncio.run(handler(request)).root

    r = call("get_full_quality_renders", dict(experiment_id=exp, previews=True))
    assert not r.isError
    assert [c.type for c in r.content].count("image") == 4
    assert [c.text for c in r.content[1::2]] == [f"Render {i}" for i in range(1, 5)]
    # The server hands nested prompts over as plain dicts.
    r = call(
        "plan_full_quality_test",
        dict(profile="moss-full", loras=LORAS, prompts=PROMPTS, seeds=[5]),
    )
    assert not r.isError, r.content
