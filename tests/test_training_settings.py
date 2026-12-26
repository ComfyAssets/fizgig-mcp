"""Preview and write Fizgig's training form (synthetic; never starts training)."""

import asyncio
import copy
import json

import httpx
import pytest
from settings_fake import FORBIDDEN, MODES, PRIVATE_PROMPT, TrainingForm, row
from waiting import settled

from fizgig_mcp import dashboard, training_settings
from fizgig_mcp.advisor import observe
from fizgig_mcp.client import Client, Problem, Uncertain
from fizgig_mcp.runner import Workbench
from fizgig_mcp.server import build
from fizgig_mcp.store import Store

# Turn the regularisation dataset off and DOP on, with a class: the motivating change.
SWITCH = {
    "FAMILY_REG_ON": False,
    "FAMILY_PEOPLE_MODE": MODES[1],
    "FAMILY_DOP_CLASS": "woman",
}


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", "settings")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", json.dumps({"local": str(tmp_path)}))
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    monkeypatch.setattr(training_settings, "READBACK_DELAY", 0)
    (tmp_path / "dataset").mkdir()
    f = TrainingForm(tmp_path)
    c = Client(httpx.MockTransport(f))
    return f, Workbench(c, Store(c.url))


def finish(w, key):
    return settled(w, w.run_experiment(key)["experiment_id"])


def rows(plan, group):
    return {x["key"]: (x["before"], x["after"]) for x in plan["changes"][group]}


def assert_private(f, value):
    text = json.dumps(value)
    assert str(f.root) not in text and PRIVATE_PROMPT not in text
    assert "zwxem" not in text and "private captions" not in text


def test_preview_separates_changes_and_never_writes(desk):
    f, w = desk
    before = copy.deepcopy(f.state)
    plan = w.plan_training_settings(SWITCH)
    assert rows(plan, "requested") == {
        "FAMILY_REG_ON": (True, False),
        "FAMILY_PEOPLE_MODE": (MODES[0], MODES[1]),
        "FAMILY_DOP_CLASS": ("empty", "woman"),
    }
    assert rows(plan, "linked") == {"FAMILY_DOP": (False, True)}
    assert plan["changes"]["forced"] == []
    run = plan["will_run"]
    assert run["source"] == "trainer command"
    assert run["dop"] and run["dop_class"] == "a woman"
    assert not run["regularisation"] and run["batch"] == 1
    assert plan["plan_id"] and plan["enabled"] and not plan["blocked"]
    assert "Start" in " ".join(plan["next_steps"])
    assert f.state == before and not f.writes
    assert {p for p, _ in f.posts} == {"form/state", "plan"}
    assert_private(f, plan)


def test_write_replaces_only_this_models_map(desk):
    f, w = desk
    before = copy.deepcopy(f.state)
    r = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    assert r["state"] == "complete" and r["completed"] == r["total"] == 1
    assert len(f.writes) == 1 and set(f.writes[0]) == {"model_values"}
    saved = f.saved
    assert saved["FAMILY_DOP"] is True and saved["FAMILY_REG_ON"] is False
    assert saved["FAMILY_DOP_CLASS"] == "woman"
    # Unknown, internal and path values survive; defaults are filled as the page does.
    for key in ("FUTURE_SETTING", "__SAMPLE_LIVE", "LORA_OUTPUT_DIR", "FAMILY_REG_DIR"):
        assert saved[key] == before["values"]["test"][key]
    assert saved["MAX_TRAIN_EPOCHS"] == "12" and saved["SAVE_UNTIL_EPOCH"] == "10"
    assert "_when_read" not in saved and "_subject1_folder" not in saved
    f.state["values"].pop("test"), before["values"].pop("test")
    assert f.state == before
    assert "reload" in r["detail"].lower()
    assert_private(f, r)


def test_one_submission_per_plan(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    r = finish(w, key)
    assert w.run_experiment(key) == r and len(f.writes) == 1


def test_grant_and_expiry(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    w.enabled.clear()
    assert w.plan_training_settings(SWITCH)["enabled"] is False
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(key)
    w.enabled.add("settings")
    entry = w.store.get("plan", key)
    w.store.put(key, dict(entry, expires=0))
    with pytest.raises(Problem, match="expired"):
        w.run_experiment(key)
    assert not f.writes


@pytest.mark.parametrize(
    "edit",
    [
        lambda f: f.saved.update(MAX_TRAIN_EPOCHS="13"),
        lambda f: f.saved.update(FUTURE_SETTING="edited"),
        lambda f: f.saved.update(__SAMPLE_LIVE=False),
        lambda f: f.state.update(image_folder=str(f.root / "elsewhere")),
        lambda f: f.state.update(family="second"),
        lambda f: f.saved.update(MAX_TRAIN_EPOCHS="12"),
        lambda f: f.schema["sections"][1]["rows"][1].update(hint="reworded"),
    ],
    ids=["setting", "unknown", "internal", "folder", "model", "default", "schema"],
)
def test_any_change_after_review_refuses(desk, edit):
    f, w = desk
    key = w.plan_training_settings({"LEARNING_RATE": "2e-4", "FAMILY_REG_ON": False})
    edit(f)
    with pytest.raises(Problem):
        w.run_experiment(key["plan_id"])
    assert not f.writes


def test_change_just_before_the_write_refuses(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    reads = f.state_reads

    def edit(count):
        # reads + 1 is the re-run preview; reads + 2 is the last look before the write.
        if count == reads + 2:
            f.saved["MAX_TRAIN_EPOCHS"] = "99"

    f.on_state_read = edit
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was written" in r["detail"]
    assert not f.writes and f.saved["MAX_TRAIN_EPOCHS"] == "99"


ACTIVE = [
    dict(running=True, state="running"),
    dict(running=False, state="starting"),
    dict(running=False, state="running"),
    dict(running=False, state="paused"),
    dict(running=False, state="something new"),
    dict(running=False, state="stopped", startup=dict(id="run01", lora="private")),
]


@pytest.mark.parametrize("state", ACTIVE)
def test_active_training_refuses_preview_and_write(desk, state):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    idle = f.run_state
    f.run_state = dict(dict(startup=None), **state)
    with pytest.raises(Problem, match="Fizgig"):
        w.plan_training_settings(SWITCH)
    with pytest.raises(Problem, match="Fizgig"):
        w.run_experiment(key)
    assert not f.writes
    f.run_state = idle
    assert finish(w, key)["state"] == "complete"


def test_training_that_starts_before_the_write_refuses(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    reads = f.state_reads
    f.on_state_read = lambda n: (
        f.run_state.update(state="starting") if n == reads + 1 else None
    )
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was written" in r["detail"]
    assert not f.writes


def test_regularisation_with_dop_blocks_unless_both_are_explicit(desk):
    f, w = desk
    change = {"FAMILY_PEOPLE_MODE": MODES[1], "FAMILY_DOP_CLASS": "woman"}
    plan = w.plan_training_settings(change)
    assert plan["plan_id"] is None and "FAMILY_REG_ON" in plan["blocked"][0]
    explicit = w.plan_training_settings({**change, "FAMILY_REG_ON": True})
    assert explicit["plan_id"] and not explicit["blocked"]
    assert explicit["will_run"]["dop"] is False
    assert any("will not run" in x for x in explicit["warnings"])


def test_saved_conflict_blocks_an_unrelated_change(desk):
    f, w = desk
    f.saved.update(FAMILY_DOP=True, FAMILY_PEOPLE_MODE=MODES[1])
    plan = w.plan_training_settings({"LEARNING_RATE": "2e-4"})
    assert plan["blocked"] and plan["plan_id"] is None


def test_isolation_with_regularisation_blocks(desk):
    f, w = desk
    plan = w.plan_training_settings(
        {"FAMILY_SUBJECTS": "2 subjects", "FAMILY_PEOPLE_MODE": MODES[2]}
    )
    assert plan["blocked"] and plan["plan_id"] is None


def test_empty_dop_class_blocks_unless_explicit(desk):
    f, w = desk
    change = {"FAMILY_REG_ON": False, "FAMILY_PEOPLE_MODE": MODES[1]}
    plan = w.plan_training_settings(change)
    assert plan["plan_id"] is None and "FAMILY_DOP_CLASS" in plan["blocked"][0]
    allowed = w.plan_training_settings({**change, "FAMILY_DOP_CLASS": ""})
    assert allowed["plan_id"] and any("class" in x for x in allowed["warnings"])
    second = w.plan_training_settings({**SWITCH, "FAMILY_SUBJECTS": "2 subjects"})
    assert second["plan_id"] is None
    assert "FAMILY_DOP_CLASS2" in second["blocked"][0]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"LEARNING_RTE": "1e-4"}, "LEARNING_RATE"),
        ({"FAMILY_DOP": True}, "FAMILY_PEOPLE_MODE"),
        ({"FAMILY_REG_DIR": "/secret/place"}, "Fizgig"),
        ({"LORA_OUTPUT_DIR": "/secret/place"}, "Fizgig"),
        ({"CONTEXT_LORA_PATH": "/secret/place"}, "Fizgig"),
        ({"RESUME_TRAINING": ""}, "Fizgig"),
        ({"CAPTION_TRIGGER_WORD": "secret"}, "Fizgig"),
        ({"__SAMPLE_LIVE": False}, "Fizgig"),
        ({"FAMILY_KIND": "Slider"}, "Fizgig"),
        ({"_when_read": "x"}, "Fizgig"),
        ({"FAMILY_REG_ON": "false"}, "true or false"),
        ({"FAMILY_REG_ON": 0}, "true or false"),
        ({"LEARNING_RATE": True}, "text or a number"),
        ({"LEARNING_RATE": "secret"}, "number"),
        ({"LEARNING_RATE": float("nan")}, "number"),
        ({"OPTIMIZER_TYPE": "secret"}, "adamw8bit"),
        ({"FAMILY_PEOPLE_MODE": "secret"}, "Isolation"),
        ({"LORA_NAME": "../secret"}, "name"),
        ({"LORA_NAME": "two\nlines"}, "one line"),
    ],
)
def test_invalid_changes_are_refused_without_echo(desk, changes, message):
    f, w = desk
    with pytest.raises(Problem, match=message) as e:
        w.plan_training_settings(changes)
    assert "secret" not in str(e.value) and not f.posts


def test_numbers_are_stored_as_the_page_stores_them(desk):
    f, w = desk
    plan = w.plan_training_settings(
        {
            "FAMILY_REG_ON": False,
            "LEARNING_RATE": 0.0002,
            "MAX_TRAIN_EPOCHS": 16,
            "ADAPTIVE_LR_MIN": 0.00005,
            "SAVE_LATER": True,
        }
    )
    finish(w, plan["plan_id"])
    assert f.saved["LEARNING_RATE"] == "0.0002" and f.saved["MAX_TRAIN_EPOCHS"] == "16"
    assert f.saved["ADAPTIVE_LR_MIN"] == "5e-5" and f.saved["SAVE_LATER"] is True


def test_equal_values_are_not_changes(desk):
    f, w = desk
    result = w.plan_training_settings({"LEARNING_RATE": 0.0004, "FAMILY_REG_ON": True})
    assert result["state"] == "no_changes" and result["plan_id"] is None


def test_empty_request_lists_the_fields(desk):
    f, w = desk
    result = w.plan_training_settings({})
    fields = {x["key"]: x for x in result["fields"]}
    assert result["plan_id"] is None
    assert fields["FAMILY_PEOPLE_MODE"]["choices"] == list(MODES)
    assert fields["SAMPLE_PROMPT"]["value"]["length"] == len(PRIVATE_PROMPT)
    assert "FAMILY_REG_DIR" not in fields and "FAMILY_KIND" not in fields
    protected = {x["key"]: x["state"] for x in result["protected"]}
    assert protected["FAMILY_REG_DIR"] == "set"
    assert protected["CONTEXT_LORA_PATH"] == "empty"
    assert_private(f, result)


def test_form_rules_are_applied_and_labelled(desk):
    f, w = desk
    plan = w.plan_training_settings(
        {"FAMILY_REG_ON": False, "OPTIMIZER_TYPE": "prodigy"}
    )
    assert rows(plan, "forced") == {
        "LEARNING_RATE": ("4e-4", "1.0"),
        "OPTIMIZER_ARGS": ("empty", "d_coef=1.0"),
    }


def test_a_request_the_form_overrides_is_refused(desk):
    f, w = desk
    with pytest.raises(Problem, match="ADAPTIVE_LR"):
        w.plan_training_settings({"OPTIMIZER_TYPE": "prodigy", "ADAPTIVE_LR": True})
    # Isolation needs two subjects: upstream would quietly turn it into DOP.
    with pytest.raises(Problem, match="FAMILY_PEOPLE_MODE"):
        w.plan_training_settings(
            {"FAMILY_REG_ON": False, "FAMILY_PEOPLE_MODE": MODES[2]}
        )


def test_unstable_form_rules_are_refused(desk):
    f, w = desk
    flip = iter(range(100))
    real = f.form_state
    f.form_state = lambda body: dict(
        real(body), force={"MAX_TRAIN_EPOCHS": str(next(flip))}
    )
    with pytest.raises(Problem, match="settle"):
        w.plan_training_settings({"FAMILY_REG_ON": False})


def test_leaving_prodigy_needs_a_learning_rate(desk):
    f, w = desk
    f.saved.update(
        FAMILY_REG_ON=False,
        OPTIMIZER_TYPE="prodigy",
        LEARNING_RATE="1.0",
        OPTIMIZER_ARGS="typed by hand",
    )
    with pytest.raises(Problem, match="LEARNING_RATE"):
        w.plan_training_settings({"OPTIMIZER_TYPE": "adamw8bit"})
    plan = w.plan_training_settings(
        {"OPTIMIZER_TYPE": "adamw8bit", "LEARNING_RATE": "4e-4"}
    )
    assert rows(plan, "linked") == {"OPTIMIZER_ARGS": ("typed by hand", "empty")}


def test_safe_copy_protects_form_state_but_the_real_values_are_planned(desk):
    f, w = desk
    f.saved.update(FAMILY_PREVIEW_LOOK=True, BATCH_SIZE="4", FAMILY_REG_ON=False)
    plan = w.plan_training_settings({"MAX_TRAIN_EPOCHS": 5})
    sent = next(b["values"] for p, b in f.posts if p == "plan")
    assert sent["BATCH_SIZE"] == "4" and sent["FAMILY_PREVIEW_LOOK"] is True
    assert plan["will_run"]["batch"] == 4
    finish(w, plan["plan_id"])
    assert f.saved["BATCH_SIZE"] == "4" and f.saved["FAMILY_PREVIEW_LOOK"] is True


def test_warnings_for_silently_replaced_values(desk):
    f, w = desk
    f.folder_trigger = "other,"
    f.saved.update(FAMILY_DOP_TRIGGER="zwxem", RESUME_TRAINING=str(f.root))
    plan = w.plan_training_settings(
        {
            **SWITCH,
            "BATCH_SIZE": "4",
            "ADAPTIVE_LR": True,
            "LEARNING_RATE": "1e-4",
            "FACE_BOOST": True,
            "OPTIMIZER_TYPE": "automagic3",
        }
    )
    text = "\n".join(plan["warnings"])
    for expected in (
        "Batch",
        "trigger word saved for the training folder",
        "hidden",
        "Learning Rate",
        "Face",
        "adamw",
        "Resume",
    ):
        assert expected in text, expected
    assert plan["will_run"]["batch"] == 1
    assert_private(f, plan)


def test_unrecognised_precision_warns(desk):
    f, w = desk
    f.saved.update(FAMILY_PRECISION="old label", FAMILY_REG_ON=False)
    plan = w.plan_training_settings({"MAX_TRAIN_EPOCHS": 5})
    assert any("recision" in x and "Auto" in x for x in plan["warnings"])


def test_launch_problems_do_not_block_and_hide_private_text(desk):
    f, w = desk
    f.problems = [
        f"Image folder not found: {f.dataset}/My Photos (1)",
        "IMG private 01.jpg is too small",
        "2 captions (IMG_1.txt, IMG_2.txt) don't contain the trigger word 'zwxem'",
        "LoRA name is already used",
        "Sub-folder private-reg has no captions",
        r"Missing C:\Users\person\model",
    ]
    plan = w.plan_training_settings(SWITCH)
    text = "\n".join(plan["launch_problems"])
    assert plan["plan_id"] and len(plan["launch_problems"]) == 6
    assert "LoRA name is already used" in text and "Image folder not found" in text
    for hidden in ("private-reg", "Photos", "IMG", "zwxem", "person", str(f.root)):
        assert hidden not in text
    assert plan["will_run"]["source"] == "form rules" and plan["will_run"]["dop"]


def test_detail_crops_folder_is_never_created_by_a_preview(desk):
    # Upstream /api/plan makes an empty crops folder in the dataset when this switch is on.
    f, w = desk
    (f.root / "dataset" / "fizgig_detail_crops.json").write_text(
        '{"on": true}', encoding="utf-8"
    )
    plan = w.plan_training_settings(SWITCH)
    assert "plan" not in {p for p, _ in f.posts}
    assert plan["will_run"]["source"] == "form rules"
    assert any("Detail crops" in x for x in plan["warnings"]) and plan["plan_id"]


def test_only_a_standard_lora_with_a_saved_form_and_folder(desk):
    f, w = desk
    f.saved["FAMILY_KIND"] = "Slider"
    with pytest.raises(Problem, match="Standard LoRA"):
        w.plan_training_settings(SWITCH)
    f.saved["FAMILY_KIND"] = "Standard LoRA"
    f.state["image_folder"] = ""
    with pytest.raises(Problem, match="training folder"):
        w.plan_training_settings(SWITCH)
    f.state["image_folder"] = f.dataset
    del f.state["values"]["test"]
    with pytest.raises(Problem, match="saved"):
        w.plan_training_settings(SWITCH)
    assert not f.posts


def test_base_preset_keeps_name_and_paths(desk):
    f, w = desk
    f.upstream_presets["Fast"]["FAMILY_REG_DIR"] = "/other/private"
    plan = w.plan_training_settings(
        {"FAMILY_REG_ON": False}, base="preset", preset="Fast"
    )
    assert rows(plan, "from_base") == {"LEARNING_RATE": ("4e-4", 0.001)}
    old = dict(f.saved)
    finish(w, plan["plan_id"])
    assert f.saved["LORA_NAME"] == "subject"
    assert f.saved["FAMILY_REG_DIR"] == old["FAMILY_REG_DIR"]
    with pytest.raises(Problem, match="preset"):
        w.plan_training_settings({}, base="preset", preset="Missing")


def test_base_run_compares_without_a_plan_then_plans(desk):
    f, w = desk
    run = w.list_runs()["runs"][0]["run"]
    f.saved["FAMILY_REG_ON"] = False
    compared = w.plan_training_settings({}, base="run", run=run)
    assert compared["plan_id"] is None and compared["state"] == "comparison"
    assert rows(compared, "from_base")["MAX_TRAIN_EPOCHS"] == ("12", "20")
    plan = w.plan_training_settings({"MAX_TRAIN_EPOCHS": 18}, base="run", run=run)
    old = dict(f.saved)
    finish(w, plan["plan_id"])
    assert f.saved["MAX_TRAIN_EPOCHS"] == "18" and f.saved["LEARNING_RATE"] == "2e-4"
    assert f.saved["LORA_NAME"] == "subject"
    assert f.saved["LORA_OUTPUT_DIR"] == old["LORA_OUTPUT_DIR"]
    assert f.saved["RESUME_TRAINING"] == "" and "__opt_args" not in f.saved
    f.run_folder = str(f.root / "elsewhere")
    with pytest.raises(Problem, match="training folder"):
        w.plan_training_settings({}, base="run", run=run)


@pytest.mark.parametrize(
    "args",
    [
        dict(base="run"),
        dict(base="preset"),
        dict(base="undo"),
        dict(base="current", preset="Fast"),
        dict(base="preset", preset="Fast", run="run-" + "0" * 24),
    ],
)
def test_base_arguments_must_match(desk, args):
    f, w = desk
    with pytest.raises(Problem, match="base"):
        w.plan_training_settings(SWITCH, **args)


def test_undo_is_a_new_plan(desk):
    f, w = desk
    before = copy.deepcopy(f.saved)
    done = finish(
        w, w.plan_training_settings({**SWITCH, "LORA_NAME": "renamed"})["plan_id"]
    )
    assert len(f.writes) == 1
    undo = w.plan_training_settings({}, base="undo", experiment=done["experiment_id"])
    assert undo["plan_id"] and len(f.writes) == 1
    assert finish(w, undo["plan_id"])["state"] == "complete"
    assert {k: f.saved[k] for k in before} == before


def test_second_page_overwrite_is_unknown(desk):
    f, w = desk
    old = copy.deepcopy(f.saved)
    key = w.plan_training_settings(SWITCH)["plan_id"]
    reads = f.state_reads

    def stale_page(count):
        if count == reads + 4:  # the second read-back
            f.state["values"]["test"] = old

    f.on_state_read = stale_page
    r = finish(w, key)
    assert r["state"] == "unknown" and "Another Fizgig page" in r["detail"]
    assert "FAMILY_REG_ON" in r["overwritten"] and len(f.writes) == 1


def test_page_reload_before_the_second_read_back_is_complete_with_a_note(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    reads = f.state_reads

    def reload(count):
        if count == reads + 4:  # the second read-back
            f.saved.update(
                CAPTION_TRIGGER_WORD="new", __SAMPLE_LIVE=False, __preset="x"
            )

    f.on_state_read = reload
    r = finish(w, key)
    assert r["state"] == "complete" and r["note"]


@pytest.mark.parametrize(
    "switch",
    [
        lambda f: f.state.update(family="second"),
        lambda f: f.state.update(image_folder=str(f.root / "elsewhere")),
        lambda f: f.state["values"]["second"].update(LORA_NAME="changed"),
    ],
    ids=["model", "folder", "other-model"],
)
def test_unrelated_state_changed_after_the_write_is_unknown(desk, switch):
    f, w = desk
    f.after_write = lambda: switch(f)
    r = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    assert r["state"] == "unknown" and len(f.writes) == 1


@pytest.mark.parametrize(
    ("lose", "state"), [("before", "unknown"), ("after", "complete")]
)
def test_lost_response_reads_back_and_never_retries(desk, lose, state):
    f, w = desk
    f.lose = lose
    key = w.plan_training_settings(SWITCH)["plan_id"]
    r = finish(w, key)
    assert r["state"] == state and len(f.writes) == 1
    assert w.run_experiment(key) == r and len(f.writes) == 1
    assert "response was lost" in (r.get("detail") + r.get("note", ""))


def test_missing_acknowledgement_is_read_back(desk):
    f, w = desk
    f.ack = {}
    r = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    assert r["state"] == "complete" and len(f.writes) == 1


def test_rejected_write_is_failed(desk):
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    reads = f.state_reads
    f.on_state_read = lambda n: f.deny.add("state") if n == reads + 2 else None
    r = finish(w, key)
    assert (
        not f.writes and r["state"] == "failed" and "Nothing was written" in r["detail"]
    )


def test_client_refuses_every_route_off_the_allowlist(desk):
    f, w = desk
    w.client.login()
    # start, stop and resume belong to lifecycle.py; the fake still refuses them here.
    permitted = {"start", "stop", "resume"}
    others = {"studio/cancel", "state/../start", "/start"}
    for route in sorted(FORBIDDEN - permitted | others):
        with pytest.raises(Problem, match="not permitted"):
            w.client.request(route, {})
    for body in (
        {"fresh_training": True},
        {"image_folder": "x"},
        {"model_values": {}, "family": "test"},
    ):
        with pytest.raises(Problem, match="not permitted"):
            w.client.request("state", body)
    assert not f.posts


def test_read_only_posts_need_no_acknowledgement_but_writes_do(desk):
    f, w = desk
    assert "force" in w.client.request(
        "form/state",
        dict(
            family="test",
            values=dict(
                f.saved,
                FAMILY_PREVIEW_LOOK=False,
                BATCH_SIZE="1",
                OPTIMIZER_TYPE="adamw8bit",
            ),
        ),
    )
    f.ack = {}
    with pytest.raises(Uncertain, match="acknowledgement"):
        w.client.request("state", {"model_values": dict(family="test", values={})})


def test_checkpoint_free_records_work_everywhere(desk):
    f, w = desk
    r = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    exp = r["experiment_id"]
    listed = w.list_experiments(operation="training_settings")["experiments"]
    assert [x["experiment_id"] for x in listed] == [exp]
    assert listed[0]["checkpoints"] == [] and listed[0]["run"] is None
    assert listed[0]["progress"] == dict(unit="steps", completed=1, planned=1)
    ck = "ckpt-" + "0" * 24
    assert w.list_experiments(checkpoint=ck)["experiments"] == []
    assert observe(w, r, "training_settings", ck, "x", []) == {}
    with pytest.raises(Problem, match="Select a Royale"):
        dashboard.project(w.store, exp)
    for read in (
        lambda: w.score_experiment(exp),
        lambda: w.comparison_grid(exp, 1),
        lambda: w.get_epoch_results(exp),
    ):
        with pytest.raises(Problem):
            read()
    with pytest.raises(Problem, match="profile"):
        w.get_profile(exp)
    with pytest.raises(Problem):
        w.get_experiment(exp.replace("exp-", "form-"))
    assert_private(f, r)


def test_tool_schema_and_strict_input(desk):
    f, w = desk
    from mcp import types

    app = build(w)

    async def call(args):
        handler = app.request_handlers[types.CallToolRequest]
        params = types.CallToolRequestParams(
            name="plan_training_settings", arguments=args
        )
        request = types.CallToolRequest(method="tools/call", params=params)
        return (await handler(request)).root

    ok = asyncio.run(call({"changes": SWITCH}))
    assert not ok.isError and ok.structuredContent["plan_id"]
    many = {f"KEY_{i}": 1 for i in range(65)}
    for bad in (
        {"changes": many},
        {"changes": {"LORA_NAME": ["x"]}},
        {"changes": {"/etc/secret": "x"}},
        {"changes": {}, "start": True},
        {"changes": {}, "base": "other"},
    ):
        result = asyncio.run(call(bad))
        assert result.isError and "secret" not in result.content[0].text


def test_internal_form_markers_are_kept_out_of_the_preview(desk):
    # MOSS-Image's form forces _moved_* markers the first time (form.py state()).
    f, w = desk
    real = f.form_state

    def moved(body):
        reply = real(body)
        if not body["values"].get("_moved_STEPS"):
            reply["force"]["_moved_STEPS"] = True
        return reply

    f.form_state = moved
    plan = w.plan_training_settings(SWITCH)
    assert plan["changes"]["forced"] == [] and "_moved" not in json.dumps(plan)
    assert finish(w, plan["plan_id"])["state"] == "complete"
    assert f.saved["_moved_STEPS"] is True


def test_form_rules_may_not_move_a_protected_setting(desk):
    f, w = desk
    real = f.form_state
    f.form_state = lambda b: dict(real(b), force={"FAMILY_REG_DIR": "/secret"})
    with pytest.raises(Problem, match="protected"):
        w.plan_training_settings(SWITCH)


def test_other_kinds_cards_are_not_offered(desk):
    f, w = desk
    f.schema["sections"].append(
        dict(id="slider", title="Slider", rows=[row("FAMILY_SLIDER_BASE")])
    )
    assert "FAMILY_SLIDER_BASE" not in {
        x["key"] for x in w.plan_training_settings({})["fields"]
    }
    with pytest.raises(Problem, match="cannot be changed"):
        w.plan_training_settings({"FAMILY_SLIDER_BASE": "x"})


def test_an_empty_tick_already_means_off(desk):
    f, w = desk
    f.schema["sections"][1]["rows"].append(row("TRAINING_MAPS", "check", ""))
    result = w.plan_training_settings({"TRAINING_MAPS": False, "FAMILY_REG_ON": True})
    assert result["state"] == "no_changes"


def test_a_class_without_any_trigger_word_warns(desk):
    f, w = desk
    f.folder_trigger = f.saved["CAPTION_TRIGGER_WORD"] = ""
    plan = w.plan_training_settings(SWITCH)
    assert plan["will_run"]["dop"] and plan["will_run"]["dop_class"] == ""
    assert any("no trigger word" in x for x in plan["warnings"])


def test_an_unset_flag_turning_off_is_not_listed(desk):
    f, w = desk
    del f.saved["FAMILY_MULTI_PERSON"]
    assert set(rows(w.plan_training_settings(SWITCH), "linked")) == {"FAMILY_DOP"}


def test_a_waiting_queue_does_not_block(desk):
    f, w = desk
    f.run_state["web_queue"] = dict(items=[dict(id="q1")])
    assert finish(w, w.plan_training_settings(SWITCH)["plan_id"])["state"] == "complete"
