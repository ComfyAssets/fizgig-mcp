"""Guards around a settings plan: binding, recovery, read-back and the form's edge cases."""

import copy
import json

import httpx
import pytest
from settings_fake import MODES, row
from test_training_settings import SWITCH, desk, finish, rows  # noqa: F401

from fizgig_mcp.client import Client, Problem, check_post
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store

REG_OFF = {"FAMILY_REG_ON": False}
CROPS = "fizgig_detail_crops.json"


def before_the_worker(w, action):
    """Run action after run_experiment's own checks and before the worker's first line."""
    real = w.work

    def work(*args):
        action()
        real(*args)

    w.work = work


def on_read(f, number, action):
    """Run action just before the numbered GET /api/state from now on. A submitted plan reads
    the state for its re-run preview (1), its last look (2) and both read-backs (3, 4)."""
    first = f.state_reads
    f.on_state_read = lambda n: action() if n == first + number else None


def add_rows(f, card, *extra):
    section = next(s for s in f.schema["sections"] if s["id"] == card)
    section["rows"].extend(extra)


def offer_batches(f, *sizes):
    for section in f.schema["sections"]:
        for item in section["rows"]:
            if item["key"] == "BATCH_SIZE":
                item.update(kind="choice", choices=list(sizes))


def add_flags(f, *tokens):
    real = f.plan

    def plan(body):
        reply = real(body)
        reply["stages"][1]["cmd"] += tokens
        return reply

    f.plan = plan


# -- M1 and M5: what a plan is bound to


@pytest.mark.parametrize("what", ["session", "schema"])
def test_worker_refuses_a_session_or_form_other_than_the_reviewed_one(desk, what):  # noqa: F811
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]

    def change():
        if what == "session":  # Fizgig restarted and another tool signed in again
            w.client.session = "restarted"
        else:
            f.schema["sections"][1]["rows"][1]["hint"] = "reworded"

    before_the_worker(w, change)
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was written" in r["detail"]
    assert not f.writes and "write" not in r


def test_session_change_after_the_preview_refuses(desk):  # noqa: F811
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    w.client.session = "restarted"
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.writes


def test_session_change_during_the_preview_refuses(desk):  # noqa: F811
    f, w = desk
    w.client.login()
    on_read(f, 1, lambda: setattr(w.client, "session", "restarted"))
    with pytest.raises(Problem, match="restarted during the preview"):
        w.plan_training_settings(SWITCH)


def test_commit_change_after_the_preview_refuses(desk):  # noqa: F811
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    f.commit = "a" * 40
    w.checked = (
        None  # the commit is read once per session; keep the session the same here
    )
    with pytest.raises(Problem, match="Preview again"):
        w.run_experiment(key)
    assert not f.writes


@pytest.mark.parametrize("number", [3, 4])
def test_restart_during_the_read_back_is_unknown(desk, number):  # noqa: F811
    f, w = desk
    key = w.plan_training_settings(SWITCH)["plan_id"]
    on_read(f, number, lambda: setattr(w.client, "session", "restarted"))
    r = finish(w, key)
    assert r["state"] == "unknown" and "restarted after the save" in r["detail"]
    assert len(f.writes) == 1


# -- M5: recovery, lost responses and undo


@pytest.mark.parametrize("state", ["submitted", "running"])
def test_interrupted_save_recovers_to_unknown_and_is_not_repeated(desk, state):  # noqa: F811
    f, w = desk

    def dies(r, lock, guard):
        if state == "running":
            w.save(dict(r, state="running", write="sent"))
        lock.release()

    w.work = dies
    key = w.plan_training_settings(SWITCH)["plan_id"]
    exp = w.run_experiment(key)["experiment_id"]
    with w.store.lock().acquire(timeout=5):  # the dead worker has let go
        assert w.get_experiment(exp)["state"] == state
    c = Client(httpx.MockTransport(f))
    again = Workbench(c, Store(c.url))
    r = again.get_experiment(exp)
    posts = len(f.posts)
    assert r["state"] == "unknown" and "interrupted" in r["detail"]
    assert "checkpoint" not in r["plan"]
    assert again.run_experiment(key) == r
    assert not f.writes and len(f.posts) == posts


def test_lost_response_with_a_later_page_reload_is_unknown(desk):  # noqa: F811
    f, w = desk
    f.lose = "after"
    key = w.plan_training_settings(SWITCH)["plan_id"]
    on_read(f, 4, lambda: f.saved.update(CAPTION_TRIGGER_WORD="new"))
    r = finish(w, key)
    assert r["state"] == "unknown" and "response was lost" in r["detail"]
    assert len(f.writes) == 1


def test_undo_to_a_conflicting_form_needs_both_fields(desk):  # noqa: F811
    f, w = desk
    f.saved.update(
        FAMILY_DOP=True, FAMILY_PEOPLE_MODE=MODES[1], FAMILY_DOP_CLASS="woman"
    )
    done = finish(w, w.plan_training_settings(REG_OFF)["plan_id"])
    assert done["state"] == "complete"
    source = dict(base="undo", experiment=done["experiment_id"])
    both = {"FAMILY_REG_ON": True, "FAMILY_PEOPLE_MODE": MODES[1]}
    for changes in ({}, {"FAMILY_REG_ON": True}, {"FAMILY_PEOPLE_MODE": MODES[1]}):
        undo = w.plan_training_settings(changes, **source)
        assert undo["state"] == "blocked" and undo["plan_id"] is None
        assert "FAMILY_REG_ON" in undo["blocked"][0]
    assert w.plan_training_settings(both, **source)["plan_id"]
    assert len(f.writes) == 1


# -- M2: the detail crops switch


@pytest.mark.parametrize("text", ['{"on": false}', "{}", '{"on": 0}'])
def test_detail_crops_switched_off_still_gets_the_dry_run(desk, text):  # noqa: F811
    f, w = desk
    (f.root / "dataset" / CROPS).write_text(text, encoding="utf-8")
    plan = w.plan_training_settings(SWITCH)
    assert plan["will_run"]["source"] == "trainer command"
    assert not any("Detail crops" in x for x in plan["warnings"])


@pytest.mark.parametrize(
    "kind", ["on", "malformed", "list", "nested", "huge", "link", "dangling", "folder"]
)
def test_detail_crops_on_or_unreadable_skips_the_dry_run(desk, kind):  # noqa: F811
    f, w = desk
    switch = f.root / "dataset" / CROPS
    other = f.root / "off.json"
    if kind == "link":
        other.write_text('{"on": false}', encoding="utf-8")
    if kind in ("link", "dangling"):
        switch.symlink_to(other)
    elif kind == "folder":
        switch.mkdir()
    else:
        switch.write_text(
            {
                "on": '{"on": 1}',
                "malformed": '{"on": fal',
                "list": "[]",
                "nested": "[" * 60_000,
                "huge": '{"on": false}' + " " * 2**20,
            }[kind],
            encoding="utf-8",
        )
    plan = w.plan_training_settings(SWITCH)
    assert "plan" not in {p for p, _ in f.posts}
    assert plan["will_run"]["source"] == "form rules" and plan["plan_id"]
    assert any("Detail crops" in x for x in plan["warnings"])


# -- M3: paths only one side has


def test_a_path_the_base_run_did_not_have_is_reported(desk):  # noqa: F811
    f, w = desk
    f.saved["CONTEXT_LORA_PATH"] = str(f.root / "context.safetensors")
    run = w.list_runs()["runs"][0]["run"]
    warnings = w.plan_training_settings({}, base="run", run=run)["warnings"]
    assert any("run had no Context Lora Path" in x for x in warnings)
    assert str(f.root) not in json.dumps(warnings)


def test_a_path_the_undone_form_did_not_have_is_reported(desk):  # noqa: F811
    f, w = desk
    done = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    source = dict(base="undo", experiment=done["experiment_id"])
    assert not any(
        "Path" in x for x in w.plan_training_settings({}, **source)["warnings"]
    )
    f.saved["CONTEXT_LORA_PATH"] = str(f.root / "context.safetensors")
    warnings = w.plan_training_settings({}, **source)["warnings"]
    assert any("had no Context Lora Path" in x for x in warnings)


def test_a_different_path_and_an_unset_one_are_worded_apart(desk):  # noqa: F811
    f, w = desk
    f.run_values["FAMILY_REG_DIR"] = str(f.root / "other-reg")
    run = w.list_runs()["runs"][0]["run"]
    warnings = w.plan_training_settings({}, base="run", run=run)["warnings"]
    assert any("used a different Regularisation pictures" in x for x in warnings)
    assert not any("had no" in x for x in warnings)


def test_a_preset_silent_about_paths_reports_none(desk):  # noqa: F811
    f, w = desk
    plan = w.plan_training_settings(REG_OFF, base="preset", preset="Fast")
    assert not any("preset" in x for x in plan["warnings"])


# -- M4: batch size


@pytest.mark.parametrize("problems", [[], ["LoRA name is already used"]])
def test_auto_batch_is_reported_as_auto(desk, problems):  # noqa: F811
    f, w = desk
    offer_batches(f, "1", "Auto", "2", "4")
    f.problems = problems
    plan = w.plan_training_settings({**REG_OFF, "BATCH_SIZE": "Auto"})
    assert plan["will_run"]["batch"] == "auto"
    assert not any("Batch size" in x for x in plan["warnings"])


@pytest.mark.parametrize("problems", [[], ["LoRA name is already used"]])
def test_auto_batch_with_dop_warns_that_it_becomes_one(desk, problems):  # noqa: F811
    f, w = desk
    offer_batches(f, "1", "Auto", "2", "4")
    f.problems = problems
    plan = w.plan_training_settings({**SWITCH, "BATCH_SIZE": "Auto"})
    assert plan["will_run"]["batch"] == 1
    assert any("Batch size becomes 1" in x for x in plan["warnings"])


def test_a_saved_auto_the_model_does_not_offer_runs_as_one(desk):  # noqa: F811
    f, w = desk
    f.problems = ["LoRA name is already used"]
    f.saved["BATCH_SIZE"] = "Auto"
    assert w.plan_training_settings(REG_OFF)["will_run"]["batch"] == 1


BATCH_OFF = ("STAGE_MP", "STAGE_UNTIL", "MASK_PRIOR", "H3_DISTILL")


def offer_batch_off(f):
    add_rows(
        f,
        "other",
        row("STAGE_MP", "combo", "Off", ["Off", "0.25"]),
        row("STAGE_UNTIL", default="50"),
        row("MASK_PRIOR", "combo", "Off", ["Off", "0.5"]),
        row("H3_DISTILL", "check", False),
    )
    return {
        "STAGE_MP": "0.25",
        "STAGE_UNTIL": "40",
        "MASK_PRIOR": "0.5",
        "H3_DISTILL": True,
    }


def greyed(plan):
    return [x for x in plan["warnings"] if "greyed out" in x]


def test_options_a_larger_batch_greys_out_are_named(desk):  # noqa: F811
    f, w = desk
    changes = offer_batch_off(f)
    plan = w.plan_training_settings({**REG_OFF, **changes, "BATCH_SIZE": "4"})
    assert len(greyed(plan)) == 1
    assert all(k in greyed(plan)[0] for k in BATCH_OFF)


def test_options_stay_available_when_the_batch_is_one(desk):  # noqa: F811
    f, w = desk
    changes = offer_batch_off(f)
    assert not greyed(w.plan_training_settings({**REG_OFF, **changes}))
    # DOP greys the batch size itself, so it runs at 1 and the options stay available.
    plan = w.plan_training_settings({**SWITCH, **changes, "BATCH_SIZE": "4"})
    assert not greyed(plan) and plan["will_run"]["batch"] == 1


def test_a_larger_batch_names_saved_distillation_it_turns_off(desk):  # noqa: F811
    f, w = desk
    offer_batch_off(f)
    f.saved["H3_DISTILL"] = True
    plan = w.plan_training_settings({**REG_OFF, "BATCH_SIZE": "4"})
    assert any("distillation" in x for x in plan["warnings"])


# -- L2: the client boundary


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("state", ["model_values"]),
        ("state", {"model_values": ["family"]}),
        ("state", {"model_values": None}),
        ("plan", ["family"]),
    ],
)
def test_client_refuses_a_body_of_the_wrong_shape(route, payload):
    with pytest.raises(Problem, match="not permitted"):
        check_post(route, payload)


# -- L3: choosing again what is already chosen


def offer_areas(f):
    add_rows(
        f,
        "params",
        row(
            "TARGET_LAYERS",
            "choice",
            "Everything",
            ["Everything", "Style"],
            timesteps={"Everything": ["0", "1000"], "Style": ["0", "500"]},
            sets={"Style": {"CAPTION_RATE": "0.2"}},
        ),
        row("MIN_TIMESTEP", default="0"),
        row("MAX_TIMESTEP", default="1000"),
        row("CAPTION_RATE", default="0.1"),
    )


def test_an_unchanged_choice_keeps_customized_companions(desk):  # noqa: F811
    f, w = desk
    offer_areas(f)
    f.saved.update(TARGET_LAYERS="Style", MAX_TIMESTEP="650", CAPTION_RATE="0.35")
    plan = w.plan_training_settings({**REG_OFF, "TARGET_LAYERS": "Style"})
    assert plan["changes"]["linked"] == []
    finish(w, plan["plan_id"])
    assert f.saved["MAX_TIMESTEP"] == "650" and f.saved["CAPTION_RATE"] == "0.35"


def test_a_changed_choice_still_sets_its_companions(desk):  # noqa: F811
    f, w = desk
    offer_areas(f)
    plan = w.plan_training_settings({**REG_OFF, "TARGET_LAYERS": "Style"})
    assert rows(plan, "linked") == {
        "CAPTION_RATE": ("0.1", "0.2"),
        "MAX_TIMESTEP": ("1000", "500"),
    }


def test_an_unchanged_choice_still_repairs_its_hidden_flags(desk):  # noqa: F811
    f, w = desk
    f.saved.update(FAMILY_PEOPLE_MODE=MODES[1], FAMILY_DOP=False, FAMILY_REG_ON=False)
    plan = w.plan_training_settings(SWITCH)
    assert rows(plan, "linked") == {"FAMILY_DOP": (False, True)}


# -- L4: the first read-back is exact


def test_any_difference_right_after_the_save_is_unknown(desk):  # noqa: F811
    f, w = desk
    f.after_write = lambda: f.saved.update(CAPTION_TRIGGER_WORD="new")
    r = finish(w, w.plan_training_settings(SWITCH)["plan_id"])
    assert r["state"] == "unknown" and "right after the save" in r["detail"]
    assert len(f.writes) == 1 and "overwritten" not in r


# -- L5: counting trained blocks


@pytest.mark.parametrize(
    ("tokens", "count"),
    [
        (["--train_blocks=6-49"], 44),
        (["--train_blocks", "6-49"], 44),
        (["--train_blocks", "block_24,block_25,block_26"], 3),
        (["--train_blocks=3-12, 22"], 11),
        (["--train_blocks=3-5,5,4-6"], 4),
        (["--train_blocks=all"], None),
        (["--train_blocks=/private/blocks"], "hidden"),
        ([], None),
    ],
)
def test_trained_blocks_counts_ranges(desk, tokens, count):  # noqa: F811
    f, w = desk
    add_flags(f, *tokens)
    plan = w.plan_training_settings(copy.deepcopy(SWITCH))
    assert plan["will_run"]["trained_blocks"] == count
