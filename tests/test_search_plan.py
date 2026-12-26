"""plan_hyperparameter_search: bounded, explicit and read-only (synthetic Fizgig only)."""

import asyncio
import json

import pytest
from mcp.types import ListToolsRequest
from search_fake import BENCHMARK, HOLDOUT, ask, make_search_lab
from settings_fake import PRIVATE_PROMPT
from test_annotations import keys

from fizgig_mcp import search_plan
from fizgig_mcp.client import Problem
from fizgig_mcp.server import TOOLS, WRITES, build

PAIR_A = dict(prompts=["zwxem, a woman at sea", "a woman at sea"], seeds=[1, 2])
PAIR_B = dict(prompts=["zwxem, a woman in a hall", "a woman in a hall"], seeds=[3, 4])


def epochs(**change):
    """A search judged by compare_epochs."""
    goals = [dict(metric="separation")]
    return dict(objectives=goals, benchmark=PAIR_A, holdout=PAIR_B) | change


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_search_lab(tmp_path, monkeypatch)


def plan(w, **change):
    return w.plan_hyperparameter_search(**ask(**change))


def test_the_preview_shows_every_trial_and_writes_nothing(lab):
    f, w = lab
    before = json.dumps(f.state)
    found = plan(w)
    base, rank, rate = found["trials"]
    assert base["role"] == "baseline" and base["changes"] == []
    assert [(c["key"], c["before"], c["after"]) for c in rank["changes"]] == [
        ("NETWORK_DIM", "4", "8"),
        ("NETWORK_ALPHA", "4", "8"),
    ]
    assert rank["will_run_differently"] == dict(
        rank=dict(baseline="4", trial="8"), alpha=dict(baseline="4", trial="8")
    )
    assert [c["key"] for c in rate["changes"]] == ["LEARNING_RATE"]
    assert len({t["name"] for t in found["trials"]}) == 3
    assert found["training_seed"] == 42 and found["dataset_pictures"] == 3
    assert found["budget"]["trainings"] == found["budget"]["max_trials"] == 3
    assert found["budget"]["hard_limits"] and found["budget"]["estimates_only"]
    assert all(t["cost"]["state"] == "unknown" for t in found["trials"])
    assert found["estimated_hours"] == dict(known=0, trials_without_estimate=3)
    assert any("no time estimate" in x for x in found["uncertainty"])
    assert any("Trials 1 change more than one" in x for x in found["uncertainty"])
    assert found["enabled"] and found["plan_id"]
    assert not f.sent and not f.writes and json.dumps(f.state) == before
    assert {k.partition("-")[0] for k in keys(w)} <= {"plan", "ds"}
    text = json.dumps(found)
    for secret in (str(f.root), PRIVATE_PROMPT, "zwxem"):
        assert secret not in text


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(max_trials=2), "3 trainings are listed"),
        (dict(trials=[dict(FACE_BOOST=True)]), "can vary only"),
        (dict(trials=[dict(SEED=9)]), "can vary only"),
        (dict(trials=[{}]), "exactly like the baseline"),
        (dict(trials=[dict(LEARNING_RATE=0.0004)]), "exactly like the baseline"),
        (dict(trials=[dict(NETWORK_DIM=8), dict(NETWORK_DIM="8")]), "like trial 1"),
        (dict(trials=[dict(NETWORK_DIM=0)]), "whole number"),
        (dict(trials=[dict(NETWORK_DIM=4.5)]), "whole number"),
        (dict(trials=[dict(MAX_TRAIN_EPOCHS=10**6)]), "whole number"),
        (dict(trials=[dict(LEARNING_RATE=0)]), "above 0"),
        (dict(trials=[dict(LEARNING_RATE=30)]), "above 0"),
        (dict(trials=[dict(NETWORK_ALPHA=0)]), "above 0"),
        (dict(trials=[dict(ADAPTIVE_LR_MIN="3e-9")]), "takes one of"),
        (dict(holdout=dict(HOLDOUT, seeds=[11, 22])), "share no prompt"),
        (dict(holdout=dict(BENCHMARK, seeds=[21])), "share no prompt"),
        (dict(benchmark=dict(prompts=["x"], seeds=[1])), "two pictures"),
        (dict(benchmark=dict(prompts=["x", "x"], seeds=[1])), "once"),
        (
            dict(objectives=[dict(metric="bleed"), dict(metric="separation")]),
            "one kind",
        ),
        (dict(objectives=[dict(metric="bleed")] * 2), "once"),
        (dict(objectives=[dict(metric="bleed", subject="both")]), "person"),
        (
            dict(objectives=[dict(metric="bleed", subject=x) for x in "ABC"]),
            "two people",
        ),
        (epochs(objectives=[dict(metric="separation", subject="A")]), "no person"),
        (epochs(benchmark=dict(prompts=["zwxem"], seeds=[1, 2])), "one trigger"),
        (epochs(holdout=dict(PAIR_B, seeds=[3, 4, 5])), "at most 2"),
        (epochs(benchmark=dict(PAIR_A, prompts=PAIR_A["prompts"][::-1])), "trigger"),
        (epochs(holdout=dict(PAIR_B, prompts=["zwxem a cat", "a dog"])), "trigger"),
        (epochs(trials=[dict(MAX_TRAIN_EPOCHS=1)]), "two numbered epochs"),
        (epochs(holdout=dict(PAIR_B, seeds=[3])), "two seeds"),
        (dict(objectives=[dict(metric="bleed", subject="faces")]), "person"),
    ],
)
def test_unclear_or_unbounded_plans_are_refused(lab, change, match):
    f, w = lab
    with pytest.raises(Problem, match=match):
        plan(w, **change)
    assert not f.sent and not keys(w)


@pytest.mark.parametrize("name", ["max_trials", "gpu_hours", "wall_hours"])
def test_every_budget_is_required_and_finite(lab, name):
    _, w = lab
    schema = input_schema(w)
    assert name in schema["required"]
    assert {"minimum", "exclusiveMinimum"} & set(schema["properties"][name])
    assert "maximum" in schema["properties"][name]


def input_schema(w):
    handler = build(w).request_handlers[ListToolsRequest]
    reply = asyncio.run(handler(ListToolsRequest(method="tools/list")))
    return next(
        t.inputSchema
        for t in reply.root.tools
        if t.name == "plan_hyperparameter_search"
    )


def test_epoch_comparisons_can_judge_a_search(lab):
    assert plan(lab[1], **epochs())["plan_id"]


@pytest.mark.parametrize(
    "every, until, after, fits",
    [
        (5, 5, 10, False),  # only the final epoch, 8
        (10, 5, 1, True),  # 5, 6, 7 and 8
        (8, None, None, False),
        (7, None, None, True),
    ],
)
def test_epoch_searches_need_a_save_before_the_last_one(lab, every, until, after, fits):
    f, w = lab
    f.saved.update(MAX_TRAIN_EPOCHS="8", SAVE_EVERY_N_EPOCHS=str(every))
    if until:
        f.saved.update(SAVE_LATER=True, SAVE_UNTIL_EPOCH=until, SAVE_EVERY_AFTER=after)
    if fits:
        assert plan(w, **epochs())["plan_id"]
    else:
        with pytest.raises(Problem, match="two numbered epochs"):
            plan(w, **epochs())


def test_epoch_prompts_must_use_the_word_the_lora_will_carry(lab):
    f, w = lab
    f.saved["METADATA_TRIGGER_PHRASE"] = "qwosh"
    with pytest.raises(Problem, match="trigger"):
        plan(w, **epochs())
    own = [
        dict(x, prompts=[p.replace("zwxem", "qwosh") for p in x["prompts"]])
        for x in (PAIR_A, PAIR_B)
    ]
    assert plan(w, **epochs(benchmark=own[0], holdout=own[1]))["plan_id"]


def test_a_rate_that_adaptive_lr_ignores_is_no_trial(lab):
    f, w = lab
    f.saved["ADAPTIVE_LR"] = True
    with pytest.raises(Problem, match="exactly like the baseline"):
        plan(w, trials=[dict(LEARNING_RATE="1e-3")])
    found = plan(w, trials=[dict(ADAPTIVE_LR_MAX="2e-4")])
    assert found["trials"][1]["will_run_differently"]["adaptive_lr"]


@pytest.mark.parametrize(
    "form, match",
    [
        (dict(SEED="random"), "seed"),
        (dict(KREA2_AUTO_RECAPTION=True), "Auto-recaption"),
        (dict(RESUME_TRAINING="/state"), "Resume Training"),
        (dict(LORA_NAME=" "), "no LoRA name"),
    ],
)
def test_a_form_that_cannot_stay_comparable_is_refused(lab, form, match):
    f, w = lab
    f.saved.update(form)
    with pytest.raises(Problem, match=match):
        plan(w)


def test_a_changed_form_rule_is_not_hidden_in_a_trial(lab):
    f, w = lab
    real = f.form_state

    def rules(body):
        reply = real(body)
        if str(body["values"]["NETWORK_DIM"]) == "8" and not body["values"].get(
            "FACE_BOOST"
        ):
            reply["force"]["FACE_BOOST"] = True
        return reply

    f.form_state = rules
    with pytest.raises(Problem, match="also change FACE_BOOST"):
        plan(w)


def test_estimates_name_their_source_and_must_fit_the_budget(lab):
    f, w = lab
    values = w.form_schema("test")[0].complete(f.saved)
    f.record("a", values={**values, "LORA_NAME": "a"}, started_at=0, ended_at=7200)
    f.record("b", values={**values, "SEED": "9"}, started_at=0, ended_at=60)
    longer = [dict(MAX_TRAIN_EPOCHS=24), dict(NETWORK_DIM=8)]
    costs = [t["cost"] for t in plan(w, trials=longer)["trials"]]
    assert [c["state"] for c in costs] == ["recorded", "estimated", "estimated"]
    assert [c["minutes"][1] for c in costs] == [120, 240, 120]
    with pytest.raises(Problem, match="about 8.0 hours"):
        plan(w, trials=longer, gpu_hours=7.9)
    with pytest.raises(Problem, match="about 8.0 hours"):
        plan(w, trials=longer, wall_hours=7.9)


def test_fizgigs_warnings_must_be_accepted_by_id(lab):
    f, w = lab
    f.warnings = ["This is a very small dataset."]
    seen = plan(w)
    assert seen["state"] == "warnings" and seen["plan_id"] is None
    ids = [x["id"] for x in seen["warnings_to_accept"]]
    assert plan(w, accept_warnings=ids)["plan_id"]
    f.warnings = []
    assert plan(w, accept_warnings=ids)["state"] == "no_such_warning"


def test_an_output_folder_inside_the_dataset_is_refused(lab):
    f, w = lab
    f.saved["LORA_OUTPUT_DIR"] = f.dataset + "/loras"
    with pytest.raises(Problem, match="inside the training folder"):
        plan(w)


def test_every_trial_gets_a_folder_of_its_own(lab):
    f, w = lab
    found = plan(w)
    names = [t["name"] for t in found["trials"]]
    folders = [t["output_folder"] for t in found["trials"]]
    assert folders == [f"<the form's output folder>/{n}" for n in names]
    assert not list(f.output.iterdir())


@pytest.mark.parametrize("where", ["", "relative/loras"])
def test_an_output_folder_that_is_not_named_fully(lab, where):
    f, w = lab
    f.saved["LORA_OUTPUT_DIR"] = where
    if where:
        with pytest.raises(Problem, match="full path"):
            plan(w)
    else:  # Fizgig then takes the folder in Preferences
        key = plan(w)["plan_id"]
        w.run_experiment(key)
        search = key.replace("plan-", "srch-")
        values = w.store.get("srch", search)["trials"][0]["values"]
        assert values["LORA_OUTPUT_DIR"] == str(f.output / values["LORA_NAME"])


def test_an_unsupported_fizgig_is_refused(lab):
    f, w = lab
    f.commit = "0" * 40
    with pytest.raises(Problem, match="unsupported"):
        plan(w)


# -- a finished run as the baseline


def finished_baseline(f, w, **recipe):
    row = f.record("old", "running", values={}, started_at=0)
    row["values"] = w.form_schema("test")[0].complete(f.saved) | dict(
        LORA_NAME="old", DATASET_CAPTION_EXT=".txt"
    )
    f.train(row=row)
    f.train_to_end(**recipe)
    row["started_at"] += 7200  # the files were written before it, the clock says
    row["ended_at"] += 7200
    f.run_values = row["values"]
    return w.run_handle(row)


def test_a_finished_run_can_be_the_baseline_and_is_not_trained_again(lab):
    f, w = lab
    f.saved["DATASET_CAPTION_EXT"] = ".txt"
    run = finished_baseline(f, w)
    found = plan(w, baseline=run, max_trials=2)
    assert [t["trial"] for t in found["trials"]] == [1, 2]
    assert found["baseline"]["run"] == run and found["budget"]["trainings"] == 2


@pytest.mark.parametrize(
    "spoil, match",
    [
        (lambda f, row: row.update(result="stopped"), "finished run"),
        (lambda f, row: row.update(oom=[dict(kind="gpu")]), "finished run"),
        (lambda f, row: row.update(started_at=5), "unchanged"),
    ],
)
def test_an_unverifiable_baseline_run_is_refused(lab, spoil, match):
    f, w = lab
    f.saved["DATASET_CAPTION_EXT"] = ".txt"
    run = finished_baseline(f, w)
    spoil(f, f.history[0])
    with pytest.raises(Problem, match=match):
        plan(w, baseline=run)


def test_a_baseline_run_that_trained_otherwise_is_refused(lab):
    f, w = lab
    f.saved["DATASET_CAPTION_EXT"] = ".txt"
    run = finished_baseline(f, w, network=dict(rank=32))
    with pytest.raises(Problem, match="does not match its settings .rank"):
        plan(w, baseline=run)


def earlier_epoch(f):
    """An earlier numbered epoch of the baseline run, kept by hand."""
    final = next(p for p in f.metas if p.endswith("old.safetensors"))
    path = f.output / "old-000006.safetensors"
    path.write_bytes(b"earlier")
    f.metas[str(path)] = f.metas[final] | dict(ss_epoch="6")


LONGER = [dict(MAX_TRAIN_EPOCHS=24)]


@pytest.fixture
def old(lab):
    """(fake, workbench, a finished run that saved only its last epoch)."""
    f, w = lab
    f.saved.update(DATASET_CAPTION_EXT=".txt", SAVE_EVERY_N_EPOCHS="12")
    return f, w, finished_baseline(f, w)


def test_a_baseline_run_is_judged_by_its_own_files_for_epoch_tests(old):
    f, w, run = old
    wanted = epochs(baseline=run, trials=LONGER)
    with pytest.raises(Problem, match="baseline run has fewer than two numbered"):
        plan(w, **wanted)
    earlier_epoch(f)
    assert plan(w, **wanted)["plan_id"]
    # Without its numbered copy the bare final file still is epoch 12.
    copy = f.output / "old-000012.safetensors"
    copy.unlink()
    f.metas.pop(str(copy))
    assert plan(w, **wanted)["plan_id"]
    for meta in f.metas.values():
        meta["modelspec.trigger_phrase"] = "qwosh"
    with pytest.raises(Problem, match="trigger"):
        plan(w, **wanted)


def test_a_relative_training_folder_is_never_looked_up_here(old, monkeypatch):
    f, w, run = old
    f.state["image_folder"] = f.run_folder = "dataset"
    monkeypatch.chdir(f.root)  # where that name would lead to the pictures
    looked = []
    monkeypatch.setattr(search_plan, "dataset_drift", lambda *a: looked.append(a))
    with pytest.raises(Problem, match="full path"):
        plan(w, baseline=run)
    assert not looked


def test_a_baseline_run_beside_another_run_cannot_serve_epoch_tests(old):
    f, w, run = old
    earlier_epoch(f)
    for epoch in (1, 2):
        path = f.output / f"stranger-{epoch:06d}.safetensors"
        path.write_bytes(b"x")
        f.metas[str(path)] = {}
    with pytest.raises(Problem, match="compare_epochs cannot use the baseline run"):
        plan(w, **epochs(baseline=run, trials=LONGER))
    assert plan(w, baseline=run)["plan_id"]  # full-quality tests name single files


def test_a_baseline_still_to_train_is_judged_by_its_launch(lab):
    f, w = lab
    f.saved["MAX_TRAIN_EPOCHS"] = "1"
    with pytest.raises(Problem, match="The baseline would save fewer"):
        plan(w, **epochs(trials=[dict(MAX_TRAIN_EPOCHS=12)]))


def test_a_finished_baseline_is_not_judged_by_a_new_launch(old):
    f, w, run = old
    earlier_epoch(f)  # its schedule alone gives only epoch 12
    assert plan(w, **epochs(baseline=run, trials=LONGER))["plan_id"]


def test_the_tools_say_what_they_may_change():
    assert {"continue_search", "cancel_search"} <= WRITES
    assert not {"plan_hyperparameter_search", "get_search"} & WRITES
    assert TOOLS["cancel_search"].destructive is False
