"""Which value a setup trains with and what its reply says about it (synthetic Fizgig only)."""

import pytest
from new_training_fake import MOVES, make_fresh
from test_lifecycle import finish
from test_new_training import MODE, dop_run, plan, start_body

from fizgig_mcp.lifecycle_facts import CHECKED

FAST = dict(SAMPLE_STEPS="8", SAMPLE_CFG_SCALE="2")
# Each one equals a default that Fizgig has replaced since.
CHOSEN = dict(
    SAMPLE_STEPS="8",
    FAMILY_TURBO_STRENGTH="0",
    SAMPLE_CHECKPOINT=True,
    MOSS_LOWNOISE_PCT="60",
)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_fresh(tmp_path.resolve(), monkeypatch)


def of_run(f, w, **values):
    """The arguments of a setup from a past run with these settings."""
    f.run_values.update(values)
    run = w.run_handle(f.record("old_person_v3", image_folder=f.run_folder))
    return dict(family="test", base="run", run=run)


def rows(draft):
    return {r["key"]: r for group in draft["settings"].values() for r in group}


def stored(w, draft):
    return w.store.get("setup", draft["setup"])["values"]


def started(f, w, draft):
    key = w.plan_training_start(setup=draft["setup"])["plan_id"]
    assert finish(w, key)["outcome"] == "started"
    return start_body(f)["values"]


# -- F1: no value of a new setup is an outdated default


@pytest.mark.parametrize("commit", CHECKED)
@pytest.mark.parametrize("key", CHOSEN)
@pytest.mark.parametrize("base", ["defaults", "preset", "run"])
def test_a_requested_value_is_never_an_outdated_default(lab, commit, base, key):
    f, w = lab
    f.commit = commit
    source = dict(preset=dict(base="preset", preset="Fast"), run=of_run(f, w))
    draft = plan(f, w, **source.get(base, {}), changes={key: CHOSEN[key]})
    assert draft["state"] == "ready" and not draft["settings"]["forced"]
    values = started(f, w, draft)
    assert values[key] == CHOSEN[key]
    assert all(values[f"_moved_{k}"] is True for k, *_ in MOVES)


@pytest.mark.parametrize("commit", CHECKED)
def test_a_runs_own_values_are_not_moved(lab, commit):
    f, w = lab
    f.commit, f.turbo_file = commit, True
    used = dict(FAST, MOSS_LOWNOISE_PCT="60", FAMILY_TURBO_STRENGTH="0.8")
    draft = plan(f, w, **of_run(f, w, **used))
    assert not draft["settings"]["forced"]
    values = started(f, w, draft)
    assert {k: values[k] for k in used} == used


def test_a_presets_own_values_are_not_moved(lab):
    f, w = lab
    f.upstream_presets["Mine"] = dict(MOSS_LOWNOISE_PCT="60")
    draft = plan(f, w, base="preset", preset="Mine")
    assert stored(w, draft)["MOSS_LOWNOISE_PCT"] == "60"


def test_the_marks_are_the_ones_fizgig_names(lab, monkeypatch):
    f, w = lab
    monkeypatch.setattr("new_training_fake.MOVES", (("SEED", "42", "7"),))
    values = stored(w, plan(f, w))
    assert values["SEED"] == "42"
    assert [k for k in values if k.startswith("_moved_")] == ["_moved_SEED"]


def test_other_form_rules_still_count(lab):
    f, w = lab
    changes = dict(OPTIMIZER_TYPE="prodigy")
    forced = {
        r["key"]: r["after"] for r in plan(f, w, changes=changes)["settings"]["forced"]
    }
    assert forced["LEARNING_RATE"] == "1.0" and "OPTIMIZER_ARGS" in forced


# -- the preview steps that Fizgig's page picks for a new form


@pytest.mark.parametrize("base", [{}, dict(base="preset", preset="Fast")])
def test_new_previews_follow_the_turbo_as_on_the_page(lab, base):
    f, w = lab
    values = stored(w, plan(f, w, **base))
    assert (values["SAMPLE_STEPS"], values["SAMPLE_CFG_SCALE"]) == ("30", "4")
    f.turbo_file = True
    draft = plan(f, w, **base)
    assert {k: stored(w, draft)[k] for k in FAST} == FAST
    assert {r["key"] for r in draft["settings"]["linked"]} == set(FAST)
    draft = plan(f, w, **base, changes=dict(SAMPLE_STEPS=30))
    values = stored(w, draft)
    assert (values["SAMPLE_STEPS"], values["SAMPLE_CFG_SCALE"]) == ("30", "2")


@pytest.mark.parametrize(
    "off", [dict(FAMILY_TURBO_ON=False), dict(FAMILY_TURBO_STRENGTH=0)]
)
def test_turning_the_turbo_off_brings_full_previews(lab, off):
    f, w = lab
    f.turbo_file = True
    for base in ({}, of_run(f, w, **FAST)):
        values = stored(w, plan(f, w, **base, changes=off))
        assert (values["SAMPLE_STEPS"], values["SAMPLE_CFG_SCALE"]) == ("30", "4")


def test_a_runs_own_steps_stay_under_the_turbo(lab):
    f, w = lab
    f.turbo_file = True
    values = stored(w, plan(f, w, **of_run(f, w, SAMPLE_STEPS="30")))
    assert (values["SAMPLE_STEPS"], values["SAMPLE_CFG_SCALE"]) == ("30", "4")


TURBO = dict(FAMILY_TURBO_STRENGTH="0.6", **FAST)
OFF = dict(
    FAMILY_TURBO_ON=False,
    FAMILY_TURBO_STRENGTH="0",
    SAMPLE_STEPS="30",
    SAMPLE_CFG_SCALE="4",
)


@pytest.mark.parametrize("strength", ["0", 0, "", "-1"])
def test_turning_the_turbo_on_restores_its_strength(lab, strength):
    f, w = lab
    f.turbo_file = True
    base = of_run(f, w, **{**OFF, "FAMILY_TURBO_STRENGTH": strength})
    draft = plan(f, w, **base, changes=dict(FAMILY_TURBO_ON=True))
    linked = {r["key"]: r for r in draft["settings"]["linked"]}
    assert set(linked) == set(TURBO)
    assert linked["FAMILY_TURBO_STRENGTH"]["after"] == "0.6"
    values = started(f, w, draft)
    assert values["FAMILY_TURBO_ON"] is True
    assert {k: values[k] for k in TURBO} == TURBO


@pytest.mark.parametrize(
    "file, held, changes, strength",
    [
        (True, "0", dict(FAMILY_TURBO_ON=True, FAMILY_TURBO_STRENGTH=0), "0"),
        (True, "0", {}, "0"),
        (True, "0", dict(FAMILY_TURBO_ON=False), "0"),
        (False, "0", dict(FAMILY_TURBO_ON=True), "0"),
        (True, "0.8", dict(FAMILY_TURBO_ON=True), "0.8"),
    ],
)
def test_any_other_turbo_strength_stays(lab, file, held, changes, strength):
    f, w = lab
    f.turbo_file = file
    base = of_run(f, w, **{**OFF, "FAMILY_TURBO_STRENGTH": held})
    draft = plan(f, w, **base, changes=changes)
    assert "FAMILY_TURBO_STRENGTH" not in {
        r["key"] for r in draft["settings"]["linked"]
    }
    values = started(f, w, draft)
    assert values["FAMILY_TURBO_STRENGTH"] == strength
    steps = "8" if strength == "0.8" else "30"
    assert values["SAMPLE_STEPS"] == steps


def test_an_untouched_run_with_a_ticked_turbo_at_0_stays(lab):
    f, w = lab
    f.turbo_file = True
    draft = plan(f, w, **of_run(f, w, **{**OFF, "FAMILY_TURBO_ON": True}))
    assert not draft["settings"]["linked"]
    values = started(f, w, draft)
    assert (values["FAMILY_TURBO_STRENGTH"], values["SAMPLE_STEPS"]) == ("0", "30")


# -- F2, F3: nothing changes unseen


def test_a_difference_from_the_run_is_visible(lab):
    f, w = lab
    base = of_run(f, w)
    draft = plan(f, w, **base, changes=dict(MAX_TRAIN_EPOCHS=3, NETWORK_DIM=4))
    found = rows(draft)
    epochs, rank = found["MAX_TRAIN_EPOCHS"], found["NETWORK_DIM"]
    assert (epochs["before"], epochs["base"], epochs["after"]) == ("12", "20", "3")
    # Back at the model's default, so only the run's value shows that this is a change.
    assert (rank["before"], rank["base"], rank["after"]) == ("4", "16", "4")
    assert "base" not in found["LEARNING_RATE"] and "base" not in found["LORA_NAME"]
    assert "model's default, not the run's" in draft["settings_note"]
    draft = plan(f, w, changes=dict(MAX_TRAIN_EPOCHS=3))
    assert draft["settings_note"] == "before is the model's default."
    assert not [r for r in rows(draft).values() if "base" in r]


def test_a_linked_return_to_the_default_is_visible(lab):
    f, w = lab
    f.turbo_file = True
    draft = plan(f, w, **of_run(f, w, **FAST), changes=dict(FAMILY_TURBO_ON=False))
    linked = {r["key"]: r for r in draft["settings"]["linked"]}
    assert linked["SAMPLE_STEPS"]["base"] == "8"
    assert linked["SAMPLE_STEPS"]["after"] == "30"


def test_a_difference_from_the_preset_is_visible(lab):
    f, w = lab
    changes = dict(LEARNING_RATE="4e-4")
    draft = plan(f, w, base="preset", preset="Fast", changes=changes)
    assert rows(draft)["LEARNING_RATE"]["base"] == 0.001
    assert "preset's value" in draft["settings_note"]


def test_a_requested_default_is_listed_and_the_schedule_shown(lab):
    f, w = lab
    draft = plan(f, w, changes=dict(SAVE_EVERY_N_EPOCHS=1))
    (row,) = draft["settings"]["requested"]
    assert (row["key"], row["before"], row["after"]) == (
        "SAVE_EVERY_N_EPOCHS",
        "1",
        "1",
    )
    run = draft["will_run"]
    assert run["save_every_epochs"] == run["preview_every_epochs"] == "1"
    assert "save_until_epoch" not in run


# -- F5: what was dropped


def test_what_ends_as_it_was_is_not_dropped(lab):
    f, w = lab
    base = of_run(f, w, OPTIMIZER_TYPE="muon", OPTIMIZER_ARGS="momentum=0.95 mode=x")
    assert "OPTIMIZER_ARGS" in {d["key"] for d in plan(f, w, **base)["dropped"]}
    # The setup drops this text, and the request sets the very same again.
    own = "momentum=0.95 kind=fast"
    base = of_run(f, w, OPTIMIZER_ARGS=own)
    draft = plan(f, w, **base, changes=dict(OPTIMIZER_ARGS=own))
    assert "OPTIMIZER_ARGS" not in {d["key"] for d in draft["dropped"]}
    changes = dict(FAMILY_PEOPLE_MODE=MODE, FAMILY_DOP_CLASS="woman")
    run = dict(family="test", base="run", run=dop_run(f, w))
    dropped = {d["key"] for d in plan(f, w, **run, changes=changes)["dropped"]}
    assert not {"FAMILY_PEOPLE_MODE", "FAMILY_DOP", "FAMILY_DOP_CLASS"} & dropped
    assert "FAMILY_DOP_TRIGGER" in dropped


def test_hidden_boxes_the_run_did_not_use_are_not_listed(lab):
    f, w = lab
    run = dop_run(f, w)
    f.run_values.update(
        FAMILY_CONCEPT_COUNT="2 subjects", FAMILY_DOP_CLASS2="man", FAMILY_DOP=False
    )
    f.run_values["FAMILY_PEOPLE_MODE"] = "Off - a normal LoRA"
    draft = plan(f, w, family="test", base="run", run=run)
    dropped = {d["key"] for d in draft["dropped"]}
    hidden = {"FAMILY_CONCEPT_COUNT", "FAMILY_CONCEPT_DIR", "FAMILY_DOP_TRIGGER"}
    hidden |= {"FAMILY_DOP_CLASS", "FAMILY_DOP_CLASS2", "FAMILY_SUBJECT_KIND"}
    hidden |= {"FAMILY_MP_FACECROPS_FIRST", "FAMILY_DOP_TRIGGER2"}
    assert not hidden & dropped
    assert {"TRAIN_SUBFOLDERS", "SAMPLE_PROMPT", "FAMILY_REG_MULT"} <= dropped
    values = stored(w, draft)  # dropped all the same
    assert not values["FAMILY_DOP_CLASS2"] and not values["FAMILY_CONCEPT_DIR"]


# -- F6: the start plan speaks of the setup


def test_a_setups_start_plan_speaks_of_the_setup(lab):
    f, w = lab
    review = w.plan_training_start(setup=plan(f, w)["setup"])
    assert "setup's LoRA name" in review["checkpoints"]
    assert "form's" not in review["checkpoints"]
    f.words[f.dataset] = "zwxem"
    assert "form's LoRA name" in w.plan_training_start()["checkpoints"]
