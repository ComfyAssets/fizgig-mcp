"""A saved setting keeps the JSON type Fizgig's form already holds for it (synthetic)."""

import copy

import pytest
from settings_fake import FORBIDDEN
from test_training_settings import desk, finish, rows  # noqa: F401  (desk is a fixture)

from fizgig_mcp.settings_form import number


def typed(value):
    return type(value), value


@pytest.fixture
def form(desk):  # noqa: F811
    f, w = desk
    f.saved.update(FAMILY_REG_ON=False)
    return f, w


@pytest.mark.parametrize(
    ("key", "saved", "asked", "stored"),
    [
        ("SEED", 42, 43, 43),
        ("SEED", 42, "43", 43),
        ("SEED", 42, 43.0, 43),
        ("SEED", 42, "9007199254740993", 9007199254740993),
        ("SEED", 9007199254740992, "9007199254740993", 9007199254740993),
        ("SEED", 42, "9007199254740993.0", 9007199254740993),
        ("SEED", 42, "9007199254740992.5", "9007199254740992.5"),
        ("SEED", 9007199254740992, "9007199254740992.5", "9007199254740992.5"),
        ("SEED", 42.0, "9007199254740993", "9007199254740993"),
        ("SEED", "42", 43, "43"),
        ("LEARNING_RATE", 0.0004, 0.0002, 0.0002),
        ("LEARNING_RATE", 0.0004, "2e-4", 0.0002),
        ("LEARNING_RATE", 0.0004, 1, 1.0),
        ("LEARNING_RATE", "4e-4", 0.0002, "0.0002"),
        ("LORA_NAME", "2024", "2025", "2025"),
        ("LORA_NAME", "2024", 2025, "2025"),
        # A number the saved type cannot hold stays as the page would write it.
        ("MAX_TRAIN_EPOCHS", 12, 12.5, "12.5"),
        # A name that only looks like a number keeps its spelling.
        ("LORA_NAME", 7, "007", "007"),
        # A choice is written exactly as Fizgig offers it.
        ("ADAPTIVE_LR_MIN", 1e-05, 0.00005, "5e-5"),
    ],
)
def test_a_requested_number_keeps_the_saved_type(form, key, saved, asked, stored):
    f, w = form
    f.saved[key] = saved
    plan = w.plan_training_settings({key: asked})
    assert finish(w, plan["plan_id"])["state"] == "complete"
    assert typed(f.saved[key]) == typed(stored)


def test_an_unsaved_field_takes_the_default_type(form):
    f, w = form
    next(
        r for s in f.schema["sections"] for r in s["rows"] if r["key"] == "SEED"
    ).update(default=42)
    assert "SEED" not in f.saved
    finish(w, w.plan_training_settings({"SEED": "43"})["plan_id"])
    assert typed(f.saved["SEED"]) == (int, 43)


def test_untouched_fields_keep_their_types(form):
    f, w = form
    f.saved.update(SEED=42, LEARNING_RATE=0.0004, MAX_TRAIN_EPOCHS="12", LORA_NAME="7")
    before = copy.deepcopy(f.saved)
    finish(w, w.plan_training_settings({"SEED": 43})["plan_id"])
    for key in before.keys() - {"SEED"}:
        assert typed(f.saved[key]) == typed(before[key]), key
    assert FORBIDDEN.isdisjoint(p for p, _ in f.posts)


def test_a_run_holding_equal_numbers_does_not_change_their_type(form):
    f, w = form
    f.saved.update(SEED=42, MAX_TRAIN_EPOCHS=20)
    f.run_values.update(SEED="42", MAX_TRAIN_EPOCHS="20")
    run = w.list_runs()["runs"][0]["run"]
    compared = w.plan_training_settings({}, base="run", run=run)
    assert {"SEED", "MAX_TRAIN_EPOCHS"}.isdisjoint(rows(compared, "from_base"))
    plan = w.plan_training_settings({"MAX_TRAIN_EPOCHS": 20}, base="run", run=run)
    finish(w, plan["plan_id"])
    assert typed(f.saved["SEED"]) == (int, 42)
    assert typed(f.saved["MAX_TRAIN_EPOCHS"]) == (int, 20)


def test_a_preset_holding_equal_numbers_does_not_change_their_type(form):
    f, w = form
    f.saved.update(SEED=42, MAX_TRAIN_EPOCHS=20)
    f.upstream_presets["Same"] = dict(SEED="42", MAX_TRAIN_EPOCHS="20", NETWORK_DIM="8")
    plan = w.plan_training_settings({}, base="preset", preset="Same")
    assert set(rows(plan, "from_base")) == {"NETWORK_DIM"}
    finish(w, plan["plan_id"])
    assert typed(f.saved["SEED"]) == (int, 42)
    assert typed(f.saved["MAX_TRAIN_EPOCHS"]) == (int, 20)


@pytest.mark.parametrize(
    "value", ["1e-999999999", "1e-" + "9" * 30, "1_0", " 4e-4 ", "-0.0", 10**400]
)
def test_unusual_numbers_are_read_without_error(value):
    found = number(value)
    assert found is None or found == float(value)


def test_undo_restores_the_exact_type(form):
    f, w = form
    f.saved.update(SEED="42", LEARNING_RATE=0.0004)
    done = finish(w, w.plan_training_settings({"SEED": 43})["plan_id"])
    f.saved["LEARNING_RATE"] = "4e-4"  # a page rewrote it meanwhile
    undo = w.plan_training_settings({}, base="undo", experiment=done["experiment_id"])
    finish(w, undo["plan_id"])
    assert typed(f.saved["SEED"]) == (str, "42")
    assert typed(f.saved["LEARNING_RATE"]) == (float, 0.0004)
