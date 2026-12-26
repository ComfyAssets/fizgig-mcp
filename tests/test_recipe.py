"""What a run actually trained with, read from the LoRA file (synthetic metadata)."""

import json

import pytest
from settings_fake import COUNTS, MODES, PRIVATE_PROMPT, row
from test_training_settings import assert_private, desk  # noqa: F401  (a fixture)

from fizgig_mcp.recipe import effective, mismatches
from fizgig_mcp.settings_form import FormSchema

SECRET = "private-words"


def metadata(**change):
    """Upstream families/train.py metadata() and training_metadata() at 56dfb585."""
    features = dict(
        masked_training=False, face_boost=False, dop=True, regularisation_images=0
    )
    optimizer = dict(
        type="adamw8bit", learning_rate=2e-4, adaptive_lr=False, ema_decay=0.0
    )
    network = dict(type="lora", rank=4, alpha=4.0)
    spec = dict(
        family="test",
        network=network | change.pop("network", {}),
        optimizer=optimizer | change.pop("optimizer", {}),
        memory=dict(base_precision="int8"),
        training_features=features | change.pop("features", {}),
    )
    cfg = dict(
        epoch=20,
        epochs=20,
        steps=2440,
        max_steps=2440,
        base_precision="int8",
        base_model=f"{SECRET}.safetensors",
        dataset_layout=dict(dataset_01=dict(batch_size=1)),
        training_spec=spec,
    )
    return dict(
        {
            "modelspec.trigger_phrase": "zwxem",
            "modelspec.description": PRIVATE_PROMPT,
        },
        ss_seed=change.pop("seed", "42"),
        ss_batch_size_per_device="1",
        ss_gradient_accumulation_steps="1",
        fizgig_training_config=json.dumps(cfg | change),
    )


@pytest.fixture
def ran(desk):  # noqa: F811
    """A finished run whose recorded form asks for DOP, and whose file agrees."""
    f, w = desk
    f.meta = metadata()
    f.run_values.update(SEED="42", CAPTION_TRIGGER_WORD="zwxem", FAMILY_REG_ON=False)
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    return f, w, run, ck


def check_form(f, meta, **values):
    return mismatches(FormSchema(f.schema), f.run_values | values, effective(meta))


def test_inspect_lora_shows_the_effective_recipe(ran):
    f, w, _, ck = ran
    result = w.inspect_lora(ck)
    recipe = result["effective_recipe"]
    expected = dict(
        source="training record",
        dop=True,
        regularisation=False,
        regularisation_images=0,
        optimizer="adamw8bit",
        learning_rate=2e-4,
        adaptive_lr=False,
        network="lora",
        rank=4,
        alpha=4,
        base_precision="int8",
        epoch=20,
        epochs=20,
        steps=2440,
        max_steps=2440,
        batch=1,
        seed=42,
    )
    assert {k: recipe[k] for k in expected} == expected
    assert result["recorded_form"] == "compared" and result["warnings"] == []
    assert not f.posts
    assert SECRET not in json.dumps(result)
    assert_private(f, result)


def test_the_motivating_mismatch_is_flagged_in_both_tools(ran):
    f, w, run, ck = ran
    f.meta = metadata(features=dict(dop=False, regularisation_images=2396))
    f.run_values["FAMILY_REG_ON"] = True
    wanted = (
        "The run requested DOP on, but the file says DOP off: regularisation was on."
    )
    assert wanted in w.inspect_lora(ck)["warnings"]
    compared = w.plan_training_settings({}, base="run", run=run)
    assert compared["state"] == "comparison" and compared["plan_id"] is None
    assert wanted in compared["warnings"]
    assert compared["recorded_form"] == "compared"
    assert compared["effective_recipe"]["regularisation_images"] == 2396
    assert compared["effective_recipe"]["dop"] is False
    assert not f.writes
    assert_private(f, compared)


@pytest.mark.parametrize(
    ("meta", "values", "expected"),
    [
        (dict(), dict(), None),
        (
            dict(features=dict(dop=False)),
            dict(),
            "The run requested DOP on, but the file says DOP off.",
        ),
        (
            dict(features=dict(dop=False)),
            dict(FAMILY_MULTI_PERSON=True),
            "The run requested Isolation on, but the file says DOP off.",
        ),
        (
            dict(),
            dict(FAMILY_DOP=False),
            "The run requested DOP off, but the file says DOP on.",
        ),
        (
            dict(),
            dict(FAMILY_REG_ON=True, FAMILY_DOP=True),
            "The run requested regularisation on, but the file lists no regularisation "
            "pictures.",
        ),
        (
            dict(features=dict(regularisation_images=12)),
            dict(),
            "The run requested regularisation off, but the file lists 12 regularisation "
            "pictures.",
        ),
        (
            dict(optimizer=dict(type="adamw")),
            dict(OPTIMIZER_TYPE="automagic3"),
            "The run requested Optimizer Type automagic3, but the file says adamw.",
        ),
        (
            dict(network=dict(rank=16)),
            dict(NETWORK_DIM="4"),
            "The run requested Network Dim (Rank) 4, but the file says 16.",
        ),
        (
            dict(network=dict(alpha=1.0)),
            dict(NETWORK_ALPHA=4),
            "The run requested Network Alpha 4, but the file says 1.",
        ),
        (
            dict(),
            dict(LEARNING_RATE="1e-4"),
            "The run requested Learning Rate 0.0001, but the file says 0.0002.",
        ),
        (
            dict(epochs=70, epoch=70),
            dict(),
            "The run requested Max Train Epochs 20, but the file says 70.",
        ),
        (dict(), dict(SEED=43), "The run requested Seed 43, but the file says 42."),
        (dict(seed="1000000"), dict(SEED="1000000"), None),
        (
            dict(seed="1000000"),
            dict(SEED="1000001"),
            "The run requested Seed 1000001, but the file says 1000000.",
        ),
        (
            dict(),
            dict(FAMILY_PRECISION="Auto (recommended)"),
            "Family Precision was left on Auto: the run trained with int8.",
        ),
        (
            dict(),
            dict(FAMILY_PRECISION="bf16"),
            "The run requested Family Precision bf16, but the file says int8.",
        ),
        (dict(), dict(FAMILY_PRECISION="INT8"), None),
        (
            dict(),
            dict(BATCH_SIZE="4"),
            "The run requested Batch Size 4, but the file says 1: DOP and Isolation "
            "train one picture a step.",
        ),
        (
            dict(),
            dict(FACE_BOOST=True),
            "The run requested Face Boost on, but the file says off.",
        ),
    ],
)
def test_each_mismatch(ran, meta, values, expected):
    f, *_ = ran
    assert check_form(f, metadata(**meta), **values) == ([expected] if expected else [])


def adaptive(start=1.41421e-4, low=1e-4, high=2e-4):
    """A file trained with Adaptive LR, which starts at sqrt(min * max) upstream."""
    return metadata(
        optimizer=dict(
            learning_rate=start,
            adaptive_lr=True,
            adaptive_lr_min=low,
            adaptive_lr_max=high,
        )
    )


ADAPTIVE_FORM = dict(ADAPTIVE_LR=True, ADAPTIVE_LR_MIN="1e-4", LEARNING_RATE="4e-4")


def test_a_normal_adaptive_lr_run_has_no_warning(ran):
    f, *_ = ran
    assert effective(adaptive())["adaptive_lr"] == [1e-4, 2e-4]
    assert check_form(f, adaptive(), **ADAPTIVE_FORM) == []


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (
            1.9e-4,
            "Adaptive LR from 0.0001 to 0.0002 starts at 0.000141421, but the file says "
            "0.00019.",
        ),
        (
            4e-4,
            "Adaptive LR ran from 0.0001 to 0.0002, but the file says it started at "
            "0.0004, outside that range.",
        ),
        (
            5e-5,
            "Adaptive LR ran from 0.0001 to 0.0002, but the file says it started at "
            "5e-05, outside that range.",
        ),
    ],
)
def test_an_unexpected_adaptive_start_is_flagged(ran, start, expected):
    f, *_ = ran
    assert check_form(f, adaptive(start), **ADAPTIVE_FORM) == [expected]


@pytest.mark.parametrize(
    ("low", "high"),
    [(None, 2e-4), (-1e-4, 2e-4), (0, 2e-4), ("x", "y"), (1e300, 1e300)],
)
def test_unusable_adaptive_limits_do_not_break_the_check(ran, low, high):
    f, *_ = ran
    form = {k: v for k, v in ADAPTIVE_FORM.items() if k != "ADAPTIVE_LR_MIN"}
    found = check_form(f, adaptive(low=low, high=high), **form)
    assert all("starts at" not in x for x in found)


def test_an_adaptive_run_whose_file_does_not_say_so_ignores_the_hidden_box(ran):
    f, *_ = ran
    older = dict(ss_learning_rate="0.000141421")
    found = check_form(f, older, **ADAPTIVE_FORM)
    assert not [x for x in found if "Learning Rate" in x]


def test_adaptive_lr_on_one_side_only_is_flagged(ran):
    f, *_ = ran
    assert check_form(f, adaptive(), ADAPTIVE_LR=False, LEARNING_RATE="1e-4") == [
        "The run requested Adaptive Lr off, but the file says on.",
        "The run requested Learning Rate 0.0001, but Adaptive LR was on: the run started at "
        "0.000141421 and that box was ignored.",
    ]
    assert check_form(f, metadata(), ADAPTIVE_LR=True) == [
        "The run requested Adaptive Lr on, but the file says off."
    ]


@pytest.mark.parametrize(
    ("mode", "dop", "expected"),
    [
        (MODES[0], False, []),
        (
            MODES[0],
            True,
            ["The run requested DOP off, but the file says DOP on."],
        ),
        (MODES[1], True, []),
        (
            MODES[1],
            False,
            ["The run requested DOP on, but the file says DOP off."],
        ),
        (
            MODES[2],
            False,
            ["The run requested Isolation on, but the file says DOP off."],
        ),
    ],
)
def test_a_record_without_the_hidden_flags_is_read_from_the_card(
    ran, mode, dop, expected
):
    """Upstream drops the hidden flags for a new folder and saves only the visible choice."""
    f, w, _, ck = ran
    for hidden in ("FAMILY_DOP", "FAMILY_MULTI_PERSON"):
        f.run_values.pop(hidden, None)
    f.run_values["FAMILY_PEOPLE_MODE"] = mode
    f.meta = metadata(features=dict(dop=dop))
    assert w.inspect_lora(ck)["warnings"] == expected


def test_several_subjects_are_read_from_the_card_without_the_hidden_flags(ran):
    f, w, _, ck = ran
    f.run_values.update(FAMILY_SUBJECTS=COUNTS[1], CAPTION_TRIGGER_WORD="othertoken")
    assert "FAMILY_MULTICONCEPT" not in f.run_values
    assert w.inspect_lora(ck)["warnings"] == []


def test_lokr_is_not_compared_by_rank(ran):
    f, *_ = ran
    meta = metadata(network=dict(type="lokr", rank=16, lokr_factor=8))
    recipe = effective(meta)
    assert recipe["network"] == "lokr" and recipe["lokr_factor"] == 8
    assert recipe["rank"] is None and recipe["alpha"] is None
    assert check_form(f, meta, NETWORK_DIM="4") == []


LORA, LOKR = "LoRA (standard)", "LoKR (Kronecker)"


@pytest.mark.parametrize(
    ("asked", "factor", "network", "expected"),
    [
        (LOKR, "8", dict(type="lokr", lokr_factor=8), []),
        (
            LOKR,
            "4",
            dict(type="lokr", lokr_factor=8),
            ["The run requested LoKR Factor 4, but the file says 8."],
        ),
        (
            LORA,
            "4",
            dict(type="lokr", lokr_factor=8),
            ["The run requested Network Type lora, but the file says lokr."],
        ),
        # The rank boxes are hidden with LoKR, so only the type is compared.
        (
            LOKR,
            "8",
            dict(type="lora", rank=16),
            ["The run requested Network Type lokr, but the file says lora."],
        ),
        (LORA, "4", dict(type="lora"), []),
        ("a type this adapter does not know", "4", dict(type="lora"), []),
    ],
)
def test_network_type_and_lokr_factor(ran, asked, factor, network, expected):
    f, *_ = ran
    f.schema["sections"][1]["rows"] += [
        row("NETWORK_TYPE", "choice", LORA, [LORA, LOKR]),
        row("LOKR_FACTOR", default="8", label="LoKR Factor"),
    ]
    values = dict(NETWORK_TYPE=asked, LOKR_FACTOR=factor, NETWORK_DIM="4")
    assert check_form(f, metadata(network=network), **values) == expected


def test_precision_falls_back_to_the_training_spec():
    assert effective(metadata(base_precision=None))["base_precision"] == "int8"


def test_a_short_run_ema_that_was_off_is_flagged(ran):
    f, *_ = ran
    f.schema["sections"][1]["rows"].append(
        row("FAMILY_EMA", "choice", "Off", label="EMA")
    )
    asked = dict(FAMILY_EMA="Short run (window = ¼ of the run)")
    assert check_form(f, metadata(), **asked) == [
        "The run requested EMA on, but the file says off."
    ]
    on = metadata(optimizer=dict(ema_decay=0.97))
    assert check_form(f, on, **asked) == []
    assert check_form(f, metadata(optimizer=dict(ema_decay=None)), **asked) == []


def test_large_seeds_are_read_and_compared_exactly(ran):
    f, *_ = ran
    meta = metadata(seed="9007199254740993")
    assert effective(meta)["seed"] == 9007199254740993
    assert check_form(f, meta, SEED="9007199254740993") == []
    assert check_form(f, meta, SEED="9007199254740992") == [
        "The run requested Seed 9007199254740992, but the file says 9007199254740993."
    ]


def test_a_setting_the_model_does_not_offer_is_not_compared(ran):
    f, *_ = ran
    assert check_form(f, metadata(), FAMILY_EMA="0.98 (recommended)") == []


def test_adaptive_limits_and_optional_settings_are_compared(ran):
    f, *_ = ran
    f.schema["sections"][1]["rows"] += [
        row("ADAPTIVE_LR_MAX", "choice", "2e-4", ["2e-4", "4e-4"]),
        row("FAMILY_EMA", "choice", "Off", label="EMA"),
        row("MASKED_TRAINING", "check", False),
    ]
    optimizer = dict(
        learning_rate=2e-4,
        adaptive_lr=True,
        adaptive_lr_min=1e-4,
        adaptive_lr_max=4e-4,
        ema_decay=0.98,
    )
    meta = metadata(optimizer=optimizer)
    asked = dict(
        ADAPTIVE_LR=True, ADAPTIVE_LR_MIN="1e-4", ADAPTIVE_LR_MAX="4e-4 (tested)"
    )
    assert check_form(f, meta, FAMILY_EMA="0.98 (recommended)", **asked) == []
    assert check_form(f, meta, FAMILY_EMA="Short run (window)", **asked) == []
    asked |= dict(ADAPTIVE_LR_MAX="2e-4", MASKED_TRAINING=True, FAMILY_EMA="Off")
    assert check_form(f, meta, **asked) == [
        "The run requested Adaptive Lr Max 0.0002, but the file says 0.0004.",
        "The run requested Masked Training on, but the file says off.",
        "The run requested EMA 0, but the file says 0.98.",
    ]


@pytest.mark.parametrize(
    ("label", "ran_with", "flagged"),
    [
        ("4-bit · fits smaller cards", "nf4", False),
        ("4-bit HQQ · lower error than 4-bit, slower", "hqq", False),
        ("4-bit HQQ · lower error than 4-bit, slower", "nf4", True),
        ("As the file (bf16 or fp8)", "bf16", False),
        ("a label this adapter does not know", "bf16", False),
    ],
)
def test_precision_labels(ran, label, ran_with, flagged):
    f, *_ = ran
    meta = metadata(base_precision=ran_with)
    assert bool(check_form(f, meta, FAMILY_PRECISION=label)) is flagged


def test_automatic_batch_size_is_reported(ran):
    f, *_ = ran
    assert check_form(f, metadata(), BATCH_SIZE="Auto") == [
        "Batch Size was left on Auto: the run trained with 1."
    ]


def test_an_own_metadata_trigger_is_not_a_replacement(ran):
    f, w, _, ck = ran
    f.run_values.update(
        CAPTION_TRIGGER_WORD="othertoken", METADATA_TRIGGER_PHRASE="zwxem"
    )
    assert w.inspect_lora(ck)["warnings"] == []


def test_a_replaced_trigger_word_is_flagged_without_the_word(ran):
    f, w, _, ck = ran
    f.run_values["CAPTION_TRIGGER_WORD"] = "othertoken"
    result = w.inspect_lora(ck)
    assert result["warnings"] == [
        "The trigger word in the file differs from the recorded form's. The training "
        "folder's word may have replaced it."
    ]
    assert "othertoken" not in json.dumps(result)
    assert_private(f, result)


def test_an_older_file_says_what_it_does_not_record(ran):
    f, w, _, ck = ran
    f.meta = dict(
        ss_network_dim="4",
        ss_network_alpha="4.0",
        ss_learning_rate="0.0002",
        ss_fizgig_reg_images="2396",
        ss_epoch="20",
    )
    f.run_values["FAMILY_REG_ON"] = True
    result = w.inspect_lora(ck)
    recipe = result["effective_recipe"]
    assert recipe["source"] == "basic metadata" and recipe["dop"] is None
    assert recipe["regularisation_images"] == 2396 and recipe["rank"] == 4
    assert result["warnings"] == [
        "The file has no Fizgig training record, so DOP, optimizer and precision "
        "cannot be confirmed."
    ]


@pytest.mark.parametrize(
    "raw",
    ["{", "[]", "null", "[" * 100_000, '{"training_spec": 3}', 7, None, "x" * 2**20],
)
def test_a_malformed_record_is_read_as_missing(raw):
    recipe = effective(dict(fizgig_training_config=raw, ss_seed="nan"))
    assert recipe["dop"] is None and recipe["seed"] is None


def test_hostile_metadata_never_reaches_the_reply(ran):
    f, w, _, ck = ran
    f.meta = metadata(
        optimizer=dict(type=f"/home/{SECRET}/x", learning_rate=float("inf")),
        network=dict(type=[SECRET], rank=SECRET),
        features=dict(dop=SECRET),
        base_precision=f"{SECRET} {PRIVATE_PROMPT}",
        epochs=SECRET,
    )
    f.run_values.update(OPTIMIZER_TYPE=f"/home/{SECRET}", NETWORK_DIM=SECRET)
    result = w.inspect_lora(ck)
    recipe = result["effective_recipe"]
    assert recipe["optimizer"] == "hidden" and recipe["learning_rate"] is None
    assert recipe["dop"] is None and recipe["rank"] is None
    assert SECRET not in json.dumps(result, allow_nan=False)
    assert_private(f, result)


def test_a_file_a_later_run_owns_is_not_compared(ran):
    f, w, run, ck = ran
    f.run_values["FAMILY_DOP"] = False
    f.later_runs = [
        dict(
            id="run02",
            output_dir=str(f.root),
            image_folder=f.dataset,
            family="test",
            lora="subject",
            result="finished",
            values={},
        )
    ]
    result = w.inspect_lora(ck)
    assert result["effective_recipe"]["dop"] is True and result["warnings"] == []
    assert "newer run" in result["recorded_form"]
    compared = w.plan_training_settings({}, base="run", run=run)
    assert compared["effective_recipe"] is None
    assert "newer run" in compared["recorded_form"]


def test_a_library_lora_has_no_recorded_form(ran):
    f, w, *_ = ran
    ck = w.list_checkpoints(library="local")["items"][0]["checkpoint"]
    result = w.inspect_lora(ck)
    assert result["effective_recipe"]["dop"] is True
    assert "no training run" in result["recorded_form"] and result["warnings"] == []


def test_a_run_of_another_kind_is_not_compared(ran):
    f, w, _, ck = ran
    f.run_values.update(FAMILY_KIND="Slider", FAMILY_DOP=False)
    result = w.inspect_lora(ck)
    assert "Standard LoRA" in result["recorded_form"] and result["warnings"] == []


def test_a_run_that_stopped_early_is_flagged_in_the_comparison_only(ran):
    f, w, run, ck = ran
    f.meta = metadata(epoch=13)
    assert w.inspect_lora(ck)["warnings"] == []
    compared = w.plan_training_settings({}, base="run", run=run)
    assert "The run's newest file is from epoch 13 of 20." in compared["warnings"]


def test_a_run_without_files_still_compares(ran):
    f, w, run, _ = ran
    f.path.unlink()
    compared = w.plan_training_settings({}, base="run", run=run)
    assert compared["state"] == "comparison" and compared["effective_recipe"] is None
    assert "no saved LoRA" in compared["recorded_form"]
    assert compared["checkpoint"] is None


def test_planning_from_a_run_does_not_read_the_file(ran):
    f, w, run, _ = ran
    f.gets.clear()
    plan = w.plan_training_settings({"MAX_TRAIN_EPOCHS": 18}, base="run", run=run)
    assert plan["plan_id"] and "effective_recipe" not in plan
    assert "metadata" not in f.gets
