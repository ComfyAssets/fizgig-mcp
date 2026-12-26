"""Preview-quality block from a run's saved values. Synthetic records only."""

import pytest

from fizgig_mcp.preview_quality import preview_quality


def record(family, **values):
    return dict(family=family, values=values)


def test_moss_turbo_from_saved_values():
    q = preview_quality(
        record(
            "moss_image",
            FAMILY_TURBO_ON=True,
            FAMILY_TURBO_STRENGTH="0.6",
            SAMPLE_STEPS="8",
            SAMPLE_CFG_SCALE="2",
        )
    )
    assert q["turbo"] is True
    assert q["turbo_strength"] == 0.6
    assert q["steps"] == 8 and q["cfg"] == 2.0
    assert q["conclusive"] is False
    assert "full quality" in q["note"]


def test_krea_turbo_without_a_tick():
    q = preview_quality(
        record(
            "krea2",
            FAMILY_TURBO_STRENGTH="0.7",
            SAMPLE_STEPS="10",
            SAMPLE_CFG_SCALE="1.0",
        )
    )
    assert (q["turbo"], q["turbo_strength"], q["steps"], q["cfg"]) == (
        True,
        0.7,
        10,
        1.0,
    )
    assert q["conclusive"] is False


def test_blank_strength_uses_the_family_default():
    q = preview_quality(record("krea2", FAMILY_TURBO_STRENGTH=""))
    assert q["turbo"] is True and q["turbo_strength"] == 0.7
    assert q["steps"] is None and q["cfg"] is None


@pytest.mark.parametrize("tick", [False, "false", "0", "off"])
def test_moss_tick_off_means_no_turbo(tick):
    q = preview_quality(
        record(
            "moss_image",
            FAMILY_TURBO_ON=tick,
            FAMILY_TURBO_STRENGTH="0.6",
            SAMPLE_STEPS="30",
            SAMPLE_CFG_SCALE="4",
        )
    )
    assert q["turbo"] is False and q["turbo_strength"] == 0
    assert q["conclusive"] is True


def test_tick_is_ignored_on_families_without_one():
    q = preview_quality(
        record("krea2", FAMILY_TURBO_ON=False, FAMILY_TURBO_STRENGTH="0.7")
    )
    assert q["turbo"] is True


def test_zero_strength_means_no_turbo():
    q = preview_quality(record("krea2", FAMILY_TURBO_STRENGTH="0"))
    assert q["turbo"] is False and q["conclusive"] is True


def test_pace_families_read_the_pace():
    q = preview_quality(
        record("minimax", FAMILY_TURBO_PACE="50", FAMILY_TURBO_STEPS="6")
    )
    assert q["turbo"] is True and q["turbo_strength"] == 0.5 and q["steps"] == 6


@pytest.mark.parametrize(
    "rec",
    [
        record("mystery"),
        record("krea2", FAMILY_TURBO_STRENGTH="fast"),
        record("krea2", FAMILY_TURBO_STRENGTH="nan"),
        record("minimax"),
        dict(values="not a mapping"),
        None,
        {},
    ],
)
def test_unknown_state_is_unknown_and_inconclusive(rec):
    q = preview_quality(rec)
    assert q["turbo"] is None and q["turbo_strength"] is None
    assert q["conclusive"] is False
    assert "unknown" in q["note"].lower()


def test_bad_steps_and_cfg_stay_unknown():
    q = preview_quality(
        record(
            "krea2",
            FAMILY_TURBO_STRENGTH="0.7",
            SAMPLE_STEPS="8,5",
            SAMPLE_CFG_SCALE="inf",
        )
    )
    assert q["steps"] is None and q["cfg"] is None


def test_previews_off_is_reported():
    q = preview_quality(
        record("krea2", SAMPLE_ENABLED=False, FAMILY_TURBO_STRENGTH="0.7")
    )
    assert q["previews_enabled"] is False
    assert q["conclusive"] is False


def test_upstream_family_keys_and_defaults():
    assert (
        preview_quality(record("qwen_image21", SAMPLE_CHECKPOINT=False))[
            "turbo_strength"
        ]
        == 1.0
    )
    assert (
        preview_quality(record("anima", SAMPLE_CHECKPOINT=False))["turbo_strength"]
        == 1.0
    )
    q = preview_quality(record("minimax", FAMILY_TURBO_PACE=""))
    assert (q["turbo"], q["turbo_strength"]) == (True, 0.75)
    assert preview_quality(record("minimax", FAMILY_TURBO_PACE="abc"))["turbo"] is None


def test_distilled_preview_checkpoint_is_not_conclusive():
    q = preview_quality(record("zimage_base", FAMILY_TURBO_STRENGTH="0"))
    assert q["turbo"] is True and q["conclusive"] is False
    q = preview_quality(
        record("klein", FAMILY_TURBO_STRENGTH="0", SAMPLE_CHECKPOINT=False)
    )
    assert q["turbo"] is False and q["conclusive"] is True
    q = preview_quality(record("moss_image", FAMILY_TURBO_ON=False))
    assert q["conclusive"] is True
    q = preview_quality(
        record("moss_image", FAMILY_TURBO_ON=False, SAMPLE_CHECKPOINT=True)
    )
    assert q["conclusive"] is False
