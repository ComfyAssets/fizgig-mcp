"""Pure scoring rules of the trigger test. Numbers follow the recorded v3-A pattern, all synthetic."""

import pytest

from fizgig_mcp.trigger_score import (
    choose_epoch,
    epochs_ordered,
    following,
    judge,
    overall,
    separation_limit,
)


@pytest.mark.parametrize(
    ("values", "limit", "above", "expected"),
    [
        ([23.64, 31.39], 25, True, "inconclusive"),  # one seed inside the margin
        ([16.33, 23.96], 25, True, "fail"),
        ([41.32, 40.12], 40, True, "inconclusive"),
        ([28.85, 29.29], 40, True, "fail"),
        ([46.0, 47.0], 40, True, "pass"),
        ([22.23, 24.32], 10, False, "fail"),
        ([4.0, -2.0], 10, False, "pass"),
        ([4.0, 12.0], 10, False, "inconclusive"),
        ([4.0, None], 10, False, "unavailable"),
        ([], 10, False, "unavailable"),
    ],
)
def test_judge_requires_every_seed_to_clear_the_margin(values, limit, above, expected):
    assert judge(values, limit, above=above, margin=5) == expected


def test_judge_fails_on_a_clear_miss_even_when_another_seed_is_missing():
    assert judge([None, 60.0], 10, above=False, margin=5) == "fail"


def test_judge_without_margin_accepts_likeness_exactly_at_the_limit():
    assert judge([63.94, 64.6], 63.94, above=True, margin=0) == "pass"
    assert judge([63.93, 70.0], 63.94, above=True, margin=0) == "fail"


def test_separation_limit_depends_on_the_stage():
    assert (separation_limit("early"), separation_limit("late")) == (25, 40)


def images(*rows):
    return [
        dict(scene=scene, seed=seed, verdict=verdict, base=base)
        for scene, seed, verdict, base in rows
    ]


def eight(misses=(), base_misses=(), unclear=()):
    cells = [(s, n) for s in ("clothing", "hair", "lighting", "style") for n in (1, 2)]
    return images(
        *(
            (
                s,
                n,
                "misses"
                if (s, n) in misses
                else "unclear"
                if (s, n) in unclear
                else "follows",
                "misses" if (s, n) in base_misses else "follows",
            )
            for s, n in cells
        )
    )


def test_following_passes_with_one_miss_in_eight():
    result = following(eight(misses=[("hair", 1)]))
    assert result["status"] == "pass"
    assert (result["follows"], result["judged"], result["required"]) == (7, 8, 7)


def test_following_fails_with_two_misses():
    assert following(eight(misses=[("hair", 1), ("style", 2)]))["status"] == "fail"


def test_following_fails_when_one_scene_misses_on_every_seed():
    result = following(eight(misses=[("hair", 1), ("hair", 2)]))
    assert result["status"] == "fail" and result["failed_scenes"] == ["hair"]


def test_following_leaves_out_images_the_base_also_misses():
    result = following(
        eight(
            misses=[("style", 1), ("style", 2)],
            base_misses=[("style", 1), ("style", 2)],
        )
    )
    assert result["status"] == "pass" and result["judged"] == 6
    assert result["left_out"] == 2


def test_following_is_inconclusive_with_fewer_than_six_usable_images():
    gone = [("style", 1), ("style", 2), ("hair", 1)]
    assert following(eight(base_misses=gone))["status"] == "inconclusive"


def test_following_counts_unclear_images_as_unresolved_rather_than_misses():
    unclear = following(eight(unclear=[("hair", 1), ("style", 1)]))
    assert unclear["status"] == "inconclusive"
    assert following(eight(unclear=[("hair", 1)]))["status"] == "pass"


def test_following_reports_missing_reviews_as_not_judged():
    rows = [dict(r, verdict="unreviewed") for r in eight()]
    assert following(rows)["status"] == "not_judged"


def test_overall_fails_on_any_gate_and_names_what_is_missing():
    assert overall(dict(a="pass", b="fail", c="unavailable")) == ("fail", ["c"])
    assert overall(dict(a="pass", b="inconclusive")) == ("inconclusive", ["b"])
    assert overall(dict(a="pass", b="not_judged")) == ("inconclusive", ["b"])
    assert overall(dict(a="pass", b="pass")) == ("pass", [])
    assert overall({}) == ("inconclusive", [])


def test_overall_never_passes_with_anything_missing():
    missing = ["scene style, seed 1"]
    assert overall(dict(a="pass"), missing) == ("inconclusive", [])
    assert overall(dict(a="fail"), missing) == ("fail", [])


def pairs(person, klass=None):
    rows = dict(person=person, **({"class": klass} if klass else {}))
    return {(s, n): v for s, values in rows.items() for n, v in enumerate(values, 1)}


def epoch(number, verdict, likeness, complete=True):
    if isinstance(likeness, list):
        likeness = pairs(likeness)
    return dict(
        candidate=number,
        epoch=number,
        verdict=verdict,
        likeness=likeness,
        complete=complete,
    )


def choose(rows, comparable=True, ordered=True):
    return choose_epoch(rows, comparable=comparable, ordered=ordered)


def test_choose_epoch_takes_the_best_likeness_that_does_not_fail():
    rows = [
        epoch(13, "pass", [50, 51]),
        epoch(51, "pass", [66, 67]),
        epoch(70, "fail", [80, 81]),
    ]
    picked = choose(rows)
    assert picked["epoch"] == 51 and picked["provisional"] is False


def test_choose_epoch_prefers_the_earlier_epoch_when_seeds_overlap():
    rows = [epoch(51, "pass", [66, 67]), epoch(39, "pass", [64, 68])]
    picked = choose(rows)
    assert picked["epoch"] == 39 and "earlier" in picked["reason"]


def test_choose_epoch_ignores_the_distance_between_scenes():
    """Every pair gains 15 points and seeds differ by 1. Scenes sit 20 points apart."""
    rows = [
        epoch(13, "pass", pairs([45, 46], [65, 66])),
        epoch(51, "pass", pairs([60, 61], [80, 81])),
    ]
    assert choose(rows)["epoch"] == 51


def test_choose_epoch_needs_every_scene_within_its_own_spread():
    rows = [
        epoch(13, "pass", pairs([60, 70], [65, 66])),
        epoch(51, "pass", pairs([61, 71], [75, 76])),
    ]
    assert choose(rows)["epoch"] == 51  # person overlaps, the class scene does not


def test_choose_epoch_is_withheld_for_unlike_or_failed_candidates():
    rows = [epoch(13, "pass", [50, 51]), epoch(51, "pass", [66, 67])]
    assert choose(rows, comparable=False)["epoch"] is None
    failed = [epoch(13, "fail", [50, 51]), epoch(51, "fail", [66, 67])]
    assert choose(failed)["epoch"] is None


def test_choose_epoch_is_provisional_until_the_winner_passes():
    rows = [epoch(13, "pass", [50, 51]), epoch(51, "inconclusive", [66, 67])]
    assert choose(rows)["provisional"] is True


@pytest.mark.parametrize(
    "other",
    [
        epoch(51, "inconclusive", [None, 67], complete=False),
        epoch(51, "fail", [40, 41], complete=False),
        epoch(51, "inconclusive", [None, 67]),  # finished, but no face was found
    ],
)
def test_choose_epoch_is_provisional_while_the_other_checkpoint_is_open(other):
    picked = choose([epoch(13, "pass", [50, 51]), other])
    assert picked["epoch"] == 13 and picked["provisional"] is True
    assert "other checkpoint" in picked["reason"]


def test_choose_epoch_has_no_epoch_rule_for_unordered_candidates():
    rows = [epoch(13, "pass", [64, 68]), epoch(51, "pass", [66, 67])]
    picked = choose(rows, ordered=False)
    assert picked["epoch"] == 51 and picked["provisional"] is True
    assert "earlier" not in picked["reason"] and "spread" in picked["reason"]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (("run-a", 13), ("run-a", 51), True),
        (("run-a", 51), ("run-a", 13), True),
        (("run-a", 13), ("run-b", 51), False),
        (("run-a", 51), ("run-a", 51), False),
        (("run-a", 13), ("run-a", None), False),
        ((None, 13), (None, 51), False),
    ],
)
def test_epochs_are_ordered_only_within_one_run(first, second, expected):
    rows = [dict(run=run, epoch=number) for run, number in (first, second)]
    assert epochs_ordered(rows) is expected
