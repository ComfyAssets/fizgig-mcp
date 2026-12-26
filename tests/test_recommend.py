"""Recommendation checks. Synthetic numbers shaped like the recorded Profiler cases."""

import html

import pytest

from fizgig_mcp.recommend import hypothesis_verdict, label_claim, left_out_blocks, runs

GAIN = dict(trigger=0.6, **{"class": 0.4})


def cut(bleed, like, problems=(), gain=GAIN):
    return label_claim(bleed, like, gain, list(problems))


def test_blocks_that_only_cost_likeness_contradict_the_advice():
    result = cut(0.02, 0.39)  # the 6-11 case: advised, but no bleed cut
    assert result["label"] == "contradicted"
    assert result["likeness_loss_percent"] == 39 and result["bleed_cut_percent"] == 2


@pytest.mark.parametrize("bleed", [0.81, 0.66, 0.38])
def test_blocks_that_cut_bleed_and_keep_likeness_support_the_advice(bleed):
    assert cut(bleed, 0.03)["label"] == "supported"  # the 29, 30 and 31 cases


@pytest.mark.parametrize(
    ("bleed", "like"),
    [(0.05, 0.05), (0.40, 0.20), (None, 0.1), (0.5, None), (0.11, 0.09)],
)
def test_noise_trade_offs_and_missing_scores_stay_uncertain(bleed, like):
    assert cut(bleed, like)["label"] == "uncertain"


def test_untrusted_evidence_is_never_supported_or_contradicted():
    for pair in ((0.8, 0.0), (0.0, 0.5)):
        result = cut(*pair, problems=["Single seed. Retest on other seeds."])
        assert result["label"] == "uncertain" and "Single seed" in result["reason"]


def cell(label, like, bleed, dot=""):
    def row(cls, name, x):
        if x is None:
            return ""
        text = (
            f"{name} drops by {100 * x:.0f}%"
            if x >= 0.1
            else f"{name} rises by {-100 * x:.0f}%"
            if x <= -0.1
            else f"{name} about the same"
        )
        bar = '<div class="bar"><i style="width:9%;background:#fff"></i></div>'
        return f'<span class="{cls}">{text}</span>' + (bar if x >= 0.1 else "")

    return (
        f'<div class="cell"><img src="data:image/jpeg;base64,AA"><b>{dot}Without '
        f'{html.escape(label)}</b><div class="bars"><span class="cc">Picture changes by 5%</span>'
        f"{row('lc', 'Likeness', like)}{row('bc', 'Bleed', bleed)}</div></div>"
    )


def page(groups, blocks):
    dot = '<span style="color:#70AD47">● </span>'
    return (
        '<div class="card"><h2>Each group left out</h2><p class="lead">x</p><div class="grid">'
        + "".join(cell(*g) for g in groups)
        + '</div></div><div class="card"><h2>Each block left out</h2><p class="lead">x</p>'
        + '<div class="grid">'
        + "".join(cell(*b, dot=dot) for b in blocks)
        + '</div></div><div class="card"><h2>How much rank this LoRA uses</h2></div>'
    )


GROUP = dict(
    label="Block 24-29",
    left_out={"trigger": {"score": 0.02}, "class": {"score": 0.7}},
)
LABELS = {"Block 28": "b28", "Block 29": "b29"}


def test_single_block_results_are_read_from_the_report():
    text = page(
        [("Block 24-29", 0.02, 0.7)],
        [("Block 28", 0.2, -0.12), ("Block 29", 0.03, 0.81)],
    )
    assert left_out_blocks(text, [GROUP], LABELS) == {
        "b28": dict(likeness_loss=(0.2, 0.2), bleed_cut=(-0.12, -0.12)),
        "b29": dict(likeness_loss=(-0.1, 0.1), bleed_cut=(0.81, 0.81)),
    }


def test_single_block_results_are_dropped_when_group_rows_disagree_with_the_json():
    text = page([("Block 24-29", 0.02, 0.4)], [("Block 29", 0.03, 0.81)])
    assert left_out_blocks(text, [GROUP], LABELS) is None


def test_single_block_results_are_dropped_for_unknown_labels_or_no_section():
    text = page([("Block 24-29", 0.02, 0.7)], [("Block 99", 0.03, 0.81)])
    assert left_out_blocks(text, [GROUP], LABELS) is None
    assert left_out_blocks("", [GROUP], LABELS) is None


def single_rows(text):
    return left_out_blocks(text, [GROUP], LABELS)


TWO = page(
    [("Block 24-29", 0.02, 0.7)], [("Block 28", 0.2, 0.3), ("Block 29", 0.03, 0.81)]
)
HEAD = "<h2>Each block left out</h2>"
BAR = '<div class="bar"><i style="width:9%;background:#fff"></i></div>'
LOST = '<span class="lc">Likeness drops by 20%</span>'
CUT = '<span class="bc">Bleed drops by 30%</span>'


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # The next block's numbers must never land on the block before it.
        ("Without Block 29", "Minus Block 29"),
        ("</span>Without Block 29</b>", "</span>Without <i>Block 29</i></b>"),
        (LOST, LOST + BAR + LOST),
        (CUT, CUT + BAR + '<span class="bc">Bleed drops by 90%</span>'),
        (LOST + BAR, ""),
        (CUT + BAR, ""),
        (LOST, '<span class="lc">Bleed drops by 20%</span>'),
        (CUT, '<span class="bc">Likeness drops by 30%</span>'),
        (LOST + BAR + CUT, CUT + BAR + LOST),
        (LOST, '<span class="lc">Likeness drops by 2%</span>'),
        (LOST, '<span class="lc">Likeness drops by 20% or more</span>'),
        (LOST, '<span class="lc" hidden>Likeness drops by 20%</span>'),
        (LOST, "<!-- " + LOST + " -->"),
        (CUT + BAR + "</div></div>", CUT + BAR + "</div><p>Bleed rises</p></div>"),
        ("Without Block 29", "Without Block 28"),
        (HEAD, HEAD + HEAD),
        (HEAD, HEAD + '</div><div class="card">' + HEAD),
        (HEAD, HEAD + '<h2 class="x">Each block left out</h2>'),
        (HEAD, '<h2 class="x">Each block left out</h2>'),
        ("<h2>Each group left out</h2>", "<h2>Each group left out</h2>" * 2),
        (
            '</div></div><div class="card"><h2>How much',
            '</div></div><div class="cell">Without</div><div class="card"><h2>How much',
        ),
    ],
)
def test_unexpected_report_markup_makes_single_block_data_unavailable(old, new):
    assert single_rows(TWO) is not None
    changed = TWO[::-1].replace(old[::-1], new[::-1], 1)[::-1]  # the last match
    assert changed != TWO
    assert single_rows(changed) is None


def test_a_truncated_report_makes_single_block_data_unavailable():
    end = TWO.index("How much rank")
    for cut_at in range(TWO.index(HEAD) + len(HEAD), end - len("<h2>"), 7):
        assert single_rows(TWO[:cut_at]) is None


def test_single_blocks_need_distinct_group_labels():
    assert left_out_blocks(TWO, [GROUP, GROUP], LABELS) is None


def test_runs_join_only_neighbouring_blocks():
    order = ["b28", "b29", "b30", "b31", "b32"]
    assert runs(["b31", "b29", "b30"], order) == [["b29", "b30", "b31"]]
    assert runs(["b28", "b30"], order) == [["b28"], ["b30"]]


def seed(number, plain, trigger, scene="class"):
    """Scores as (original, changed, base)."""
    keys = ("original", "changed", "base")
    return dict(
        scene=scene,
        seed=number,
        plain=dict(zip(keys, plain, strict=True)),
        trigger=dict(zip(keys, trigger, strict=True)),
    )


def test_hypothesis_is_confirmed_when_every_seed_cuts_bleed_and_keeps_likeness():
    rows = [seed(1, (40, 15, 0), (66, 65, 2)), seed(2, (38, 20, 1), (67, 64, 2))]
    result = hypothesis_verdict(rows)
    assert result["verdict"] == "confirmed"
    assert result["seeds"][0]["bleed_cut_percent"] == 62.5


def test_hypothesis_is_refuted_when_no_seed_cuts_bleed():
    rows = [seed(1, (40, 39, 0), (66, 40, 2)), seed(2, (38, 38, 1), (67, 45, 2))]
    assert hypothesis_verdict(rows)["verdict"] == "refuted"


def test_hypothesis_is_refuted_when_likeness_clearly_falls_more_than_bleed():
    rows = [seed(1, (40, 32, 0), (66, 20, 2)), seed(2, (38, 30, 1), (67, 22, 2))]
    assert hypothesis_verdict(rows)["verdict"] == "refuted"


def test_hypothesis_is_inconclusive_when_seeds_disagree():
    rows = [seed(1, (40, 15, 0), (66, 65, 2)), seed(2, (38, 37, 1), (67, 66, 2))]
    assert hypothesis_verdict(rows)["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [seed(1, (40, 15, 0), (66, 65, 2))],
        [seed(1, (40, 15, 0), (66, 65, 2)), seed(2, (38, None, 1), (67, 64, 2))],
        [seed(1, (40, 15, 0), (66, 65, 2)), seed(2, (3, 1, 1), (67, 64, 2))],
    ],
)
def test_hypothesis_needs_two_complete_seeds_with_measurable_bleed(rows):
    assert hypothesis_verdict(rows)["verdict"] == "inconclusive"


BLEEDS = [seed(1, (40, 15, 0), (66, 65, 2)), seed(2, (38, 20, 1), (67, 64, 2))]


def person(*rows):
    return [seed(n, *row, scene="person") for n, row in enumerate(rows, 1)]


def test_a_scene_without_bleed_does_not_block_the_verdict_of_the_other():
    clean = person(((2, 2, 0), (66, 65, 2)), ((3, 1, 1), (67, 66, 2)))
    result = hypothesis_verdict(clean + BLEEDS)
    assert result["verdict"] == "confirmed"
    assert result["scenes_without_bleed"] == ["person"]
    places = [(s["scene"], s["seed"]) for s in result["seeds"]]
    assert places == [("person", 1), ("person", 2), ("class", 1), ("class", 2)]


def test_likeness_lost_in_a_scene_without_bleed_still_counts():
    costly = person(((2, 2, 0), (66, 30, 2)), ((3, 1, 1), (67, 30, 2)))
    assert hypothesis_verdict(costly + BLEEDS)["verdict"] == "inconclusive"


def test_missing_scores_are_not_mistaken_for_a_scene_without_bleed():
    gap = person(((None, 2, 0), (66, 65, 2)), ((3, 1, 1), (67, 66, 2)))
    result = hypothesis_verdict(gap + BLEEDS)
    assert result["verdict"] == "inconclusive"
    assert result["scenes_without_bleed"] == []


def test_no_bleed_in_any_scene_leaves_nothing_to_confirm():
    clean = person(((2, 2, 0), (66, 65, 2)), ((3, 1, 1), (67, 66, 2)))
    assert hypothesis_verdict(clean)["verdict"] == "inconclusive"
