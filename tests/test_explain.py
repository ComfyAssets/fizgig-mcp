"""Every finding a user reads carries what it means and the cheapest next test. Synthetic only."""

import ast
import re
import string
from pathlib import Path

import pytest

from fizgig_mcp import explain as module
from fizgig_mcp.explain import FULL_QUALITY_TEST, TEXT, explain
from fizgig_mcp.preview_quality import NOTES, preview_quality
from fizgig_mcp.review_board import WEIGHTS
from fizgig_mcp.server import TOOLS
from fizgig_mcp.two_subject import (
    BLEED_LIMIT,
    THRESHOLDS,
    aggregate,
    findings,
    score_image,
)

SOURCE = Path(module.__file__).parent
T = dict(THRESHOLDS)
NAMES = ["A", "B"]


# -- which kinds the code can produce, read from the source so a new one cannot be missed


def tree(name):
    return ast.parse((SOURCE / f"{name}.py").read_text(encoding="utf-8"))


def function(name, wanted):
    return next(
        n
        for n in ast.walk(tree(name))
        if isinstance(n, ast.FunctionDef) and n.name == wanted
    )


def strings(node):
    """The strings an expression can evaluate to: a constant or either side of a condition."""
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, ast.IfExp):
        return strings(node.body) | strings(node.orelse)
    if isinstance(node, ast.Tuple):
        return set().union(*map(strings, node.elts))
    return set()


def returned(node):
    found = (strings(n.value) for n in ast.walk(node) if isinstance(n, ast.Return))
    return set().union(*found)


def first_arguments(node, name):
    calls = (
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name and n.args
    )
    return set().union(*(strings(c.args[0]) for c in calls))


def noted(name):
    """The signals a module passes to its self.note()."""
    calls = (
        n
        for n in ast.walk(tree(name))
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "note"
    )
    return set().union(*(strings(c.args[0]) for c in calls))


def valued(node, name):
    """Strings given to name= as a keyword, a variable or a ["name"] entry."""
    found = set()
    for n in ast.walk(node):
        if isinstance(n, ast.keyword) and n.arg == name:
            found |= strings(n.value)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if getattr(t, "id", None) == name or (
                    isinstance(t, ast.Subscript) and strings(t.slice) == {name}
                ):
                    found |= strings(n.value)
                elif isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple):
                    for left, right in zip(t.elts, n.value.elts, strict=True):
                        if getattr(left, "id", None) == name:
                            found |= strings(right)
    return found


def prefixed(area, kinds):
    return {f"{area}:{k}" for k in kinds}


def produced():
    advisor, summary = tree("advisor"), function("experiment_summary", "summarize")
    observed = set()
    for name in ("royale_observation", "studio_observation", "evidence"):
        observed |= valued(function("advisor", name), "status")
    observed |= returned(function("advisor", "reviewed_status"))
    observed |= valued(summary, "status")
    judged = returned(function("trigger_score", "judge")) | valued(
        function("trigger_score", "following"), "status"
    )
    recommend = tree("recommend")
    labels = first_arguments(recommend, "done") | valued(recommend, "label")
    literal = set()
    for path in SOURCE.glob("*.py"):
        literal |= first_arguments(tree(path.stem), "explain")
    return (
        {k for k in literal if ":" in k}
        | prefixed("preview", NOTES)
        | prefixed("review", {*WEIGHTS, "trigger_splits_badly"})
        | prefixed("training", noted("stopping_advice"))
        | {f"training:loss_{d}" for d in ("falling", "flat", "rising")}
        | prefixed(
            "advice",
            {"continue", "evaluate", "pause", "stop", "insufficient_evidence"},
        )
        | prefixed("finding", first_arguments(advisor, "note"))
        | prefixed("check", first_arguments(advisor, "check"))
        | prefixed("status", observed - {"measured", "reviewed"})
        | prefixed("summary", valued(summary, "verdict"))
        | prefixed(
            "sweep",
            returned(function("evaluation", "exclusion"))
            | valued(function("experiment_summary", "studio_tests"), "reason"),
        )
        | prefixed(
            "decision",
            returned(function("adaptive", "choose"))
            | first_arguments(function("adaptive", "evaluate"), "stop")
            | valued(function("adaptive", "evaluate"), "reason")
            | {"preview"},
        )
        | prefixed(
            "trigger",
            returned(function("trigger_score", "overall")) | {"pass", "inconclusive"},
        )
        | prefixed("sweep", valued(function("evaluation", "explain_variant"), "kind"))
        | prefixed("cross", valued(tree("crosscheck"), "verdict"))
        | {"worked:royale", "failed:royale_negative", "failed:royale_tied"}
        | prefixed("gate", (judged | {"not_tested"}) - {"pass", "fail"})
        | {
            f"{gate}:fail"
            for gate in ("plain_lift", "separation", "likeness", "prompt_following")
        }
        | prefixed(
            "hypothesis",
            valued(function("recommend", "hypothesis_verdict"), "verdict"),
        )
        | {
            f"{claim}:{label}"
            for claim in ("cut_bleed", "no_visible_effect")
            for label in labels
        }
        | prefixed(
            "two",
            first_arguments(function("two_subject", "findings"), "add")
            | returned(function("two_subject", "likeness_kind"))
            | returned(function("two_subject", "bleed_kind"))
            | {"swap", "blend"},
        )
    )


def test_every_kind_the_code_produces_has_an_explanation():
    assert produced() - TEXT.keys() == set()


def test_no_explanation_is_left_without_a_finding():
    assert TEXT.keys() - produced() == set()


# -- rules every explanation follows


def filled(kind, **kw):
    fields = {
        name
        for text in TEXT[kind]
        for _, name, _, _ in string.Formatter().parse(text)
        if name
    }
    facts = dict.fromkeys(fields, 7)
    if "ceiling" in facts:  # a whole sentence or nothing
        facts["ceiling"] = " Their own photos typically score 0.80 against each other."
    return explain(kind, **facts, **kw)


JARGON = r"separation|plain lift|p25|embedder|centroid|cosine|class prompt|adaface|in-sample|holdout|parity"
OVERCLAIM = r"\b(?:fixed|best|proves?|proven|guaranteed?|perfect|definitely)\b"


@pytest.mark.parametrize("conclusive", [True, False])
@pytest.mark.parametrize("kind", sorted(TEXT))
def test_wording_is_short_plain_and_never_overclaims(kind, conclusive):
    out = filled(kind, conclusive=conclusive)
    assert out.keys() == {"meaning", "next_test"}
    for text in out.values():
        assert 20 < len(text) <= 340 and text.endswith(".")
        assert not re.search(JARGON, text, re.I)
        assert not re.search(OVERCLAIM, text, re.I)
        assert "Turbo" not in text or "speed-up" in text


@pytest.mark.parametrize("kind", sorted(TEXT))
def test_the_next_test_names_a_real_tool_or_the_owner(kind):
    text = explain_next(kind)
    named = set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text.replace("=", " ")))
    tools = named & set(TOOLS)
    assert tools or FULL_QUALITY_TEST in text or "ask the owner to look" in text.lower()
    planned = {n for n in named if n.startswith(("plan_", "get_", "score_"))}
    assert planned <= {*TOOLS, "plan_full_quality_test"}


def explain_next(kind):
    return filled(kind)["next_test"]


def test_an_inconclusive_result_always_goes_to_the_full_quality_test():
    sure = explain("two:bleed", subject="A", scores="0.8", match=0.42)
    unsure = explain(
        "two:bleed", subject="A", scores="0.8", match=0.42, conclusive=False
    )
    assert sure["meaning"] in unsure["meaning"]
    assert unsure["meaning"].startswith("Seen only in training previews")
    assert FULL_QUALITY_TEST in unsure["next_test"]
    assert FULL_QUALITY_TEST not in sure["next_test"]


def test_an_unknown_kind_is_an_error():
    with pytest.raises(KeyError):
        explain("two:nonsense")


# -- preview quality


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        (dict(FAMILY_TURBO_STRENGTH="0.7"), "turbo"),
        (dict(FAMILY_TURBO_STRENGTH="0"), "plain"),
        (dict(FAMILY_TURBO_STRENGTH="bad"), "unknown"),
        (dict(FAMILY_TURBO_STRENGTH="0", SAMPLE_ENABLED=False), "off"),
    ],
)
def test_preview_quality_explains_itself(values, kind):
    block = preview_quality(dict(family="krea2", values=values))
    assert block["note"] == NOTES[kind]
    expected = explain(f"preview:{kind}")
    assert {k: block[k] for k in expected} == expected
    assert (FULL_QUALITY_TEST in block["next_test"]) == (not block["conclusive"])


# -- two subjects


def told(faces, role="both", ceilings=(0.8, 0.8), conclusive=True, thresholds=T):
    group = aggregate(
        [score_image(role, f, thresholds) for f in faces], NAMES, thresholds
    )
    return findings([(None, group)], NAMES, ceilings, thresholds, conclusive)


def kinds(rows):
    return [(r["kind"], r.get("subject")) for r in rows]


@pytest.mark.parametrize(
    ("score", "kind"),
    [
        (0.30, "likeness_low"),
        (0.38, "likeness_borderline"),
        (0.42, "likeness_match"),
        (0.70, "likeness_match"),
        (0.80, "likeness_at_ceiling"),
    ],
)
def test_likeness_is_read_against_the_match_line_and_the_persons_own_photos(
    score, kind
):
    rows = told([[[score, 0.0], [0.0, 0.7]]])
    assert (kind, "A") in kinds(rows)
    row = next(r for r in rows if r.get("subject") == "A")
    assert f"{score:.2f}" in row["meaning"] and "0.80" in row["meaning"]


def test_likeness_uses_the_live_thresholds():
    rows = told([[[0.45, 0.0], [0.0, 0.7]]], thresholds=dict(match=0.5, borderline=0.4))
    assert ("likeness_borderline", "A") in kinds(rows)


def test_likeness_without_a_ceiling_never_claims_to_reach_it():
    row = told([[[0.9, 0.0], [0.0, 0.7]]], ceilings=(None, 0.8))[0]
    assert row["kind"] == "likeness_match" and "None" not in row["meaning"]
    text = row["meaning"] + row["next_test"]
    assert "that number" not in text and "closer" not in text


def test_a_missing_person_is_unmeasured():
    rows = told([[[0.7, 0.1]]])
    assert ("likeness_unmeasured", "B") in kinds(rows)
    assert ("missing_faces", None) in kinds(rows)


def test_swap_blend_and_clean_pairs():
    swap = told([[[0.30, 0.70], [0.45, 0.75], [0.10, 0.10]]])
    assert ("swap", None) in kinds(swap)
    blend = told([[[0.60, 0.50], [0.10, 0.70]]])
    assert ("blend", None) in kinds(blend)
    clean = told([[[0.7, 0.1], [0.1, 0.7]]])
    assert ("faces_distinct", None) in kinds(clean)
    assert not {("faces_distinct", None)} & {*kinds(swap), *kinds(blend)}


@pytest.mark.parametrize(
    ("score", "kind"),
    [
        (0.1, "no_bleed"),
        (BLEED_LIMIT, "no_bleed"),
        (0.3, "bleed_traces"),
        (0.42, "bleed"),
    ],
)
def test_bleed_is_judged_by_its_limit_and_the_match_line(score, kind):
    rows = told([[[score, 0.0]]], role="none")
    assert kinds(rows) == [(kind, "A"), ("no_bleed", "B")]


def test_no_trigger_pictures_without_faces_say_nothing_about_bleed():
    assert kinds(told([[]], role="none")) == [("bleed_unmeasured", None)]


def test_epochs_with_the_same_finding_share_one_line():
    def group(score):
        return aggregate([score_image("none", [[score, 0.0]], T)], NAMES, T)

    rows = findings(
        [(9, group(0.5)), (12, group(0.8)), (3, group(0.1))],
        NAMES,
        (0.8, 0.8),
        T,
        False,
    )
    bleed = next(r for r in rows if r["kind"] == "bleed")
    assert bleed["epochs"] == [9, 12] and "0.50 to 0.80" in bleed["meaning"]
    assert FULL_QUALITY_TEST in bleed["next_test"]
