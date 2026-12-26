"""Expected people per prompt, from the plan to the score, and findings that match the tables."""

import json

import pytest
import test_face_scoring
import test_royale
from comfy_fake import finish, make_lab
from test_render_scoring import EXP, SEEDS, score, store_test

from fizgig_mcp.client import Problem
from fizgig_mcp.two_subject import THRESHOLDS, aggregate, score_solo

tour = test_royale.tour
scoring = test_face_scoring.scoring
subjects, sets = test_face_scoring.subjects, test_face_scoring.sets

LORA = "set/subjecta-000001.safetensors"
T = dict(THRESHOLDS)
NAMES = ["A", "B"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda _: None)
    return make_lab(tmp_path, monkeypatch)


def plan(w, *prompts):
    return w.plan_full_quality_test(
        profile="moss-full", loras=[LORA], prompts=list(prompts), seeds=[11]
    )


def set_roles(w, **changes):
    """Add plan roles (by P label) to the stored test."""
    record = w.store.get("exp", EXP)
    for p in record["plan"]["prompts"]:
        p.update(changes.get(p["prompt"], {}))
    w.store.put(EXP, record)


def finding(rows, kind, subject=None):
    return next(r for r in rows if r["kind"] == kind and r.get("subject") == subject)


# -- planning, rendering and the record


def test_roles_reach_the_plan_its_record_and_every_render(lab):
    _, _, w, _ = lab
    p = plan(
        w,
        dict(text="two people hugging", label="hug", role="both"),
        dict(text="a person", role="none"),
        dict(text="one person", role="A"),
        dict(text="a landscape", role="skip"),
        dict(text="two people", label="couple"),
    )
    roles = ["both", "none", "A", "skip", None]
    assert [x.get("role") for x in p["prompts"]] == roles
    assert "role" not in p["prompts"][4]  # a plan without roles reads as before
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete"
    assert [x.get("role") for x in r["plan"]["prompts"]] == roles
    assert [x.get("role") for x in r["results"]] == roles
    shown = w.get_full_quality_renders(r["experiment_id"])[0]["results"]
    assert [x.get("role") for x in shown] == roles


@pytest.mark.parametrize("role", ["Both", "couple", "solo", "no-trigger", "NONE"])
def test_a_role_that_is_nearly_a_fixed_word_is_refused(lab, role):
    with pytest.raises(Problem, match="both, none, skip"):
        plan(lab[2], dict(text="two people", role=role))


def test_a_plan_names_at_most_two_people(lab):
    with pytest.raises(Problem, match="two people"):
        plan(lab[2], *(dict(text=f"photo {n}", role=n) for n in ("A", "B", "C")))


# -- scoring by stored role


def test_stored_roles_are_used_without_render_roles(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "hug"), ("P2", None)])
    set_roles(w, P1=dict(role="both"), P2=dict(role="none"))
    first = score(w, renders)
    assert [p["role"] for p in first["renders"]["prompts"]] == ["both", "none"]
    assert score(w, renders) == first  # scoring the record again reuses them


def test_a_stored_role_wins_over_the_label_and_render_roles_over_both(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)  # labels: couple, no-trigger
    set_roles(w, P1=dict(role="skip"))
    roles = [p["role"] for p in score(w, renders)["renders"]["prompts"]]
    assert roles == ["skip", "none"]
    out = score(w, renders, render_roles=["both", "B"])["renders"]
    assert [p["role"] for p in out["prompts"]] == ["both", "B"]


def test_records_without_roles_keep_the_label_rules(scoring):
    w, _, renders, _, _ = scoring
    store_test(w, prompts=[("P1", "solo"), ("P2", "couple")])
    out = score(w, renders)["renders"]
    assert [p["role"] for p in out["prompts"]] == ["skip", "both"]
    assert all("solo" not in x for x in out["by_lora"])


def test_a_solo_prompt_scores_only_the_expected_person(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "solo"), ("P2", "solo")])
    set_roles(w, P1=dict(role="A"), P2=dict(role="B"))
    helper.faces = {
        "r1-L1-P1-s11": [[0.66, 0.1]],
        "r2-L1-P1-s12": [[0.10, 0.7]],  # B instead of A
        "r3-L1-P2-s11": [[0.10, 0.5]],
        "r4-L1-P2-s12": [],
    }
    out = score(w, renders)["renders"]
    solo = out["by_lora"][0]["solo"]
    assert solo["images"] == 4
    assert (solo["A"]["scored"], solo["A"]["mean"]) == (2, 0.38)
    assert (solo["B"]["scored"], solo["B"]["mean"]) == (1, 0.5)
    assert solo["flags"] == dict(wrong_person=1, blend=0, no_face=1)
    assert out["cells"][0]["mean"] == dict(A=0.38, B=None)
    assert out["cells"][0]["flagged"] == 1
    kinds = [(f["kind"], f.get("subject")) for f in out["by_lora"][0]["findings"]]
    assert ("likeness_borderline", "A") in kinds and ("likeness_match", "B") in kinds
    assert ("wrong_person", None) in kinds


def test_solo_and_couple_likeness_are_separate_findings(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "solo"), ("P2", "couple")])
    set_roles(w, P1=dict(role="A"))
    helper.faces = {f"r{n}-L1-P1-s{s}": [[0.3, 0.1]] for n, s in ((1, 11), (2, 12))}
    rows = score(w, renders)["renders"]["by_lora"][0]["findings"]
    alone = finding(rows, "likeness_low", "A")
    assert alone["pictures"] == "solo" and "alone" in alone["meaning"]
    assert "pictures" not in finding(rows, "likeness_match", "A")


def test_a_role_naming_someone_else_is_refused_before_scoring(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    set_roles(w, P1=dict(role="C"))
    with pytest.raises(Problem, match="names neither subject"):
        score(w, renders)
    with pytest.raises(Problem, match="names neither subject"):
        score(w, renders, render_roles=["both", "Z"])
    assert not helper.requests


def test_a_damaged_stored_role_asks_for_render_roles(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)
    set_roles(w, P1=dict(role=["both"]))
    with pytest.raises(Problem, match="render_roles"):
        score(w, renders)
    assert score(w, renders, render_roles=["both", "none"])["scored"] == 8


def test_the_order_of_the_subjects_does_not_change_their_scores(scoring, monkeypatch):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "couple"), ("P2", "solo")])
    set_roles(w, P2=dict(role="A"))
    faces = {
        "r1-L1-P1-s11": [[0.5, 0.2], [0.1, 0.6]],
        "r3-L1-P2-s11": [[0.45, 0.3]],
        "r4-L1-P2-s12": [[0.65, 0.3]],
    }
    default = [[0.7, 0.1], [0.1, 0.6]]
    keys = [f"r{n}-L{1 + (n > 4)}-P{1 + ((n - 1) // 2) % 2}-s{SEEDS[(n - 1) % 2]}" for n in range(1, 9)]  # fmt: skip
    helper.faces = {k: faces.get(k, default) for k in keys}
    one = score(w, renders)["renders"]["by_lora"][0]
    helper.faces = {k: [f[::-1] for f in v] for k, v in helper.faces.items()}
    swapped = w.score_two_subjects(subjects(renders)[::-1], experiment_id=EXP)
    two = swapped["renders"]["by_lora"][0]
    for part in ("both", "solo"):
        assert {n: one[part].get(n) for n in NAMES} == {
            n: two[part].get(n) for n in NAMES
        }


def test_solo_ties_and_blends():
    # Two faces equally like A: the first one counts, and nobody else is there.
    row = score_solo("A", NAMES, [[0.5, 0.1], [0.5, 0.2]], T)
    assert row["scores"] == [0.5, None] and row["flags"] == []
    assert score_solo("B", NAMES, [[0.5, 0.5]], T)["flags"] == ["blend"]
    assert score_solo("B", NAMES, [], T)["flags"] == ["no_face"]
    group = aggregate([score_solo("B", NAMES, [], T)], NAMES, T)["solo"]
    assert group["B"]["mean"] is None and "A" not in group


# -- the statistic a finding quotes is named, and shown in the tables


def test_a_finding_names_its_statistic_and_the_cells_show_both(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    helper.faces = {
        "r1-L1-P1-s11": [[0.9, 0.0], [0.0, 0.6]],
        "r2-L1-P1-s12": [[0.4, 0.0], [0.0, 0.6]],
        "r3-L1-P2-s11": [[0.05, 0.0]],
        "r4-L1-P2-s12": [[0.15, 0.0]],
    }
    r = score(w, renders)["renders"]
    row = finding(r["by_lora"][0]["findings"], "likeness_match", "A")
    assert row["statistic"] == "median" and "median" in row["meaning"]
    bleed = finding(r["by_lora"][0]["findings"], "no_bleed", "A")
    assert bleed["statistic"] == "highest" and "0.15" in bleed["meaning"]
    cell = r["cells"][0]
    assert cell["mean"]["A"] == cell["median"]["A"] == 0.65


def test_the_quoted_median_is_the_one_in_the_table(scoring):
    w, _, renders, helper, _ = scoring
    helper.faces = {}
    for i, value in enumerate((0.9, 0.5, 0.5, 0.5)):
        name = f"c{i}.png"
        key = "couple:" + test_face_scoring.face_scoring.image_id(name)
        helper.faces[key] = [[value, 0.0], [0.0, 0.6]]
    group = w.score_two_subjects(subjects(renders), sets(renders))["sets"][0]
    assert (group["both"]["A"]["mean"], group["both"]["A"]["median"]) == (0.6, 0.5)
    text = finding(group["findings"], "likeness_match", "A")["meaning"]
    assert "median of 0.50" in text and "0.60" not in text


# -- a test that was already run is not suggested again


def suggestion(w, renders, kind, lora=0, **kw):
    rows = score(w, renders, **kw)["renders"]["by_lora"][lora]["findings"]
    return next(r for r in rows if r["kind"] == kind)["next_test"].lower()


def test_a_finished_hug_test_is_not_suggested_again(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "couple"), ("P2", "couple")])
    text = suggestion(w, renders, "faces_distinct")
    assert "hug" in text and "side view" in text
    set_roles(w, P2=dict(text="they are hugging"))
    text = suggestion(w, renders, "faces_distinct")
    assert "hug" not in text and "side view" in text
    set_roles(w, P1=dict(label="side-view"), P2=dict(label="hug", text="x"))
    text = suggestion(w, renders, "faces_distinct", render_roles=["both", "both"])
    assert "hug" not in text.split("already")[0] and "already" in text


def test_a_hug_test_without_pictures_is_still_suggested(scoring):
    w, _, renders, _, _ = scoring

    def lose_hugs(results):
        for r in results:
            if r["prompt"] == "P2":
                r.update(status="failed", sha256=None)

    store_test(w, prompts=[("P1", "couple"), ("P2", "couple")], change=lose_hugs)
    set_roles(w, P2=dict(text="a hug"))
    assert "hug" in suggestion(w, renders, "faces_distinct")


def test_likeness_is_not_suggested_after_no_bleed_when_it_was_scored(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    helper.faces = {
        f"r{n}-L{k}-P2-s{s}": [[0.0, 0.0]]
        for n, k, s in ((3, 1, 11), (4, 1, 12), (7, 2, 11), (8, 2, 12))
    }
    assert "check likeness next" not in suggestion(w, renders, "no_bleed")
    store_test(w, prompts=[("P1", "no-trigger"), ("P2", "no-trigger")])
    helper.faces |= {
        f"r{n}-L{k}-P1-s{s}": [[0.0, 0.0]]
        for n, k, s in ((1, 1, 11), (2, 1, 12), (5, 2, 11), (6, 2, 12))
    }
    assert "check likeness next" in suggestion(w, renders, "no_bleed")


def test_scoring_another_epoch_is_not_suggested_when_one_was_scored(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)  # epochs 28 and 56 of one LoRA
    assert "already scored" in suggestion(w, renders, "likeness_match")
    # Leaking at the earliest epoch: an earlier one is still untested.
    assert "score an earlier epoch" in suggestion(w, renders, "bleed")
    assert "already scored" in suggestion(w, renders, "bleed", lora=1)
    record = w.store.get("exp", EXP)
    record["plan"]["loras"][1]["name"] = "another-000056.safetensors"
    w.store.put(EXP, record)
    assert "already scored" not in suggestion(w, renders, "likeness_match")


def test_roles_in_replies_carry_no_prompt_text(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)
    set_roles(w, P1=dict(text="private hugging words"))
    assert "private" not in json.dumps(score(w, renders))


def test_a_planned_hug_preview_counts_only_when_it_was_scored(scoring, monkeypatch):
    w, run, renders, _, f = scoring
    values = dict(
        SAMPLE_PROMPT="aaa1 and bbb2 facing the camera\naaa1 and bbb2 hugging, side view",
        FAMILY_TURBO_STRENGTH="0",
        SAMPLE_ENABLED=True,
        **test_face_scoring.TRIGGERS,
    )
    test_face_scoring.with_values(w, monkeypatch, values)

    def advice():
        out = w.score_two_subjects(subjects(renders), run=run)["previews"]
        assert out["preview_quality"]["conclusive"]
        return finding(out["findings"], "faces_distinct")["next_test"]

    assert "already tested" in advice()
    for preview in (f.root / "sample").glob("*_01_*.png"):
        preview.unlink()
    assert "a hug or a side view" in advice()
