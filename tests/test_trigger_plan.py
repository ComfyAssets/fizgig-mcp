"""plan_trigger_test previews a bounded test and run_experiment executes it once."""

import json

import pytest
from coach_fake import BLOCKS, coach_lab
from test_trigger_results import hypothesis
from test_workbench import finish

from fizgig_mcp.client import Problem

SIZE = dict(width=256, height=256)
FLEX = ["clothing", "hair", "lighting", "style"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return coach_lab(tmp_path, monkeypatch)


def plan(w, *checkpoints, **args):
    return w.plan_trigger_test(list(checkpoints), **{**SIZE, **args})


def prompts(p, scene):
    return {c["role"]: c["prompt"] for c in p["cases"] if c["scene"] == scene}


def test_default_preview_is_32_renders_and_renders_nothing(lab):
    f, w, (ck, _) = lab
    p = plan(w, ck)
    assert p["renders"] == 32 and len(p["cases"]) == 16 and not f.posts
    assert p["seeds"] == [61417, 42859] and p["scenes"] == ["person", "class", *FLEX]
    assert p["variants"] == {"base": dict.fromkeys(BLOCKS, 0.0)}
    rules = p["candidates"][0]["criteria"]
    assert rules["plain_lift_max"] == 10 and rules["follow_share"] == 7 / 8
    assert p["enabled"] and str(f.root) not in json.dumps(p)


def test_two_checkpoints_cost_64_and_a_third_seed_is_refused(lab):
    _, w, cks = lab
    assert plan(w, *cks)["renders"] == 64
    with pytest.raises(Problem, match="64"):
        plan(w, *cks, seeds=[1, 2, 3])


def test_trigger_is_the_only_difference_between_paired_prompts(lab):
    _, w, (ck, _) = lab
    p = plan(w, ck)
    for scene, noun in (("person", "a person"), ("class", "a woman")):
        pair = prompts(p, scene)
        assert pair["class"].startswith(noun)
        assert pair["trigger"] == f"token, {pair['class']}"
    assert set(prompts(p, "hair")) == {"trigger"}  # flexibility needs no plain role


def test_bleed_scenes_run_before_flexibility_scenes(lab):
    _, w, (ck, _) = lab
    order = list(dict.fromkeys(c["scene"] for c in plan(w, ck)["cases"]))
    assert order == ["person", "class", *FLEX]


def test_stage_follows_the_epoch_and_can_be_overridden(lab):
    _, w, cks = lab
    stages = [c["criteria"]["stage"] for c in plan(w, *cks)["candidates"]]
    assert stages == ["early", "late"]
    assert plan(w, cks[0], stage="late")["candidates"][0]["criteria"]["stage"] == "late"


def test_class_word_comes_from_dop_or_the_caller(lab):
    f, w, (ck, _) = lab
    assert "an actor" in prompts(plan(w, ck, class_word="an actor"), "class")["class"]
    f.values["FAMILY_DOP_CLASS"] = ""
    with pytest.raises(Problem, match="class_word"):
        plan(w, ck)
    assert plan(w, ck, scenes=["person"])["renders"] == 8


def test_class_word_person_does_not_repeat_the_person_scene(lab):
    _, w, (ck, _) = lab
    assert "class" not in plan(w, ck, class_word="person")["scenes"]


@pytest.mark.parametrize("word", ["person", "Person", "a PERSON"])
def test_a_plan_without_images_is_refused(lab, word):
    f, w, (ck, _) = lab
    with pytest.raises(Problem, match="person scene"):
        plan(w, ck, class_word=word, scenes=["class"])
    assert not f.posts


@pytest.mark.parametrize("word", ["person", "Person"])
def test_hypothesis_uses_the_person_scene_for_any_case_of_that_class(lab, word):
    f, w, (ck, _) = lab
    f.values["FAMILY_DOP_CLASS"] = word
    p = w.plan_trigger_test(hypothesis=hypothesis(w, ck), **SIZE)
    assert p["scenes"] == ["person"] and p["renders"] == 16


def test_class_words_that_differ_only_in_case_are_one_class(lab):
    f, w, cks = lab
    rows = [dict(values=dict(f.values, FAMILY_DOP_CLASS=x)) for x in ("Woman", "woman")]
    assert w.class_word(None, rows) == "Woman"
    rows[1]["values"]["FAMILY_DOP_CLASS"] = "man"
    assert w.class_word(None, rows) is None


def test_group_scene_is_off_by_default_and_report_only(lab):
    _, w, (ck, _) = lab
    p = plan(w, ck, scenes=["person", "group"])
    pair = prompts(p, "group")
    assert pair["trigger"].startswith("token and two other women")
    assert pair["class"].startswith("three women")
    assert any("report only" in e for e in p["effects"])


@pytest.mark.parametrize(
    "text",
    [
        "standing alone on a beach",
        "a solo picture",
        "centered head and shoulders portrait",
        "head-and-shoulders photo",
        "professional headshot",
        "a single portrait",
        "portrait of one person",
    ],
)
def test_group_scene_refuses_solitary_framing(lab, text):
    _, w, (ck, _) = lab
    with pytest.raises(Problem, match="group"):
        plan(w, ck, scenes=["group"], group_scene=text)


def test_invalid_requests_are_refused(lab):
    _, w, (a, b) = lab
    for match, args in (
        ("different", dict(checkpoints=[a, a])),
        ("seeds", dict(checkpoints=[a], seeds=[5, 5])),
        ("Unknown block", dict(checkpoints=[a], variants=[{"zz": 0.0}])),
        ("strength", dict(checkpoints=[a], variants=[{"b1": 1.0}])),
        ("distinct", dict(checkpoints=[a], variants=[{"b1": 0.5}, {"b1": 0.5}])),
        ("base control", dict(checkpoints=[a], variants=[dict.fromkeys(BLOCKS, 0.0)])),
        ("one checkpoint", dict(checkpoints=[a, b], purpose="accept")),
        ("flexibility", dict(checkpoints=[a], purpose="accept", scenes=["person"])),
        ("group_scene", dict(checkpoints=[a], group_scene="at a table")),
        ("scene", dict(checkpoints=[a], scenes=["person", "person"])),
    ):
        with pytest.raises(Problem, match=match):
            w.plan_trigger_test(**{**SIZE, **args})


def test_three_training_references_are_required(lab):
    f, w, (ck, _) = lab
    f.gallery.pop()
    with pytest.raises(Problem, match="three training photos"):
        plan(w, ck)


def test_trigger_inside_a_scene_is_refused(lab):
    f, w, (ck, _) = lab
    with pytest.raises(Problem, match="trigger"):
        plan(w, ck, class_word="token")


def test_scenes_already_in_the_training_captions_are_named(lab):
    f, w, (ck, _) = lab
    (f.root / "dataset" / "0.txt").write_text(
        "token, a woman in a yellow raincoat", encoding="utf-8"
    )
    (f.root / "dataset" / "1.txt").write_text(
        "token, a woman at home", encoding="utf-8"
    )
    p = plan(w, ck)
    assert p["seen_in_training"] == {"clothing": 1}
    assert "yellow raincoat" not in json.dumps(p["seen_in_training"])


def test_scene_from_reuses_a_saved_sweep_and_swaps_only_the_subject(lab):
    _, w, (ck, _) = lab
    text = "a person reading in a library, daylight"
    sweep = w.sweep_blocks(ck, f"token, {text}", text, [7, 8], [{"b0": 0.5}], 256, 256)
    exp = finish(w, sweep["plan_id"])["experiment_id"]
    p = plan(w, ck, scene_from=exp)
    assert prompts(p, "person")["class"] == text
    assert prompts(p, "class")["class"] == "a woman reading in a library, daylight"


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        ("A person reading, daylight", " reading, daylight"),
        ("a person, reading", ", reading"),
        ("A Woman, reading", ", reading"),
    ],
)
def test_scene_from_accepts_any_case_and_a_comma_after_the_subject(lab, text, rest):
    _, w, (ck, _) = lab
    sweep = w.sweep_blocks(ck, f"token, {text}", text, [7], [{"b0": 0.5}], 256, 256)
    exp = finish(w, sweep["plan_id"])["experiment_id"]
    p = plan(w, ck, scene_from=exp)
    assert prompts(p, "person")["class"] == "a person" + rest
    assert prompts(p, "class")["class"] == "a woman" + rest


@pytest.mark.parametrize("text", ["a personal library", "a person's desk", "a person"])
def test_scene_from_needs_the_whole_subject_and_a_scene_after_it(lab, text):
    _, w, (ck, _) = lab
    sweep = w.sweep_blocks(ck, f"token, {text}", text, [7], [{"b0": 0.5}], 256, 256)
    exp = finish(w, sweep["plan_id"])["experiment_id"]
    with pytest.raises(Problem, match="scene_from"):
        plan(w, ck, scene_from=exp)


def test_scene_from_refuses_other_experiments_and_other_subjects(lab):
    _, w, (ck, _) = lab
    sweep = w.sweep_blocks(
        ck, "token, two cats", "two cats", [7], [{"b0": 0.5}], 256, 256
    )
    exp = finish(w, sweep["plan_id"])["experiment_id"]
    with pytest.raises(Problem, match="scene_from"):
        plan(w, ck, scene_from=exp)


def test_run_renders_every_case_once_and_resubmission_returns_the_record(lab):
    f, w, (ck, _) = lab
    p = plan(w, ck)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["completed"] == r["total"] == 16
    assert [x for x, _ in f.posts] == ["studio/load"] + ["studio/render"] * 16
    assert w.run_experiment(p["plan_id"]) == r and len(f.posts) == 17


def test_two_checkpoints_load_once_each_in_one_run(lab):
    f, w, cks = lab
    r = finish(w, plan(w, *cks, scenes=["person"])["plan_id"])
    assert r["state"] == "complete"
    loads = [b["primary"] for p, b in f.posts if p == "studio/load"]
    assert loads == [str(p) for p in f.paths]


def test_execution_needs_the_sweep_grant(lab):
    f, w, (ck, _) = lab
    w.enabled.clear()
    p = plan(w, ck)
    assert not p["enabled"]
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(p["plan_id"])
    assert not f.posts


@pytest.mark.parametrize("change", ["gallery", "photo", "checkpoint"])
def test_changed_references_or_checkpoint_stop_the_launch(lab, change):
    f, w, cks = lab
    p = plan(w, *cks, scenes=["person"])
    if change == "gallery":
        f.gallery.reverse()
        f.gallery[0] = str(f.root / "dataset" / "other.png")
    elif change == "photo":
        (f.root / "dataset" / "1.png").write_bytes(b"another photo entirely")
    else:
        f.paths[1].write_bytes(b"retrained")
    with pytest.raises(Problem):
        w.run_experiment(p["plan_id"])
    assert not f.posts


def test_photo_changed_during_the_run_stops_it(lab):
    f, w, (ck, _) = lab
    p = plan(w, ck, scenes=["person"])

    def swap(path):
        if path == "studio/render" and len(f.posts) == 4:
            (f.root / "dataset" / "1.png").write_bytes(b"swapped mid run")

    f.hold = swap
    r = finish(w, p["plan_id"])
    assert r["state"] == "partial" and r["completed"] < r["total"]


def test_preview_never_contains_private_photo_paths_and_history_lists_it(lab):
    f, w, cks = lab
    r = finish(w, plan(w, *cks, scenes=["person"])["plan_id"])
    listed = w.list_experiments(operation="trigger_test", checkpoint=cks[1])
    (item,) = listed["experiments"]
    assert item["experiment_id"] == r["experiment_id"]
    assert item["checkpoints"] == cks and item["progress"]["unit"] == "pairs"
    assert str(f.root) not in json.dumps(r)


def test_suite_listing_describes_the_test_without_contacting_fizgig(lab):
    f, w, _ = lab
    before = len(f.calls)
    listed = w.list_evaluation_suites()["trigger_tests"]
    assert len(f.calls) == before
    assert listed["default_scenes"] == ["person", "class", *FLEX]
    assert listed["maximum_renders"] == 64 and listed["revision"]


def test_hypothesis_fills_in_the_cheapest_confirming_test(lab):
    f, w, (ck, _) = lab
    from test_recommend_tool import ADVISED, CARRIER, GAIN, SINGLES

    f.profile_report([ADVISED, CARRIER], GAIN, SINGLES)
    found = next(c for c in w.recommend_adjustments(ck)["checks"] if c["test"])
    p = w.plan_trigger_test(**found["test"]["arguments"], **SIZE)
    assert p["renders"] == 16 and p["scenes"] == ["class"]
    assert p["variants"]["A"] == dict.fromkeys(found["blocks"], 0.0)
    assert p["hypothesis"]["id"] == found["test"]["arguments"]["hypothesis"]
    with pytest.raises(Problem, match="hypothesis"):
        w.plan_trigger_test(
            hypothesis=p["hypothesis"]["id"], variants=[{"b0": 0.5}], **SIZE
        )
