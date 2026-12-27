"""A person's answers: private packet out, verified answers back in."""

import json
import os
import shutil

import pytest
from coach_fake import BLOCKS, coach_lab
from platform_marks import private_folders
from test_trigger_results import CLEAN, STRONG, damage, original, review, run

from fizgig_mcp import feedback
from fizgig_mcp.client import Problem
from fizgig_mcp.feedback import Feedback
from fizgig_mcp.flexibility import DEFAULT_SCENES, GROUP
from fizgig_mcp.packet import CANT_TELL, NOTHING, packet_folder


@pytest.fixture
def lab(tmp_path, monkeypatch):
    f, w, cks = coach_lab(tmp_path, monkeypatch)
    f.trigger, f.plain = STRONG, CLEAN
    return f, w, cks


def folder(w, exp, **which):
    return packet_folder(w.store.root, exp, **which)


def submit(w, exp, answer=lambda q: [NOTHING], note="", **which):
    """Answer every question the way the page does."""
    page = Feedback(folder(w, exp, **which))
    for q in page.packet.questions:
        picks = [q.options.index(o) for o in answer(q)]
        body = dict(
            revision=page.results().revision,
            op="answer",
            id=q.id,
            answer=dict(selected=picks, note=note),
        )
        page.apply(body)
    page.apply(dict(revision=page.results().revision, op="submit"))


def accept(w, ck, **args):
    return run(w, ck, purpose="accept", **args)


@private_folders
def test_packet_is_private_shuffled_and_unlabelled(lab):
    f, w, (_, ck) = lab
    exp = run(w, ck)
    result = w.score_experiment(exp)
    path = folder(w, exp)
    assert path.stat().st_mode & 0o777 == 0o700
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in path.iterdir())
    manifest = json.loads((path / "feedback.json").read_text(encoding="utf-8"))
    assert len(manifest["questions"]) == 16  # LoRA and base for 4 scenes x 2 seeds
    text = json.dumps(manifest).lower()
    assert "base" not in text and "original" not in text and "token" not in text
    assert result["feedback"]["status"] == "waiting"
    assert result["feedback"]["open_with"] == f"fizgig-feedback --experiment {exp}"
    assert str(path) not in json.dumps(result)


def test_acceptance_needs_a_person_even_when_ai_reviews_pass(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck)
    votes = review(w.score_experiment(exp))
    result = w.score_experiment(exp, visual_reviews=votes)
    assert original(result)["gates"]["prompt_following"] == "not_judged"
    claimed = review(result, source="human")  # a client cannot speak for a person
    result = w.score_experiment(exp, visual_reviews=claimed)
    assert original(result)["verdict"] == "inconclusive"


@private_folders
def test_acceptance_passes_on_submitted_answers(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck)
    w.score_experiment(exp)
    submit(w, exp, note="private remark")
    result = w.score_experiment(exp)
    found = original(result)
    assert found["verdict"] == "pass" and found["gates"]["likeness"] == "pass"
    assert found["overfitting"]["judged_by"] == "person"
    assert result["feedback"]["status"] == "submitted"
    assert result["feedback"]["notes"] == 16
    assert "private remark" not in json.dumps(result)


@private_folders
def test_acceptance_cannot_pass_when_the_run_stopped_before_the_last_scene(lab):
    f, w, (_, ck) = lab
    f.stop_after = 14
    exp = accept(w, ck)
    w.score_experiment(exp)
    submit(w, exp)  # every picture that exists is fine
    found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive"
    assert "scene style, seed 83177" in found["missing"]
    assert found["gates"]["prompt_following"] == "not_judged"


@private_folders
def test_acceptance_cannot_pass_with_a_damaged_picture(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck)
    damage(w, exp, "style")
    w.score_experiment(exp)
    submit(w, exp)
    found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive"
    assert found["missing"] == ["scene style, seed 83177"]


@private_folders
def test_acceptance_fails_when_likeness_is_below_p25(lab):
    f, w, (_, ck) = lab
    f.trigger = dict.fromkeys(BLOCKS, 0.09)
    exp = accept(w, ck)
    w.score_experiment(exp)
    submit(w, exp)
    found = original(w.score_experiment(exp))
    assert found["gates"]["likeness"] == "fail" and found["verdict"] == "fail"


@private_folders
def test_acceptance_of_a_block_change_judges_the_changed_lora(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck, variants=[{"b0": 0.5}])
    result = w.score_experiment(exp)
    changed = result["candidates"][0]["configurations"][1]
    assert changed["name"] == "A" and changed["judged_for_acceptance"]
    assert len(Feedback(folder(w, exp)).packet.questions) == 16
    submit(w, exp)
    result = w.score_experiment(exp)
    assert result["candidates"][0]["configurations"][1]["verdict"] == "pass"


@private_folders
def test_draft_answers_do_not_count(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    w.score_experiment(exp)
    page = Feedback(folder(w, exp))
    first = page.packet.questions[0]
    page.apply(
        dict(revision=0, op="answer", id=first.id, answer=dict(selected=[0], note=""))
    )
    result = w.score_experiment(exp)
    assert result["feedback"]["status"] == "waiting"
    assert original(result)["gates"]["prompt_following"] == "not_judged"


@private_folders
def test_a_persons_answers_outrank_ai_reviews(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    votes = review(w.score_experiment(exp))
    submit(w, exp, lambda q: [CANT_TELL])
    found = original(w.score_experiment(exp, visual_reviews=votes))
    assert found["overfitting"]["judged_by"] == "person"
    assert found["gates"]["prompt_following"] == "inconclusive"


@private_folders
@pytest.mark.parametrize("damage", ["manifest", "image", "extra"])
def test_edited_packet_is_rejected(lab, damage):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    w.score_experiment(exp)
    submit(w, exp)
    path = folder(w, exp)
    if damage == "manifest":
        text = (path / "feedback.json").read_text(encoding="utf-8")
        (path / "feedback.json").write_text(
            text.replace("q01", "q99"), encoding="utf-8"
        )
    elif damage == "image":
        image = next(path.glob("*.png"))
        image.write_bytes(
            next(p for p in path.glob("*.png") if p != image).read_bytes()
        )
    else:
        (path / "answers.json").write_text('{"version": 1}', encoding="utf-8")
    result = w.score_experiment(exp)
    assert result["feedback"]["status"] == "invalid"
    assert original(result)["gates"]["prompt_following"] == "not_judged"


@private_folders
def test_submitted_answers_survive_a_removed_folder(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    w.score_experiment(exp)
    submit(w, exp)
    assert original(w.score_experiment(exp))["verdict"] == "pass"
    path = folder(w, exp)
    for p in path.iterdir():
        p.unlink()
    path.rmdir()
    assert original(w.score_experiment(exp))["verdict"] == "pass"


def test_packet_failure_never_hides_the_scores(lab, monkeypatch):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    (w.store.root / "packets").write_text("in the way", encoding="utf-8")
    result = w.score_experiment(exp)
    assert result["feedback"]["status"] == "unavailable"
    assert original(result)["gates"]["plain_lift:person"] == "pass"


def test_bleed_only_test_needs_no_packet(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck, scenes=["person"])
    assert w.score_experiment(exp)["feedback"] == dict(status="not_needed")
    assert not folder(w, exp).exists()


@private_folders
def test_group_answers_are_reported_and_never_gate(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck, scenes=["person", "class", "group"])
    first = w.score_experiment(exp)
    assert first["feedback"] == dict(status="not_needed")
    assert first["group"]["feedback"]["status"] == "waiting"
    assert first["group"]["feedback"]["open_with"].endswith(f"{exp} --group")
    submit(w, exp, lambda q: ["Three"], group=True)
    result = w.score_experiment(exp)
    assert result["group"]["report_only"]
    assert result["group"]["feedback"]["status"] == "submitted"
    row = next(r for r in result["group"]["images"] if r["image"] == "original")
    assert row["look_like_subject"] == "Three"
    assert "group" not in json.dumps(list(original(result)["gates"]))
    # Overfitting was not tested here, so the verdict stays open for that reason alone.
    assert original(result)["open"] == ["prompt_following"]


def nothing_or_three(q):
    return [NOTHING] if NOTHING in q.options else ["Three"]


@private_folders
@pytest.mark.parametrize("when", ["after submitting", "before submitting"])
def test_a_damaged_group_image_keeps_the_submitted_answers(lab, when):
    _, w, (_, ck) = lab
    exp = accept(w, ck, scenes=[*DEFAULT_SCENES, GROUP])
    w.score_experiment(exp)
    if when == "before submitting":
        damage(w, exp, GROUP)
    submit(w, exp, nothing_or_three)
    if when == "after submitting":
        assert original(w.score_experiment(exp))["verdict"] == "pass"
        damage(w, exp, GROUP)
    result = w.score_experiment(exp)
    assert original(result)["verdict"] == "pass"
    assert original(result)["gates"]["prompt_following"] == "pass"
    assert result["feedback"]["status"] == "submitted"
    assert result["group"]["complete"] is False


@private_folders
def test_the_group_scene_leaves_the_prompt_following_packet_alone(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck, scenes=[*DEFAULT_SCENES, GROUP])
    w.score_experiment(exp)
    asked = Feedback(folder(w, exp)).packet.questions
    assert len(asked) == 16 and all(NOTHING in q.options for q in asked)
    counted = Feedback(folder(w, exp, group=True)).packet.questions
    assert len(counted) == 8 and all("Three" in q.options for q in counted)


@private_folders
def test_both_packets_keep_their_own_answers_without_their_folders(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck, scenes=[*DEFAULT_SCENES, GROUP])
    w.score_experiment(exp)
    submit(w, exp)
    submit(w, exp, nothing_or_three, group=True)
    w.score_experiment(exp)
    shutil.rmtree(folder(w, exp).parent)
    result = w.score_experiment(exp)
    assert original(result)["verdict"] == "pass"
    assert {r["look_like_subject"] for r in result["group"]["images"]} == {"Three"}


@private_folders
def test_an_edited_group_packet_never_blocks_a_pass(lab):
    _, w, (_, ck) = lab
    exp = accept(w, ck, scenes=[*DEFAULT_SCENES, GROUP])
    w.score_experiment(exp)
    submit(w, exp)
    (folder(w, exp, group=True) / "feedback.json").write_text("{}", encoding="utf-8")
    result = w.score_experiment(exp)
    assert original(result)["verdict"] == "pass"
    assert result["group"]["feedback"]["status"] == "invalid"


@private_folders
def test_feedback_command_opens_the_group_packet(lab, capsys, monkeypatch):
    f, w, (_, ck) = lab
    exp = run(w, ck, scenes=["person", "class", GROUP])
    w.score_experiment(exp)
    monkeypatch.chdir(f.root)
    feedback.main(["--experiment", exp, "--group", "--status"])
    assert json.loads(capsys.readouterr().err)["total"] == 8
    with pytest.raises(SystemExit):
        feedback.main(["--review", str(f.root), "--group", "--status"])
    assert "--group" in capsys.readouterr().err


@private_folders
def test_feedback_command_opens_the_packet_by_experiment(lab, capsys, monkeypatch):
    f, w, (_, ck) = lab
    exp = run(w, ck)
    w.score_experiment(exp)
    monkeypatch.chdir(f.root)
    feedback.main(["--experiment", exp, "--status"])
    shown = capsys.readouterr().err
    assert json.loads(shown) == dict(answered=0, total=16, submitted=False, revision=0)
    for args in (["--experiment", "exp-../../x"], ["--experiment", "exp-" + "0" * 32]):
        with pytest.raises(SystemExit):
            feedback.main([*args, "--status"])
    assert str(f.root) not in capsys.readouterr().err


def test_scoring_needs_a_known_experiment(lab):
    _, w, _ = lab
    with pytest.raises(Problem):
        w.score_experiment("exp-" + "0" * 32)
    assert not os.path.exists(folder(w, "exp-" + "0" * 32))
