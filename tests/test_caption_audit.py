"""Caption audit on synthetic folders only. No real images, captions or Fizgig calls."""

import json
import os
from pathlib import Path

import pytest
import test_royale
from platform_marks import fifos, unreadable_files
from pydantic import ValidationError
from test_advisor import checkpoint

from fizgig_mcp import caption_files, review_files
from fizgig_mcp.advisor import interpret, next_check
from fizgig_mcp.caption_audit import (
    Observation,
    advisor_summary,
    audit_captions,
    evidence_id,
)
from fizgig_mcp.caption_files import dropout_share, preprocessing
from fizgig_mcp.caption_policy import UNKNOWN
from fizgig_mcp.experiment_summary import summarize
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader

tour = test_royale.tour

TRIGGER = "zqx"
KNOWN = dict(
    TRAIN_SUBFOLDERS=False,
    FAMILY_MULTI_PERSON=False,
    FAMILY_DOP=False,
    FAMILY_KIND="Standard LoRA",
    FAMILY_REG_ON=False,
    FAMILY_MULTICONCEPT=False,
)


def photo(folder, stem, caption=None, ext=".png", data=None):
    image = folder / f"{stem}{ext}"
    image.write_bytes(data or f"synthetic image {stem}".encode())
    if caption is not None:
        (folder / f"{stem}.txt").write_text(caption, encoding="utf-8")
    return image


def eid(folder, stem, ext=".png"):
    return evidence_id(folder / f"{stem}{ext}", folder / f"{stem}.txt")


def seen(
    key,
    verdict,
    observed=(),
    caption=None,
    source="human",
    attribute="clothing",
):
    return dict(
        evidence_id=key,
        source=source,
        attribute=attribute,
        verdict=verdict,
        caption_phrase=caption,
        observed=list(observed),
    )


def both(key, source="human"):
    """Clothing and hair both reviewed as matching."""
    return [
        seen(key, "matches", source=source),
        seen(key, "matches", source=source, attribute="hair"),
    ]


def snapshot(folder):
    return {
        p.name: (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns)
        for p in sorted(folder.iterdir())
        if not p.is_symlink()
    }


def verdicts(result):
    return {
        item["evidence_id"]: [v["verdict"] for v in item["visual"]] or ["unknown"]
        for item in result["items"]
    }


@pytest.fixture
def four(tmp_path):
    photo(tmp_path, "wrong", f"{TRIGGER}, a woman, wearing a blue suit, in a park")
    photo(tmp_path, "omits", f"{TRIGGER}, a woman, in a park")
    photo(tmp_path, "unseen", f"{TRIGGER}, a woman, wearing a green coat")
    photo(tmp_path, "clean", f"{TRIGGER}, a woman, wearing a red dress")
    obs = [
        seen(
            eid(tmp_path, "wrong"),
            "contradicts",
            ["wearing a red dress"],
            "wearing a blue suit",
        ),
        seen(eid(tmp_path, "omits"), "omits", ["wearing a red dress"]),
        seen(eid(tmp_path, "clean"), "matches", caption="wearing a red dress"),
    ]
    return tmp_path, obs


def test_contradiction_omission_unknown_and_clean(four):
    folder, obs = four
    result = audit_captions(folder, TRIGGER, obs, detail=True)
    by = verdicts(result)
    assert by[eid(folder, "wrong")] == ["contradiction"]
    assert by[eid(folder, "omits")] == ["possible_omission"]
    assert by[eid(folder, "unseen")] == ["unknown"]
    assert by[eid(folder, "clean")] == ["consistent"]
    assert result["visual"] == dict(
        reviewed=3,
        unreviewed=1,
        contradiction=1,
        possible_omission=1,
        consistent=1,
        labels_hidden_attribute=0,
        disputed=0,
        ai_disagreed=0,
        stale_observations=0,
        unapplicable_observations=0,
    )
    assert result["coverage"] == dict(
        clothing=dict(reviewed=3, unreviewed=1), hair=dict(reviewed=0, unreviewed=4)
    )
    assert result["text_checks"]["trigger_missing"] == 0
    assert result["conclusion"] == "inconclusive"


def test_text_only_scan_cannot_judge_visual_accuracy(four):
    folder, _ = four
    result = audit_captions(folder, TRIGGER, None, detail=True)
    assert all(v == ["unknown"] for v in verdicts(result).values())
    assert result["visual"]["reviewed"] == 0
    assert result["visual_accuracy"] == "unknown"
    assert result["conclusion"] == "inconclusive"
    assert not result["proposals"]


def test_proposals_carry_issue_reason_evidence_and_synthetic_diff(four):
    folder, obs = four
    private = audit_captions(
        folder,
        TRIGGER,
        obs,
        policy={"clothing": "describe"},
        detail=True,
        include_text=True,
    )
    proposals = {p["evidence_id"]: p for p in private["proposals"]}
    fix = proposals[eid(folder, "wrong")]
    assert fix["issue"] == "contradiction" and fix["attribute"] == "clothing"
    assert fix["reason"] and fix["evidence"]["sources"] == ["human"]
    assert fix["evidence"]["caption_phrase"] == "wearing a blue suit"
    assert fix["evidence"]["observed"] == ["wearing a red dress"]
    assert fix["before"] == f"{TRIGGER}, a woman, wearing a blue suit, in a park"
    assert fix["after"] == f"{TRIGGER}, a woman, wearing a red dress, in a park"
    add = proposals[eid(folder, "omits")]
    assert add["issue"] == "possible_omission" and not add["decision_required"]
    assert add["after"] == f"{TRIGGER}, a woman, in a park, wearing a red dress"
    assert eid(folder, "clean") not in proposals
    assert eid(folder, "unseen") not in proposals
    assert private["no_change"]["evidence_ids"] == sorted(
        [eid(folder, "clean"), eid(folder, "unseen")]
    )
    # Without include_text, a proposal names the edit but not the caption or phrases.
    plain = audit_captions(
        folder, TRIGGER, obs, policy={"clothing": "describe"}, detail=True
    )
    for p in plain["proposals"]:
        assert "before" not in p and "after" not in p
    dumped = json.dumps(plain)
    for forbidden in ("park", "woman", "suit", "dress"):
        assert forbidden not in dumped


def test_aggregate_hides_text_terms_names_and_paths(four):
    folder, obs = four
    out = json.dumps(audit_captions(folder, TRIGGER, obs))
    for forbidden in (
        "suit",
        "dress",
        "park",
        "woman",
        "wrong",
        "omits",
        str(folder),
        TRIGGER,
        "cap-",
    ):
        assert forbidden not in out


# Finding 2: reviewers state the verdict. Vocabulary never decides it.


def test_reviewer_verdict_decides_not_vocabulary(tmp_path):
    photo(tmp_path, "colour", f"{TRIGGER}, a woman, wearing a blue dress")
    photo(tmp_path, "layers", f"{TRIGGER}, a man, a white shirt, a black jacket")
    photo(tmp_path, "rain", f"{TRIGGER}, a man, wearing a blue suit")
    obs = [
        # Same noun, wrong colour: the reviewer says it contradicts.
        seen(eid(tmp_path, "colour"), "contradicts", ["red dress"], "blue dress"),
        # One visible layer named; the reviewer says the caption matches.
        seen(eid(tmp_path, "layers"), "matches", ["black jacket"]),
        # Outside any vocabulary.
        seen(eid(tmp_path, "rain"), "contradicts", ["yellow raincoat"], "blue suit"),
    ]
    by = verdicts(audit_captions(tmp_path, TRIGGER, obs, detail=True))
    assert by[eid(tmp_path, "colour")] == ["contradiction"]
    assert by[eid(tmp_path, "layers")] == ["consistent"]
    assert by[eid(tmp_path, "rain")] == ["contradiction"]


def test_vocabulary_is_only_an_aggregate_hint(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a dress, with braids")
    photo(tmp_path, "two", f"{TRIGGER}, a woman, in a park")
    result = audit_captions(tmp_path, TRIGGER, None)
    assert result["text_checks"]["mentions"] == dict(clothing=1, hair=1)
    assert "braids" not in caption_files.VOCABULARY["hair"]


def test_contradiction_needs_both_phrases_and_caption_phrase_must_be_in_caption(
    tmp_path,
):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a  blue   suit")
    key = eid(tmp_path, "one")
    for bad in (
        [seen(key, "contradicts", ["red dress"])],
        [seen(key, "contradicts", [], "blue suit")],
        [seen(key, "omits", [])],
        [seen(key, "omits", ["hat"], "blue suit")],
        [seen(key, "not_visible", ["hat"])],
        [seen(key, "matches", caption="green coat")],
    ):
        with pytest.raises((ValueError, ValidationError)):
            audit_captions(tmp_path, TRIGGER, bad, detail=True)
    # Whitespace in the caption is folded before matching (finding 8.1).
    ok = [seen(key, "contradicts", ["red dress"], "wearing a blue suit")]
    result = audit_captions(tmp_path, TRIGGER, ok, detail=True)
    assert verdicts(result)[key] == ["contradiction"]


# Finding 3: disputes keep every source and do not depend on input order.


def test_same_verdict_different_observation_human_decides(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    key = eid(tmp_path, "one")
    ai = seen(key, "contradicts", ["green jacket"], "blue suit", source="ai")
    human = seen(key, "contradicts", ["red dress"], "blue suit")
    first = audit_captions(
        tmp_path, TRIGGER, [ai, human], detail=True, include_text=True
    )
    second = audit_captions(
        tmp_path, TRIGGER, [human, ai], detail=True, include_text=True
    )
    assert first == second
    (vote,) = first["items"][0]["visual"]
    assert vote["verdict"] == "contradiction" and vote["ai_disagreed"] is True
    assert vote["sources"] == dict(ai="contradiction", human="contradiction")
    (proposal,) = first["proposals"]
    assert proposal["evidence"]["observed"] == ["red dress"]
    assert first["visual"]["disputed"] == 0
    assert first["visual"]["ai_disagreed"] == 1


def test_human_verdict_decides_and_ai_disagreement_stays_visible(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    key = eid(tmp_path, "one")
    obs = [
        seen(key, "contradicts", ["red dress"], "blue suit"),
        seen(key, "matches", ["blue suit"], source="ai"),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    (item,) = result["items"]
    (vote,) = item["visual"]
    assert vote["verdict"] == "contradiction" and vote["ai_disagreed"] is True
    assert vote["sources"] == dict(ai="consistent", human="contradiction")
    assert vote["entries"]["ai"]["verdict"] == "matches"
    assert vote["entries"]["human"]["verdict"] == "contradicts"
    assert result["visual"]["disputed"] == 0
    assert result["visual"]["ai_disagreed"] == 1
    assert result["visual"]["contradiction"] == 1
    assert [p["decision_required"] for p in result["proposals"]] == [False]
    assert result["conclusion"] == "inconclusive"


def test_human_corrections_repeat_and_agreement_is_not_flagged(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    photo(tmp_path, "two", f"{TRIGGER}, a man, wearing a blue suit")
    obs = []
    for stem in ("one", "two"):
        key = eid(tmp_path, stem)
        obs += [
            seen(key, "matches", caption="blue suit", source="ai"),
            seen(key, "contradicts", ["black suit"], "blue suit"),
            seen(key, "matches", source="ai", attribute="hair"),
            seen(key, "matches", attribute="hair"),
        ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["conclusion"] == "repeatable_issue"
    assert result["repeatable"][0]["human_confirmed"] == 2
    assert result["visual"]["ai_disagreed"] == 2
    hair = [v for i in result["items"] for v in i["visual"] if v["attribute"] == "hair"]
    assert all(v["ai_disagreed"] is False for v in hair)


def test_agreeing_sources_with_case_and_space_differences_agree(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    key = eid(tmp_path, "one")
    obs = [
        seen(key, "contradicts", ["Red  Dress"], "blue suit"),
        seen(key, "contradicts", ["red dress"], "Blue suit", source="ai"),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert verdicts(result)[key] == ["contradiction"]


# Finding 4 and 9: "clean" is scoped and needs text checks.


def test_clean_needs_both_attributes_text_checks_and_known_scope(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a man, wearing a red dress")
    photo(tmp_path, "two", f"{TRIGGER}, a man, with a ponytail")
    obs = both(eid(tmp_path, "one")) + both(eid(tmp_path, "two"))
    obs.append(seen(eid(tmp_path, "one"), "matches", source="ai"))
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True, settings=KNOWN)
    assert result["conclusion"] == "clean"
    assert result["visual_accuracy"] == "reviewed"
    assert "unchanged" in result["recommendation"]
    # Only hair reviewed: clothing was never checked.
    hair = [o for o in obs if o["attribute"] == "hair"]
    partial = audit_captions(tmp_path, TRIGGER, hair, settings=KNOWN)
    assert partial["conclusion"] == "inconclusive"
    assert partial["visual_accuracy"] == "partial"
    assert partial["coverage"]["clothing"] == dict(reviewed=0, unreviewed=2)
    # Trigger unknown: text checks did not run, so nothing is clean.
    for trigger in ("", None):
        unknown = audit_captions(tmp_path, trigger, obs, settings=KNOWN, detail=True)
        assert unknown["conclusion"] == "inconclusive"
        assert unknown["text_checks"]["trigger_known"] is False
        assert unknown["text_checks"]["trigger_missing"] is None
    # A run that also trains sub-folders is out of scope of this folder.
    wider = audit_captions(
        tmp_path, TRIGGER, obs, settings=dict(KNOWN, TRAIN_SUBFOLDERS=True)
    )
    assert wider["conclusion"] == "inconclusive"


def test_unknown_trigger_still_checks_duplicates(tmp_path):
    photo(tmp_path, "a", "a woman")
    photo(tmp_path, "b", "A  WOMAN")
    text = audit_captions(tmp_path, None, None, detail=True)["text_checks"]
    assert text["duplicate_caption_images"] == 2
    assert text["trigger_position"] is None


def test_multi_caption_modes(tmp_path):
    photo(tmp_path, "lines", f"{TRIGGER}, a woman\na woman in a park")
    photo(tmp_path, "twice", f"{TRIGGER}, a woman\n{TRIGGER}, a portrait")
    on = audit_captions(tmp_path, TRIGGER, None, settings=dict(MULTI_CAPTION=True))
    unknown = audit_captions(tmp_path, TRIGGER, None)
    for result in (on, unknown):
        assert result["text_checks"]["trigger_missing"] == 1
        assert result["text_checks"]["trigger_repeated"] == 0
    off = audit_captions(tmp_path, TRIGGER, None, settings=dict(MULTI_CAPTION=False))
    assert off["text_checks"]["trigger_missing"] == 0
    assert off["text_checks"]["trigger_repeated"] == 1


def test_trigger_position_start_end_middle(tmp_path):
    photo(tmp_path, "start", f"{TRIGGER}, a woman")
    photo(tmp_path, "end", f"a woman, {TRIGGER}.")
    photo(tmp_path, "middle", f"a woman, {TRIGGER}, in a park")
    text = audit_captions(tmp_path, TRIGGER, None)["text_checks"]
    assert text["trigger_position"] == dict(start=1, end=1, middle=1)


# Finding 1: safe file reads.


def test_caption_is_opened_once_and_bound_to_the_bytes_read(tmp_path, monkeypatch):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    key = eid(tmp_path, "one")
    opened = []
    real = os.open

    def spy(path, flags, *a, **kw):
        opened.append((Path(path).name, flags))
        return real(path, flags, *a, **kw)

    monkeypatch.setattr(caption_files.os, "open", spy)
    obs = [seen(key, "matches")]
    audit_captions(tmp_path, TRIGGER, obs, detail=True)
    names = [n for n, _ in opened]
    assert names.count("one.txt") == 1 and names.count("one.png") == 1
    if review_files.NOFOLLOW:
        assert all(f & os.O_NOFOLLOW for _, f in opened)


def test_oversized_and_symlinked_captions_are_never_hashed(tmp_path):
    photo(tmp_path, "huge")
    big = b"x" * (caption_files.LIMIT_BYTES + 10)
    (tmp_path / "huge.txt").write_bytes(big)
    first = eid(tmp_path, "huge")
    (tmp_path / "huge.txt").write_bytes(big[:-1] + b"y")
    assert eid(tmp_path, "huge") == first
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.txt").write_text("one", encoding="utf-8")
    photo(tmp_path, "link")
    (tmp_path / "link.txt").symlink_to(outside / "target.txt")
    linked = eid(tmp_path, "link")
    (outside / "target.txt").write_text("two", encoding="utf-8")
    assert eid(tmp_path, "link") == linked
    result = audit_captions(tmp_path, TRIGGER, None, detail=True)
    assert result["inventory"]["oversized"] == 1
    assert result["inventory"]["symlinked"] == 1


@unreadable_files
def test_unreadable_caption_and_image_do_not_crash(tmp_path):
    photo(tmp_path, "text", f"{TRIGGER}, a woman")
    photo(tmp_path, "pixels", f"{TRIGGER}, a woman")
    photo(tmp_path, "good", f"{TRIGGER}, a woman")
    (tmp_path / "text.txt").chmod(0)
    (tmp_path / "pixels.png").chmod(0)
    try:
        obs = [seen(eid(tmp_path, "good"), "matches")]
        result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
        aggregate = audit_captions(tmp_path, TRIGGER, None)
    finally:
        (tmp_path / "text.txt").chmod(0o644)
        (tmp_path / "pixels.png").chmod(0o644)
    for r in (result, aggregate):
        assert r["inventory"]["unreadable"] == 1
        assert r["inventory"]["unreadable_images"] == 1
    assert result["visual"]["reviewed"] == 1
    assert result["conclusion"] == "inconclusive"


@fifos
def test_fifo_caption_does_not_block(tmp_path):
    photo(tmp_path, "pipe")
    os.mkfifo(tmp_path / "pipe.txt")
    result = audit_captions(tmp_path, TRIGGER, None, detail=True)
    assert result["inventory"]["unreadable"] == 1


# Finding 5: untrusted settings, bounded scans, folder errors.


def test_untrusted_settings_are_not_echoed(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    for ext in ("/home/secret/.caption", ".txt.bak", ".t x t", "." + "a" * 9):
        result = audit_captions(
            tmp_path, TRIGGER, None, settings=dict(DATASET_CAPTION_EXT=ext)
        )
        assert result["preprocessing"]["extension"] == "other"
        assert result["status"] == "other_source"
        assert "secret" not in json.dumps(result)
    assert preprocessing(dict(DATASET_CAPTION_EXT=".TXT2"))["extension"] == ".TXT2"


@pytest.mark.parametrize(
    "value,expected",
    [
        (0.05, 0.05),
        (0.9, 0.5),
        ("Off", 0.0),
        ("0.05", 0.05),
        ("0.10 (strong)", 0.1),
        ("nan", "unknown"),
        ("inf", "unknown"),
        (float("nan"), "unknown"),
        (float("inf"), "unknown"),
        (True, "unknown"),
        ("", "unknown"),
        ("strong", "unknown"),
        (None, "unknown"),
    ],
)
def test_dropout_labels(value, expected):
    assert dropout_share(value) == expected


def test_oversized_folders_are_unavailable_and_bounded(tmp_path, monkeypatch):
    for i in range(4):
        photo(tmp_path, f"p{i}", f"{TRIGGER}, a woman")
    monkeypatch.setattr(caption_files, "LIMIT_IMAGES", 3)
    result = audit_captions(tmp_path, TRIGGER, None)
    assert result["status"] == "unavailable"
    assert "preprocessing" in result
    monkeypatch.setattr(caption_files, "LIMIT_IMAGES", 100)
    monkeypatch.setattr(caption_files, "LIMIT_ENTRIES", 5)
    assert audit_captions(tmp_path, TRIGGER, None)["status"] == "unavailable"
    monkeypatch.setattr(caption_files, "LIMIT_ENTRIES", 8)
    assert audit_captions(tmp_path, TRIGGER, None)["status"] == "audited"


def test_unsafe_folders_are_unavailable(tmp_path):
    (tmp_path / "file").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    for folder in (
        tmp_path / "missing",
        link,
        Path("relative"),
        Path("/"),
        tmp_path / "sub" / "..",
        tmp_path / "file",
    ):
        result = audit_captions(folder, TRIGGER, None)
        assert result["status"] == "unavailable"
        assert "preprocessing" in result
    assert audit_captions(tmp_path, TRIGGER, None)["status"] == "audited"


@unreadable_files
def test_unreadable_folder_is_unavailable_with_preprocessing(tmp_path):
    folder = tmp_path / "locked"
    folder.mkdir()
    photo(folder, "one", f"{TRIGGER}, a woman")
    folder.chmod(0)
    try:
        direct = audit_captions(folder, TRIGGER, None)
        summary = advisor_summary(folder, TRIGGER, None)
    finally:
        folder.chmod(0o755)
    for r in (direct, summary):
        assert r["status"] == "unavailable" and "preprocessing" in r


# Finding 6: upstream transforms and scope.


def test_preprocessing_states_only_what_the_trainer_proves(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    unknown = audit_captions(tmp_path, TRIGGER, None)["preprocessing"]
    assert unknown["trigger_added_when_loading"] is False
    assert unknown["tag_shuffle"] is False
    for key in (
        "extension",
        "caption_dropout",
        "multi_caption",
        "auto_recaption",
        "caption_source",
    ):
        assert unknown[key] == "unknown"
    assert set(unknown["scope"].values()) == {"unknown"}
    assert "UTF-16" in unknown["non_utf8"]
    known = audit_captions(
        tmp_path,
        TRIGGER,
        None,
        settings=dict(
            KNOWN,
            DATASET_CAPTION_EXT=".txt",
            CAPTION_DROPOUT=0.05,
            MULTI_CAPTION=False,
            KREA2_AUTO_RECAPTION=True,
        ),
    )
    pre = known["preprocessing"]
    assert pre["extension"] == ".txt" and pre["caption_dropout"] == 0.05
    assert pre["multi_caption"] is False and pre["auto_recaption"] is True
    assert pre["caption_source"].startswith("same-stem caption file")
    assert pre["known_limits"] == ["auto_recaption"]
    other = audit_captions(
        tmp_path, TRIGGER, None, settings=dict(DATASET_CAPTION_EXT=".caption")
    )
    assert other["status"] == "other_source"
    assert other["visual_accuracy"] == "unknown"


@pytest.mark.parametrize(
    "change,limit",
    [
        (dict(TRAIN_SUBFOLDERS=True), "subfolders"),
        (dict(FAMILY_MULTI_PERSON=True), "multi_person"),
        (dict(FAMILY_DOP=True), "dop"),
        (dict(FAMILY_KIND="Edit (original + edited photo pairs)"), "kind"),
        (dict(FAMILY_KIND="slider"), "kind"),
        (dict(FAMILY_REG_ON=True, FAMILY_REG_CAPTION="a photo"), "regularisation"),
        (dict(FAMILY_MULTICONCEPT=True), "multiconcept"),
        (
            dict(FAMILY_KIND="finetune", FAMILY_FT_REG_DIR="/data/reg"),
            "ft_regularisation",
        ),
        (
            dict(
                FAMILY_KIND=None,
                FAMILY_FT=True,
                FAMILY_EDIT=False,
                FAMILY_SLIDER=False,
                FAMILY_FT_REG_DIR=" r ",
            ),
            "ft_regularisation",
        ),
        (dict(KREA2_AUTO_RECAPTION=True), "auto_recaption"),
    ],
)
def test_transforms_and_scope_are_known_limits(change, limit):
    pre = preprocessing(dict(KNOWN, **change))
    assert limit in pre["known_limits"]
    assert pre["caption_source"] == "same-stem caption file, changed by known_limits"
    for key in [k for k in KNOWN if k not in change]:
        absent = preprocessing({k: v for k, v in KNOWN.items() if k != key})
        assert absent["caption_source"] == "unknown"


def test_duplicate_stems_count_only_captioned_images(tmp_path):
    photo(tmp_path, "bare", None, ext=".jpg")
    photo(tmp_path, "bare", None, ext=".png")
    photo(tmp_path, "dup", f"{TRIGGER}, a woman", ext=".jpg")
    photo(tmp_path, "dup", None, ext=".png")
    result = audit_captions(tmp_path, TRIGGER, None)
    assert result["inventory"]["duplicate_stems"] == 2
    assert result["inventory"]["missing"] == 2


# Finding 7: repeatable issues are gated.


def repeated(folder, source="human", extra=()):
    for stem in ("one", "two", "three"):
        photo(folder, stem, f"{TRIGGER}, a man, wearing a black suit")
    obs = [
        seen(eid(folder, s), "contradicts", ["red dress"], "black suit", source=source)
        for s in ("one", "two")
    ]
    return obs + list(extra)


def test_repeatable_issue_needs_two_human_confirmations(tmp_path):
    obs = repeated(tmp_path)
    obs.append(seen(eid(tmp_path, "three"), "matches"))
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["conclusion"] == "repeatable_issue"
    assert result["repeatable"] == [
        dict(
            issue="contradiction",
            attribute="clothing",
            images=2,
            human_confirmed=2,
            share=round(2 / 3, 3),
            status="repeatable",
        )
    ]
    assert "unchanged" not in result["recommendation"]


def test_ai_only_repeat_needs_human_confirmation(tmp_path):
    result = audit_captions(tmp_path, TRIGGER, repeated(tmp_path, "ai"), detail=True)
    assert result["conclusion"] == "needs_human_confirmation"
    (entry,) = result["repeatable"]
    assert entry["status"] == "needs_human_confirmation"
    assert entry["human_confirmed"] == 0
    assert "unchanged" in result["recommendation"]


def test_file_issues_block_a_repeatable_issue(tmp_path):
    obs = repeated(tmp_path)
    photo(tmp_path, "one", None, ext=".jpg")  # a second captioned "one"
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["inventory"]["duplicate_stems"] == 2
    assert result["conclusion"] == "inconclusive"
    assert "duplicate_stems" in result["blocked_by"]
    (tmp_path / "one.jpg").unlink()
    photo(tmp_path, "notrigger", "a man")
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["conclusion"] == "inconclusive"
    assert result["blocked_by"] == ["trigger_missing"]


def test_single_contradiction_is_inconclusive(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a man, wearing a black suit")
    photo(tmp_path, "two", f"{TRIGGER}, a man, wearing a red dress")
    obs = [
        seen(eid(tmp_path, "one"), "contradicts", ["red dress"], "black suit"),
        seen(eid(tmp_path, "two"), "matches"),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["conclusion"] == "inconclusive"
    assert "unchanged" in result["recommendation"]


def test_same_apron_omitted_under_auto_is_not_an_edit(tmp_path):
    for stem in ("one", "two"):
        photo(tmp_path, stem, f"{TRIGGER}, a man, in a kitchen")
    obs = [
        seen(eid(tmp_path, s), "omits", ["wearing an apron"]) for s in ("one", "two")
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["conclusion"] == "inconclusive"
    assert result["repeatable"] == []
    assert result["proposals"] == []


def test_hidden_attribute_named_in_caption_is_its_own_issue(tmp_path):
    for stem in ("crop", "face"):
        photo(tmp_path, stem, f"{TRIGGER}, close-up face, wearing a hoodie")
    obs = [
        seen(eid(tmp_path, s), "not_visible", caption="wearing a hoodie")
        for s in ("crop", "face")
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert verdicts(result)[eid(tmp_path, "crop")] == ["labels_hidden_attribute"]
    assert result["visual"]["labels_hidden_attribute"] == 2
    assert result["visual"]["contradiction"] == 0
    assert result["conclusion"] == "inconclusive"
    assert all(p["decision_required"] for p in result["proposals"])
    # Not visible and not named: nothing to correct.
    photo(tmp_path, "plain", f"{TRIGGER}, close-up face")
    quiet = [seen(eid(tmp_path, "plain"), "not_visible")]
    plain = audit_captions(tmp_path, TRIGGER, quiet, detail=True)
    assert verdicts(plain)[eid(tmp_path, "plain")] == ["consistent"]


# Finding 8: whitespace phrases and unapplicable observations.


def test_whitespace_phrase_is_refused(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    key = eid(tmp_path, "one")
    for bad in (
        [seen(key, "omits", ["   "])],
        [seen(key, "matches", caption="  ")],
    ):
        with pytest.raises(ValidationError):
            audit_captions(tmp_path, TRIGGER, bad, detail=True)


def test_observations_on_unreadable_captions_are_counted(tmp_path):
    photo(tmp_path, "nofile")
    photo(tmp_path, "blank", "  ")
    obs = [
        seen(eid(tmp_path, "nofile"), "omits", ["red dress"]),
        seen(eid(tmp_path, "blank"), "omits", ["red dress"]),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["visual"]["unapplicable_observations"] == 2
    assert result["visual"]["reviewed"] == 0


# Finding 9: advisor wording matches what ran.


def test_advisor_summary_on_empty_folder_and_unknown_trigger(tmp_path):
    empty = advisor_summary(tmp_path, TRIGGER, None)
    assert empty["inventory"]["images"] == 0
    assert "no caption file issue" not in empty["finding"]
    assert "no eligible image" in empty["finding"]
    photo(tmp_path, "one", "a woman")
    unknown = advisor_summary(tmp_path, "", None)
    assert "no caption file issue" not in unknown["finding"]
    assert "trigger" in unknown["finding"]
    limited = advisor_summary(tmp_path, TRIGGER, dict(KNOWN, TRAIN_SUBFOLDERS=True))
    assert "settings" in limited["finding"]


def test_shared_caption_file_counts_per_image(tmp_path):
    photo(tmp_path, "dup", "a woman", ext=".jpg")
    photo(tmp_path, "dup", None, ext=".png")
    text = audit_captions(tmp_path, TRIGGER, None)["text_checks"]
    assert text["trigger_missing"] == 2
    assert text["duplicate_caption_images"] == 2


# Finding 10: never propose a half-corrected caption.


def test_no_partial_rewrites(tmp_path):
    photo(tmp_path, "lines", f"{TRIGGER}, wearing a blue suit\n{TRIGGER}, a portrait")
    photo(tmp_path, "span", f"{TRIGGER}, wearing a blue suit, a green coat")
    photo(tmp_path, "trig", f"{TRIGGER} wearing a blue suit, a woman")
    photo(tmp_path, "addline", f"{TRIGGER}, a woman\n{TRIGGER}, a portrait")
    obs = [
        seen(eid(tmp_path, "lines"), "contradicts", ["red dress"], "blue suit"),
        seen(
            eid(tmp_path, "span"),
            "contradicts",
            ["red dress"],
            "blue suit, a green coat",
        ),
        seen(eid(tmp_path, "trig"), "contradicts", ["red dress"], "blue suit"),
        seen(eid(tmp_path, "addline"), "omits", ["red dress"]),
    ]
    result = audit_captions(
        tmp_path,
        TRIGGER,
        obs,
        policy={"clothing": "describe"},
        detail=True,
        include_text=True,
    )
    assert len(result["proposals"]) == 4
    assert all(p["after"] is None for p in result["proposals"])


# Finding 11 and general behaviour.


@pytest.mark.parametrize("change", ["caption", "image"])
def test_changed_files_make_observations_stale(tmp_path, change):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    obs = [seen(eid(tmp_path, "one"), "contradicts", ["red dress"], "blue suit")]
    if change == "caption":
        (tmp_path / "one.txt").write_text(
            f"{TRIGGER}, a woman, wearing a red dress", encoding="utf-8"
        )
    else:
        (tmp_path / "one.png").write_bytes(b"different pixels")
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["visual"]["stale_observations"] == 1
    assert result["visual"]["reviewed"] == 0
    assert verdicts(result) == {eid(tmp_path, "one"): ["unknown"]}
    assert not result["proposals"]


def test_invalid_observations_are_refused(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    key = eid(tmp_path, "one")
    for bad in (
        [seen(key, "matches"), seen(key, "matches")],
        [dict(seen(key, "matches"), extra=1)],
        [dict(seen(key, "matches"), verdict="maybe")],
        [seen("view-0123456789abcdef01234567", "matches")],
        [seen(key, "omits", ["line\nbreak"])],
    ):
        with pytest.raises((ValueError, ValidationError)):
            audit_captions(tmp_path, TRIGGER, bad, detail=True)


def test_text_checks_reuse_eligibility_and_handle_hostile_files(tmp_path):
    photo(tmp_path, "dup", f"{TRIGGER}, a woman", ext=".jpg")
    photo(tmp_path, "dup", None, ext=".png")
    photo(tmp_path, "repeat", f"{TRIGGER}, a woman, {TRIGGER}")
    photo(tmp_path, "glued", f"{TRIGGER}s, a woman")
    photo(tmp_path, "copy1", "a woman, in a park")
    photo(tmp_path, "copy2", "A  woman,  in a PARK")
    photo(tmp_path, "lines", f"{TRIGGER}, a woman\n{TRIGGER}, a portrait")
    photo(tmp_path, "nofile")
    photo(tmp_path, "blank", "  \n ")
    photo(tmp_path, "latin")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9 " + TRIGGER.encode())
    photo(tmp_path, "huge")
    (tmp_path / "huge.txt").write_bytes(b"x" * 65537)
    photo(tmp_path, "linked")
    (tmp_path / "linked.txt").symlink_to(tmp_path / "repeat.txt")
    photo(tmp_path, "real-MaskLabel")
    (tmp_path / "alias.png").symlink_to(tmp_path / "repeat.png")
    (tmp_path / "notes.doc").write_text("ignored", encoding="utf-8")
    (tmp_path / "skip.avif").write_bytes(b"not counted")
    before = snapshot(tmp_path)
    result = audit_captions(tmp_path, TRIGGER, None, detail=True)
    assert snapshot(tmp_path) == before
    inv = result["inventory"]
    assert inv["images"] == 12
    assert inv["duplicate_stems"] == 2
    assert (inv["missing"], inv["empty"]) == (1, 1)
    assert (inv["non_utf8"], inv["oversized"], inv["symlinked"]) == (1, 1, 1)
    text = result["text_checks"]
    assert text["trigger_repeated"] == 1  # multi-caption unknown: lines stand alone
    assert text["trigger_inside_word"] == 1
    assert text["trigger_missing"] == 2  # copy1 and copy2
    assert text["duplicate_caption_images"] == 4  # copies, and both dup images
    assert text["multiline"] == 1
    assert text["trigger_position"] == dict(start=4, end=0, middle=0)
    assert result["conclusion"] == "inconclusive"
    assert "/" not in json.dumps(audit_captions(tmp_path, TRIGGER, None))


def test_advisor_adds_one_caption_finding_and_check(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    for i in range(6):
        (f.folder / f"ref{i}.txt").write_text(
            "TOKEN, private caption" if i else "other_token", encoding="utf-8"
        )
    before = snapshot(f.folder)
    db = w.store.database.read_bytes()
    reader = Workbench(w.client, SnapshotReader(w.client.url))
    out = reader.review_sample_prompts(ck, advisor=True)
    audit = out["observations"]["caption_audit"]
    assert audit["status"] == "audited"
    assert audit["visual_accuracy"] == "unknown"
    assert audit["text_checks"]["trigger_inside_word"] == 1
    assert isinstance(audit["finding"], str) and audit["finding"]
    check = audit["check"]
    assert check["test"] and check["criterion"] and check["additional_renders"] == 0
    assert "items" not in audit and "proposals" not in audit
    dumped = json.dumps(out).casefold()
    for forbidden in ("private caption", "ref0", "token", str(f.root), "cap-"):
        assert forbidden.casefold() not in dumped
    assert out["training_change"] is None
    assert snapshot(f.folder) == before
    assert not f.posts and w.store.database.read_bytes() == db


def test_caption_audit_does_not_change_advice(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    for i in range(6):
        (f.folder / f"ref{i}.txt").write_text("a person", encoding="utf-8")
    (f.folder / "ref0.txt").write_bytes(b"\xff\xfe\x00")
    out = w.review_sample_prompts(ck, advisor=True)
    obs = out["observations"]
    assert obs["caption_audit"]["inventory"]["non_utf8"] == 1
    swapped = dict(obs, caption_audit=dict(status="unknown", conclusion="clean"))
    action = next_check(obs)
    assert next_check(swapped) == action
    assert out["next_check"] == action["next_check"]
    assert interpret(swapped) == interpret(obs) == out["interpretation"]
    assert summarize(swapped, action["next_check"]) == out["experiment_summary"]


def test_saved_only_keeps_caption_coverage_unknown(tour):
    f, w, run = tour
    ck = checkpoint(w, run)
    reader = Workbench(w.client, SnapshotReader(w.client.url))
    reader.api = lambda *a, **kw: pytest.fail("offline advisor called Fizgig")
    out = reader.review_sample_prompts(ck, advisor=True, saved_only=True)
    assert out["observations"]["captions"] is None
    assert out["observations"]["caption_audit"] == dict(
        status="unknown", visual_accuracy="unknown", policy=UNKNOWN
    )


def test_symlinked_images_and_masks_stay_out(tmp_path):
    photo(tmp_path, "real", f"{TRIGGER}, a woman")
    os.symlink(tmp_path / "real.png", tmp_path / "alias.png")
    photo(tmp_path, "real-masklabel", "mask")
    result = audit_captions(tmp_path, TRIGGER, None, detail=True)
    assert result["inventory"]["images"] == 1 and len(result["items"]) == 1


# Round 3, finding 1: an empty caption trains as "" and blocks a repeatable issue.


def test_empty_caption_blocks_a_repeatable_issue(tmp_path):
    obs = repeated(tmp_path)
    photo(tmp_path, "blank", "   ")
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert result["inventory"]["empty"] == 1
    assert result["conclusion"] == "inconclusive"
    assert result["blocked_by"] == ["empty"]


# Round 3, finding 2: disputes keep each source's own entry.


def test_dispute_keeps_each_source_entry_with_text(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    key = eid(tmp_path, "one")
    ai = seen(key, "contradicts", ["green jacket"], "blue suit", source="ai")
    human = seen(key, "contradicts", ["red dress"], "blue suit")
    private = audit_captions(
        tmp_path, TRIGGER, [ai, human], detail=True, include_text=True
    )
    (vote,) = private["items"][0]["visual"]
    assert vote["verdict"] == "contradiction" and vote["ai_disagreed"] is True
    assert vote["entries"] == dict(
        ai=dict(
            verdict="contradicts",
            mapped_verdict="contradiction",
            caption_phrase="blue suit",
            observed=["green jacket"],
        ),
        human=dict(
            verdict="contradicts",
            mapped_verdict="contradiction",
            caption_phrase="blue suit",
            observed=["red dress"],
        ),
    )
    plain = audit_captions(tmp_path, TRIGGER, [ai, human], detail=True)
    (vote,) = plain["items"][0]["visual"]
    assert vote["entries"] == dict(
        ai=dict(verdict="contradicts", mapped_verdict="contradiction"),
        human=dict(verdict="contradicts", mapped_verdict="contradiction"),
    )
    dumped = json.dumps(plain)
    for forbidden in ("suit", "jacket", "dress", "woman"):
        assert forbidden not in dumped


def test_matches_against_not_visible_dispute_shows_raw_verdicts(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman, wearing a blue suit")
    key = eid(tmp_path, "one")
    obs = [seen(key, "matches", source="ai"), seen(key, "not_visible")]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    (vote,) = result["items"][0]["visual"]
    assert vote["verdict"] == "consistent" and vote["ai_disagreed"] is True
    assert vote["entries"] == dict(
        ai=dict(verdict="matches", mapped_verdict="consistent"),
        human=dict(verdict="not_visible", mapped_verdict="consistent"),
    )


# Round 3, finding 3: AI-only contradictions always need a decision.


def test_ai_only_contradiction_proposals_need_a_decision(tmp_path):
    result = audit_captions(
        tmp_path, TRIGGER, repeated(tmp_path, "ai"), detail=True, include_text=True
    )
    assert result["conclusion"] == "needs_human_confirmation"
    assert result["proposals"] and all(
        p["decision_required"] for p in result["proposals"]
    )
    obs = repeated(tmp_path)
    obs.append(
        seen(
            eid(tmp_path, "three"),
            "contradicts",
            ["red dress"],
            "black suit",
            source="ai",
        )
    )
    mixed = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert mixed["conclusion"] == "repeatable_issue"
    needed = {p["evidence_id"]: p["decision_required"] for p in mixed["proposals"]}
    assert needed == {
        eid(tmp_path, "one"): False,
        eid(tmp_path, "two"): False,
        eid(tmp_path, "three"): True,
    }


# Round 3, finding 4: more upstream settings change scope or text.


def test_finetune_regularisation_and_recaption_scope(tmp_path):
    none = preprocessing(dict(KNOWN, FAMILY_KIND="finetune", FAMILY_FT_REG_DIR=""))
    assert (
        none["known_limits"] == []
        and none["caption_source"] == caption_files.PLAIN_SOURCE
    )
    assert none["scope"]["ft_regularisation"] is False
    absent = preprocessing(dict(KNOWN, FAMILY_KIND="finetune"))
    assert absent["scope"]["ft_regularisation"] == "unknown"
    assert absent["caption_source"] == "unknown"
    lora = preprocessing(dict(KNOWN, FAMILY_FT_REG_DIR="/data/reg"))
    assert lora["scope"]["ft_regularisation"] is False and lora["known_limits"] == []
    photo(tmp_path, "one", f"{TRIGGER}, a man, wearing a red dress")
    obs = both(eid(tmp_path, "one"))
    assert (
        audit_captions(tmp_path, TRIGGER, obs, settings=KNOWN)["conclusion"] == "clean"
    )
    for change in (
        dict(KREA2_AUTO_RECAPTION=True),
        dict(FAMILY_MULTICONCEPT=True),
        dict(FAMILY_KIND="finetune", FAMILY_FT_REG_DIR="/data/reg"),
    ):
        settings = dict(KNOWN, **change)
        assert (
            audit_captions(tmp_path, TRIGGER, obs, settings=settings)["conclusion"]
            == "inconclusive"
        )
        assert "settings" in advisor_summary(tmp_path, TRIGGER, settings)["finding"]


# Round 3, finding 5: no half-corrected or no-op rewrite.


def test_rewrite_refuses_repeats_carriage_returns_and_no_ops(tmp_path):
    photo(tmp_path, "twice", f"{TRIGGER}, wearing a blue suit over a blue suit")
    photo(tmp_path, "cr", f"{TRIGGER}, wearing a blue suit\r{TRIGGER}, a portrait")
    photo(tmp_path, "cradd", f"{TRIGGER}, a woman\r{TRIGGER}, a portrait")
    photo(tmp_path, "fold", f"{TRIGGER}, wearing a weiße robe")
    obs = [
        seen(eid(tmp_path, "twice"), "contradicts", ["red dress"], "blue suit"),
        seen(eid(tmp_path, "cr"), "contradicts", ["red dress"], "blue suit"),
        seen(eid(tmp_path, "cradd"), "omits", ["red dress"]),
        seen(eid(tmp_path, "fold"), "contradicts", ["red dress"], "WEISSE ROBE"),
    ]
    result = audit_captions(
        tmp_path,
        TRIGGER,
        obs,
        policy={"clothing": "describe"},
        detail=True,
        include_text=True,
    )
    assert len(result["proposals"]) == 4
    assert all(p["after"] is None for p in result["proposals"])


# Round 3, finding 7: a blank trigger is unknown; an unknown trigger blocks contradiction rewrites.


def test_blank_trigger_is_unknown_and_blocks_rewrites(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER} wearing a blue suit, a woman")
    obs = [seen(eid(tmp_path, "one"), "contradicts", ["red dress"], "blue suit")]
    for trigger in ("   ", None, ""):
        result = audit_captions(tmp_path, trigger, obs, detail=True, include_text=True)
        assert result["text_checks"]["trigger_known"] is False
        assert result["text_checks"]["trigger_missing"] is None
        (p,) = result["proposals"]
        assert p["after"] is None
    padded = audit_captions(tmp_path, f"  {TRIGGER} ", None, settings=KNOWN)
    assert padded["text_checks"]["trigger_known"] is True
    assert padded["text_checks"]["trigger_missing"] == 0


def test_public_import_path_is_kept():
    assert Observation.__module__ == "fizgig_mcp.caption_audit"
    assert evidence_id is caption_files.evidence_id


# Caption review page: cached image hashes are reused, and a larger observation limit.


def test_precomputed_image_hashes_are_reused(tmp_path, monkeypatch):
    import hashlib

    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    photo(tmp_path, "two", f"{TRIGGER}, a man")
    expected = audit_captions(tmp_path, TRIGGER, None, detail=True)
    known = {
        p.name: (
            caption_files.stat_signature(p.stat()),
            hashlib.sha256(p.read_bytes()).hexdigest(),
        )
        for p in tmp_path.glob("*.png")
    }
    calls = []
    real = hashlib.file_digest
    monkeypatch.setattr(
        hashlib, "file_digest", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    reused = audit_captions(tmp_path, TRIGGER, None, detail=True, image_hashes=known)
    assert calls == [] and reused == expected
    partial = audit_captions(
        tmp_path, TRIGGER, None, detail=True, image_hashes={"one.png": known["one.png"]}
    )
    assert len(calls) == 1 and partial == expected


def test_observation_limit_can_be_raised(tmp_path):
    photo(tmp_path, "one", f"{TRIGGER}, a woman")
    key = eid(tmp_path, "one")
    many = [seen("cap-" + f"{n:024x}", "matches") for n in range(300)]
    with pytest.raises(ValidationError):
        audit_captions(tmp_path, TRIGGER, many)
    result = audit_captions(tmp_path, TRIGGER, many + [seen(key, "matches")], limit=600)
    assert result["visual"]["stale_observations"] == 300
