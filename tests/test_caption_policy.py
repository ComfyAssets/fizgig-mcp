"""Per-attribute caption policy (bind / describe / auto) on synthetic folders only."""

import json

import pytest
from platform_marks import private_folders

from fizgig_mcp.caption_audit import advisor_summary, audit_captions, evidence_id
from fizgig_mcp.caption_review_state import HUMAN_FILE, Malformed, Review, ReviewError

TRIGGER = "zqx"
PNG = b"\x89PNG\r\n\x1a\n" + b"synthetic"


def photo(folder, stem, caption):
    (folder / f"{stem}.png").write_bytes(PNG + stem.encode())
    (folder / f"{stem}.txt").write_text(caption, encoding="utf-8")


def eid(folder, stem):
    return evidence_id(folder / f"{stem}.png", folder / f"{stem}.txt")


def seen(key, verdict, attribute="hair", observed=(), caption=None, source="human"):
    return dict(
        evidence_id=key,
        source=source,
        attribute=attribute,
        verdict=verdict,
        caption_phrase=caption,
        observed=list(observed),
    )


def hair(result):
    return result["policy"]["attributes"]["hair"]


@pytest.fixture
def folder(tmp_path):
    photo(tmp_path, "a", f"{TRIGGER}, a woman, long hair")
    photo(tmp_path, "b", f"{TRIGGER}, a woman, in a park")
    photo(tmp_path, "c", f"{TRIGGER}, a woman, at a desk")
    return tmp_path


# ---------------------------------------------------------------- audit


def test_default_policy_is_auto_for_every_policy_attribute(folder):
    result = audit_captions(folder, TRIGGER, [])
    attrs = result["policy"]["attributes"]
    assert set(attrs) == {"clothing", "hair"}
    assert {a["policy"] for a in attrs.values()} == {"auto"}
    assert {a["variation"] for a in attrs.values()} == {"unknown"}
    assert {a["status"] for a in attrs.values()} == {"unknown"}


def test_bind_flags_reviewer_and_text_hint_leaks(folder):
    obs = [
        seen(eid(folder, "a"), "matches", caption="long hair"),
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
    ]
    result = audit_captions(folder, TRIGGER, obs, policy=dict(hair="bind"), detail=True)
    h = hair(result)
    assert h["policy"] == "bind" and h["expected"] == "omit"
    assert h["leaks"] == dict(images=1, human_confirmed=1, text_hint=1)
    assert h["status"] == "leak"
    found = result["policy_findings"]
    assert found == [
        dict(
            evidence_id=eid(folder, "a"),
            finding="policy_leak",
            attribute="hair",
            basis="reviewer",
            human_confirmed=True,
        )
    ]


def test_text_hint_leak_without_any_review(folder):
    result = audit_captions(folder, TRIGGER, [], policy=dict(hair="bind"), detail=True)
    assert hair(result)["leaks"]["text_hint"] == 1
    assert hair(result)["status"] == "leak"
    assert [f["basis"] for f in result["policy_findings"]] == ["text_hint"]
    assert result["policy"]["repeatable"] == []


def test_bind_omissions_are_policy_consistent_and_not_repeatable(folder):
    obs = [
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
        seen(eid(folder, "c"), "omits", observed=["short hair"]),
    ]
    auto = audit_captions(folder, TRIGGER, obs, detail=True)
    assert [r["issue"] for r in auto["repeatable"]] == ["possible_omission"]
    bound = audit_captions(folder, TRIGGER, obs, policy=dict(hair="bind"), detail=True)
    assert bound["repeatable"] == []
    assert hair(bound)["policy_consistent_omissions"] == 2
    assert hair(bound)["omissions"] == dict(images=0, human_confirmed=0)
    assert bound["proposals"] == []
    assert eid(folder, "b") in bound["no_change"]["evidence_ids"]


def test_describe_turns_omissions_into_correctable_policy_omissions(folder):
    obs = [
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
        seen(eid(folder, "c"), "omits", observed=["long hair"]),
    ]
    result = audit_captions(
        folder, TRIGGER, obs, policy=dict(hair="describe"), detail=True
    )
    h = hair(result)
    assert h["omissions"] == dict(images=2, human_confirmed=2)
    assert h["status"] == "omission"
    assert result["policy"]["repeatable"] == [
        dict(
            issue="policy_omission",
            attribute="hair",
            images=2,
            human_confirmed=2,
            status="repeatable",
        )
    ]
    assert result["conclusion"] == "repeatable_issue"
    assert "policy" in result["recommendation"]
    assert {p["policy_finding"] for p in result["proposals"]} == {"policy_omission"}
    assert not any(p["decision_required"] for p in result["proposals"])


def test_ai_only_policy_omissions_need_human_confirmation(folder):
    obs = [
        seen(eid(folder, s), "omits", observed=["long hair"], source="ai")
        for s in ("b", "c")
    ]
    result = audit_captions(folder, TRIGGER, obs, policy=dict(hair="describe"))
    assert result["conclusion"] == "needs_human_confirmation"
    assert result["policy"]["repeatable"][0]["status"] == "needs_human_confirmation"


def test_auto_flags_omissions_only_where_reviewed_values_vary(folder):
    varied = [
        seen(eid(folder, "a"), "matches", caption="long hair"),
        seen(eid(folder, "b"), "omits", observed=["short hair"]),
    ]
    result = audit_captions(folder, TRIGGER, varied)
    h = hair(result)
    assert h["variation"] == "varies" and h["expected"] == "describe"
    assert h["omissions"] == dict(images=1, human_confirmed=1)
    assert h["note"] is None
    same = [
        seen(eid(folder, "a"), "matches", caption="Long  hair"),
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
    ]
    result = audit_captions(folder, TRIGGER, same)
    h = hair(result)
    assert h["variation"] == "consistent" and h["expected"] == "omit"
    assert h["omissions"]["images"] == 0 and h["status"] == "ok"


def test_auto_with_one_reviewed_image_is_unknown(folder):
    obs = [seen(eid(folder, "b"), "omits", observed=["short hair"])]
    h = hair(audit_captions(folder, TRIGGER, obs))
    assert h["variation"] == "unknown" and h["status"] == "unknown"
    assert h["reviewed"] == 1 and h["omissions"]["images"] == 0


def test_consistent_attribute_always_gets_a_variety_note(folder):
    obs = [
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
        seen(eid(folder, "c"), "omits", observed=["long hair"]),
    ]
    for policy in ("bind", "describe", "auto"):
        result = audit_captions(folder, TRIGGER, obs, policy=dict(hair=policy))
        note = hair(result)["note"]
        assert note and "variety" in note and "prompt control" in note
        assert note in result["policy"]["notes"]


def test_hidden_attribute_is_not_a_value_and_human_decides(folder):
    obs = [
        seen(eid(folder, "a"), "not_visible"),
        seen(eid(folder, "b"), "omits", observed=["short hair"], source="ai"),
        seen(eid(folder, "b"), "omits", observed=["long hair"]),
        seen(eid(folder, "c"), "omits", observed=["long hair"]),
    ]
    h = hair(audit_captions(folder, TRIGGER, obs))
    assert h["reviewed"] == 2 and h["variation"] == "consistent"


def test_invalid_policy_is_rejected(folder):
    with pytest.raises(ValueError):
        audit_captions(folder, TRIGGER, [], policy=dict(hair="ignore"))
    with pytest.raises(ValueError):
        audit_captions(folder, TRIGGER, [], policy=dict(shoes="bind"))


def test_bind_leak_blocks_clean(folder):
    obs = []
    for stem in ("a", "b", "c"):
        key = eid(folder, stem)
        obs.append(seen(key, "matches", "clothing", caption="a woman"))
    obs.append(seen(eid(folder, "a"), "matches", caption="long hair"))
    obs.append(seen(eid(folder, "b"), "not_visible"))
    obs.append(seen(eid(folder, "c"), "not_visible"))
    settings = dict(
        TRAIN_SUBFOLDERS=False,
        FAMILY_MULTI_PERSON=False,
        FAMILY_DOP=False,
        FAMILY_KIND="Standard LoRA",
        FAMILY_REG_ON=False,
        FAMILY_MULTICONCEPT=False,
    )
    auto = audit_captions(folder, TRIGGER, obs, settings=settings)
    assert auto["conclusion"] == "clean"
    bound = audit_captions(
        folder, TRIGGER, obs, settings=settings, policy=dict(hair="bind")
    )
    assert bound["conclusion"] == "inconclusive"


def test_advisor_reports_policy_unknown(folder):
    out = advisor_summary(folder, TRIGGER, None)
    assert out["policy"]["status"] == "unknown"
    assert "attributes" not in out["policy"]


# ---------------------------------------------------------------- review state


@pytest.fixture
def review(folder, tmp_path_factory):
    private = tmp_path_factory.mktemp("review")
    obs = [
        seen(eid(folder, "a"), "matches", caption="long hair", source="ai"),
        seen(eid(folder, "b"), "omits", observed=["short hair"], source="ai"),
    ]
    (private / "observations.json").write_text(json.dumps(obs), encoding="utf-8")
    return folder, private


@private_folders
def test_review_saves_policy_and_reports_findings(review):
    folder, private = review
    page = Review(folder, private, TRIGGER)
    assert page.data()["policy"] == dict(clothing="auto", hair="auto")
    page.apply(dict(op="policy", revision=0, attribute="hair", value="bind"))
    data = page.data()
    assert data["policy"] == dict(clothing="auto", hair="bind")
    summary = data["summary"]["policy"]
    assert summary["attributes"]["hair"]["status"] == "leak"
    assert summary["attributes"]["hair"]["policy_consistent_omissions"] == 1
    saved = json.loads((private / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["version"] == 2
    assert saved["policy"] == dict(clothing="auto", hair="bind")
    assert "intent" not in saved


@private_folders
def test_policy_request_is_strict(review):
    page = Review(*review, TRIGGER)
    for bad in (
        dict(op="policy", revision=0, attribute="hair", value="ignore"),
        dict(op="policy", revision=0, attribute="other", value="bind"),
        dict(op="policy", revision=0, attribute="hair", value=True),
        dict(op="intent", revision=0, attribute="hair", value=True),
    ):
        with pytest.raises(Malformed):
            page.apply(bad)


@private_folders
@pytest.mark.parametrize(
    ("intent", "expected"),
    [
        (dict(hair=True, clothing=False), dict(hair="bind", clothing="auto")),
        (dict(hair=False, clothing=True), dict(hair="auto", clothing="bind")),
        (dict(), dict(hair="auto", clothing="auto")),
    ],
)
def test_version_one_intent_migrates_to_policy(review, intent, expected):
    folder, private = review
    old = dict(version=1, revision=4, observations=[], notes=[], intent=intent)
    (private / HUMAN_FILE).write_text(json.dumps(old), encoding="utf-8")
    page = Review(folder, private, TRIGGER)
    data = page.data()
    assert data["policy"] == expected and data["revision"] == 4
    page.apply(dict(op="policy", revision=4, attribute="clothing", value="describe"))
    saved = json.loads((private / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["version"] == 2 and saved["revision"] == 5
    assert saved["policy"] == dict(expected, clothing="describe")
    assert "intent" not in saved


@private_folders
def test_version_one_without_version_field_still_loads(review):
    folder, private = review
    old = dict(revision=1, intent=dict(hair=True))
    (private / HUMAN_FILE).write_text(json.dumps(old), encoding="utf-8")
    assert Review(folder, private, TRIGGER).data()["policy"]["hair"] == "bind"


@pytest.mark.parametrize(
    "bad",
    [
        dict(version=2, policy=dict(hair="ignore")),
        dict(version=2, intent=dict(hair=True)),
        dict(version=1, policy=dict(hair="bind")),
        dict(version=3),
    ],
)
def test_mixed_or_unknown_shapes_are_rejected(review, bad):
    folder, private = review
    (private / HUMAN_FILE).write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ReviewError):
        Review(folder, private, TRIGGER)


def test_page_offers_a_policy_picker_not_intent_checkboxes():
    from importlib import resources

    html = (
        resources.files("fizgig_mcp")
        .joinpath("caption_review.html")
        .read_text(encoding="utf-8")
    )
    js = (
        resources.files("fizgig_mcp")
        .joinpath("caption_review.js")
        .read_text(encoding="utf-8")
    )
    assert 'id="policy"' in html and 'id="intent"' not in html
    assert 'type="checkbox"' not in html
    for word in ("bind", "describe", "auto"):
        assert word in js
    assert "op: 'policy'" in js and "op: 'intent'" not in js
