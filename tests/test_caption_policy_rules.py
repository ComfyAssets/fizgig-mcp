"""Caption policy rules the first round left untested (synthetic folders only)."""

import json
import re
import shutil
import subprocess
from importlib import resources

import pytest

from fizgig_mcp.caption_audit import audit_captions, evidence_id
from fizgig_mcp.caption_files import mentions
from fizgig_mcp.caption_review_state import HUMAN_FILE, Review, ReviewError

TRIGGER = "zqx"
PNG = b"\x89PNG\r\n\x1a\n" + b"synthetic"
PLAIN = dict(
    TRAIN_SUBFOLDERS=False,
    FAMILY_MULTI_PERSON=False,
    FAMILY_DOP=False,
    FAMILY_KIND="Standard LoRA",
    FAMILY_REG_ON=False,
    FAMILY_MULTICONCEPT=False,
)


def make(folder, captions):
    for stem, caption in captions.items():
        (folder / f"{stem}.png").write_bytes(PNG + stem.encode())
        (folder / f"{stem}.txt").write_text(caption, encoding="utf-8")
    return {
        stem: evidence_id(folder / f"{stem}.png", folder / f"{stem}.txt")
        for stem in captions
    }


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


def plain(tmp_path):
    return make(
        tmp_path,
        dict(
            a=f"{TRIGGER}, a woman, in a park",
            b=f"{TRIGGER}, a woman, at a desk",
            c=f"{TRIGGER}, a woman, on a bench",
        ),
    )


# ------------------------------------------- 1: auto variation is human-confirmed only by humans


def test_ai_only_variation_does_not_confirm_auto_omissions(tmp_path):
    ids = plain(tmp_path)
    obs = [
        seen(ids["a"], "omits", observed=["short hair"], source="ai"),
        seen(ids["b"], "omits", observed=["long hair"]),
        seen(ids["c"], "omits", observed=["long hair"]),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert hair(result)["variation"] == "varies"
    assert hair(result)["omissions"] == dict(images=3, human_confirmed=0)
    assert result["policy"]["repeatable"][0]["status"] == "needs_human_confirmation"
    assert result["conclusion"] == "needs_human_confirmation"
    assert all(p["decision_required"] for p in result["proposals"])


def test_human_variation_confirms_auto_omissions(tmp_path):
    ids = plain(tmp_path)
    obs = [
        seen(ids["a"], "omits", observed=["short hair"]),
        seen(ids["b"], "omits", observed=["long hair"]),
        seen(ids["c"], "omits", observed=["long hair"]),
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True)
    assert hair(result)["omissions"] == dict(images=3, human_confirmed=3)
    assert result["conclusion"] == "repeatable_issue"
    assert not any(p["decision_required"] for p in result["proposals"])


# ------------------------------------------- 2: the text hint never decides a conclusion


def fully_consistent(ids):
    obs = [seen(k, "matches", "clothing", caption="a woman") for k in ids.values()]
    return obs + [seen(k, "not_visible") for k in ids.values()]


def test_text_hint_false_positive_keeps_a_clean_folder_clean(tmp_path):
    ids = make(
        tmp_path,
        dict(
            a=f"{TRIGGER}, a woman, eating a cinnamon bun",
            b=f"{TRIGGER}, a woman, at a desk",
        ),
    )
    obs = fully_consistent(ids)
    result = audit_captions(
        tmp_path, TRIGGER, obs, settings=PLAIN, policy=dict(hair="bind")
    )
    assert hair(result)["leaks"] == dict(images=0, human_confirmed=0, text_hint=1)
    assert result["conclusion"] == "clean"


def test_reviewer_leak_without_vocabulary_blocks_clean(tmp_path):
    ids = make(
        tmp_path,
        dict(a=f"{TRIGGER}, a woman, auburn mane", b=f"{TRIGGER}, a woman, at a desk"),
    )
    obs = [seen(k, "matches", "clothing", caption="a woman") for k in ids.values()]
    obs += [
        seen(ids["a"], "matches", caption="auburn mane"),
        seen(ids["b"], "not_visible"),
    ]
    auto = audit_captions(tmp_path, TRIGGER, obs, settings=PLAIN)
    assert auto["conclusion"] == "clean"
    bound = audit_captions(
        tmp_path, TRIGGER, obs, settings=PLAIN, policy=dict(hair="bind")
    )
    assert hair(bound)["leaks"] == dict(images=1, human_confirmed=1, text_hint=0)
    assert bound["conclusion"] == "inconclusive"


def test_repeated_text_hints_are_never_repeatable(tmp_path):
    make(
        tmp_path,
        dict(
            a=f"{TRIGGER}, long hair", b=f"{TRIGGER}, short hair", c=f"{TRIGGER}, a bob"
        ),
    )
    result = audit_captions(
        tmp_path, TRIGGER, [], policy=dict(hair="bind"), detail=True
    )
    assert hair(result)["leaks"]["text_hint"] == 3
    assert result["policy"]["repeatable"] == []
    assert result["conclusion"] == "inconclusive"
    assert {f["basis"] for f in result["policy_findings"]} == {"text_hint"}


# ------------------------------------------- 3: unlabelled matches and duplicate phrases


def test_unlabelled_match_makes_variation_unknown(tmp_path):
    ids = plain(tmp_path)
    obs = [
        seen(ids["a"], "matches"),
        seen(ids["b"], "omits", observed=["long hair"]),
        seen(ids["c"], "omits", observed=["long hair"]),
    ]
    h = hair(audit_captions(tmp_path, TRIGGER, obs))
    assert h["variation"] == "unknown" and h["expected"] == "unknown"
    assert h["reviewed"] == 3 and h["note"] is None


def test_unlabelled_match_does_not_hide_real_variation(tmp_path):
    ids = plain(tmp_path)
    obs = [
        seen(ids["a"], "matches"),
        seen(ids["b"], "omits", observed=["long hair"]),
        seen(ids["c"], "omits", observed=["short hair"]),
    ]
    assert hair(audit_captions(tmp_path, TRIGGER, obs))["variation"] == "varies"


def test_duplicate_observed_phrases_are_one_value(tmp_path):
    ids = plain(tmp_path)
    obs = [
        seen(ids["b"], "omits", observed=["Long hair", "long  hair"]),
        seen(ids["c"], "omits", observed=["long hair"]),
    ]
    assert hair(audit_captions(tmp_path, TRIGGER, obs))["variation"] == "consistent"


# ------------------------------------------- 4: bind leaks in details and contradictions


def test_bind_leak_images_are_not_no_change(tmp_path):
    ids = make(
        tmp_path,
        dict(
            a=f"{TRIGGER}, long hair", b=f"{TRIGGER}, long hair", c=f"{TRIGGER}, a desk"
        ),
    )
    obs = [seen(ids[s], "matches", caption="long hair") for s in ("a", "b")]
    result = audit_captions(
        tmp_path, TRIGGER, obs, policy=dict(hair="bind"), detail=True
    )
    assert result["conclusion"] == "repeatable_issue"
    assert result["no_change"]["evidence_ids"] == [ids["c"]]


def test_bind_contradiction_is_a_leak_not_a_rewrite(tmp_path):
    ids = make(
        tmp_path,
        dict(
            a=f"{TRIGGER}, short hair",
            b=f"{TRIGGER}, short hair",
            c=f"{TRIGGER}, a desk",
        ),
    )
    obs = [
        seen(ids[s], "contradicts", caption="short hair", observed=["long hair"])
        for s in ("a", "b")
    ]
    result = audit_captions(
        tmp_path, TRIGGER, obs, policy=dict(hair="bind"), detail=True, include_text=True
    )
    assert result["proposals"]
    for p in result["proposals"]:
        assert p["policy_finding"] == "policy_leak"
        assert p["decision_required"] is True
        assert p["after"] is None
    assert result["conclusion"] == "repeatable_issue"
    assert "caption policy" in result["recommendation"]
    assert [r["issue"] for r in result["repeatable"]] == []
    assert result["no_change"]["evidence_ids"] == [ids["c"]]


# ------------------------------------------- 5: every bind leak branch and repeat status


@pytest.mark.parametrize(
    ("obs_args", "leaks"),
    [
        (dict(verdict="matches"), 1),
        (dict(verdict="matches", caption="auburn mane"), 1),
        (dict(verdict="contradicts", caption="auburn mane", observed=["red hair"]), 1),
        (dict(verdict="not_visible", caption="auburn mane"), 1),
        (dict(verdict="not_visible"), 0),
        (dict(verdict="omits", observed=["red hair"]), 0),
    ],
)
def test_bind_leak_branches(tmp_path, obs_args, leaks):
    ids = make(tmp_path, dict(a=f"{TRIGGER}, auburn mane"))
    args = dict(obs_args)
    obs = [seen(ids["a"], args.pop("verdict"), **args)]
    h = hair(audit_captions(tmp_path, TRIGGER, obs, policy=dict(hair="bind")))
    assert h["leaks"]["images"] == leaks and h["leaks"]["text_hint"] == 0


@pytest.mark.parametrize(
    ("sources", "status", "conclusion"),
    [
        (("human", "human"), "repeatable", "repeatable_issue"),
        (("ai", "ai"), "needs_human_confirmation", "needs_human_confirmation"),
        (("human", "ai"), "needs_human_confirmation", "needs_human_confirmation"),
    ],
)
def test_repeated_bind_leaks(tmp_path, sources, status, conclusion):
    ids = make(tmp_path, dict(a=f"{TRIGGER}, auburn mane", b=f"{TRIGGER}, auburn mane"))
    obs = [
        seen(ids[s], "matches", caption="auburn mane", source=src)
        for s, src in zip(("a", "b"), sources, strict=True)
    ]
    result = audit_captions(tmp_path, TRIGGER, obs, policy=dict(hair="bind"))
    assert result["policy"]["repeatable"] == [
        dict(
            issue="policy_leak",
            attribute="hair",
            images=2,
            human_confirmed=sources.count("human"),
            status=status,
        )
    ]
    assert result["conclusion"] == conclusion


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_policy_line_renders_findings():
    js = (
        resources.files("fizgig_mcp")
        .joinpath("caption_review.js")
        .read_text(encoding="utf-8")
    )
    body = re.search(r"^function policyLine\(x\) \{.*?^\}", js, re.M | re.S).group(0)
    x = dict(
        status="leak",
        policy="bind",
        variation="varies",
        reviewed=3,
        leaks=dict(images=2, human_confirmed=1, text_hint=1),
        omissions=dict(images=0, human_confirmed=0),
        policy_consistent_omissions=1,
    )
    script = body + "\nconsole.log(policyLine(" + json.dumps(x) + "))"
    out = subprocess.run(
        [NODE, "-e", script],
        capture_output=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    ).stdout.strip()
    assert out == (
        "leak (bind, varies across 3 reviewed), 2 leaked, 1 confirmed, "
        "word-list term in 1 caption, 1 left out as bound"
    )


# ------------------------------------------- 6: extensibility and strict versions


def test_attribute_without_vocabulary_has_no_text_hint():
    assert mentions("zqx, standing, three-quarter view", "pose") is False


@pytest.mark.parametrize("version", [True, False])
def test_boolean_version_is_rejected(tmp_path_factory, version):
    folder = tmp_path_factory.mktemp("folder")
    plain(folder)
    private = tmp_path_factory.mktemp("review")
    (private / "observations.json").write_text("[]", encoding="utf-8")
    (private / HUMAN_FILE).write_text(
        json.dumps(dict(version=version)), encoding="utf-8"
    )
    with pytest.raises(ReviewError):
        Review(folder, private, TRIGGER)


@pytest.mark.parametrize("policy", ["auto", "bind"])
def test_compliant_omissions_are_not_corrections(tmp_path, policy):
    ids = plain(tmp_path)
    obs = [seen(k, "omits", observed=["short hair"]) for k in ids.values()]
    obs += [seen(k, "not_visible", "clothing") for k in ids.values()]
    result = audit_captions(
        tmp_path,
        TRIGGER,
        obs,
        settings=PLAIN,
        policy={"hair": policy},
        detail=True,
        include_text=True,
    )
    assert hair(result)["expected"] == "omit"
    assert not result["repeatable"] and not result["proposals"]
    assert result["conclusion"] == "clean"
    assert (
        audit_captions(tmp_path, TRIGGER, obs, policy={"hair": policy})["conclusion"]
        == "inconclusive"
    )


@pytest.mark.parametrize("policy", ["auto", "bind"])
def test_same_photo_does_not_establish_independent_repeat(tmp_path, policy):
    make(tmp_path, dict(a="zqx, red shirt", b="zqx, blue shirt"))
    (tmp_path / "b.png").write_bytes((tmp_path / "a.png").read_bytes())
    obs = [
        seen(
            evidence_id(tmp_path / f"{s}.png", tmp_path / f"{s}.txt"),
            "contradicts",
            "clothing",
            ["green shirt"],
            c,
        )
        for s, c in [("a", "red shirt"), ("b", "blue shirt")]
    ]
    result = audit_captions(
        tmp_path, TRIGGER, obs, settings=PLAIN, policy={"clothing": policy}, detail=True
    )
    assert result["visual"]["reviewed"] == 2
    assert not result["repeatable"] and not result["policy"]["repeatable"]
    assert result["conclusion"] != "repeatable_issue"


def test_auto_does_not_infer_consistency_from_copies(tmp_path):
    make(tmp_path, dict(a="zqx, park", b="zqx, desk"))
    (tmp_path / "b.png").write_bytes((tmp_path / "a.png").read_bytes())
    obs = [
        seen(
            evidence_id(tmp_path / f"{s}.png", tmp_path / f"{s}.txt"),
            "omits",
            observed=["short hair"],
        )
        for s in "ab"
    ]
    assert hair(audit_captions(tmp_path, TRIGGER, obs))["variation"] == "unknown"


def copies(tmp_path, values):
    """Photos named by letter; a two-letter name is a byte-identical copy of its first letter."""
    names = [name for name, _ in values]
    make(tmp_path, {name: f"zqx, scene {name}" for name in names})
    for name in names:
        if len(name) > 1:
            (tmp_path / f"{name}.png").write_bytes(
                (tmp_path / f"{name[0]}.png").read_bytes()
            )
    obs = [
        seen(
            evidence_id(tmp_path / f"{name}.png", tmp_path / f"{name}.txt"),
            "omits" if phrase else "matches",
            observed=[phrase] if phrase else (),
        )
        for name, phrase in values
    ]
    return audit_captions(tmp_path, TRIGGER, obs)


def test_a_conflicting_copy_does_not_hide_variation_among_other_photos(tmp_path):
    result = copies(
        tmp_path,
        [
            ("a", "long red hair"),
            ("b", "short black hair"),
            ("c", "blonde hair"),
            ("cc", "blond hair"),
        ],
    )
    assert hair(result)["variation"] == "varies"
    assert hair(result)["status"] == "omission"
    assert result["conclusion"] == "repeatable_issue"


def test_a_conflicting_photo_counts_as_unlabelled(tmp_path):
    result = copies(
        tmp_path,
        [
            ("a", "long hair"),
            ("b", "long hair"),
            ("c", "blonde hair"),
            ("cc", "blond hair"),
        ],
    )
    assert hair(result)["variation"] == "unknown"


def test_one_photo_with_two_values_is_not_variation(tmp_path):
    result = copies(tmp_path, [("c", "blonde hair"), ("cc", "blond hair")])
    assert hair(result)["variation"] == "unknown"


def test_an_unlabelled_copy_keeps_the_known_value_but_prevents_consistency(tmp_path):
    same = [("a", "long hair"), ("c", "long hair"), ("cc", None)]
    assert hair(copies(tmp_path, same))["variation"] == "unknown"
    differ = [("a", "short hair"), ("c", "long hair"), ("cc", None)]
    assert hair(copies(tmp_path, differ))["variation"] == "varies"
