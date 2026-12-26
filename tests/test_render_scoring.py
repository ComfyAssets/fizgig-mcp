"""score_two_subjects on a full-quality experiment: roles, groups and refusals. Synthetic."""

import json

import pytest
import test_face_scoring
import test_royale

from fizgig_mcp.client import Problem

tour = test_royale.tour
scoring = test_face_scoring.scoring
subjects, sets = test_face_scoring.subjects, test_face_scoring.sets

EXP = "exp-" + "a" * 32
LORAS = [("L1", 28), ("L2", 56)]
PROMPTS = [("P1", "couple"), ("P2", "no-trigger")]
SEEDS = [11, 12]


def store_test(w, prompts=PROMPTS, change=None, **extra):
    """A finished 2 LoRA x 2 prompt x 2 seed test in the local store."""
    results = []
    for lora, _ in LORAS:
        for prompt, label in prompts:
            for seed in SEEDS:
                n = len(results) + 1
                results.append(
                    dict(
                        render=n,
                        lora=lora,
                        prompt=prompt,
                        label=label,
                        seed=seed,
                        status="complete",
                        sha256=w.store.image(b"picture-%d" % n),
                    )
                )
    if change:
        change(results)
    plan = dict(
        operation="full_quality",
        profile="moss-full",
        loras=[
            dict(lora=k, name=f"subject-{e:06d}.safetensors", epoch=e, sha256="0" * 64)
            for k, e in LORAS
        ],
        prompts=[dict(prompt=k, text="private words", label=v) for k, v in prompts],
    )
    record = dict(experiment_id=EXP, state="complete", plan=plan, results=results)
    w.store.put(EXP, {**record, **extra})


def score(w, renders, **kw):
    return w.score_two_subjects(subjects(renders), experiment_id=EXP, **kw)


def test_groups_by_lora_scene_and_seed(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    helper.faces = {
        "r1-L1-P1-s11": [[0.5, 0.1], [0.1, 0.6]],
        "r2-L1-P1-s12": [[0.6, 0.1], [0.1, 0.6]],
        "r7-L2-P2-s11": [[0.05, 0.1]],
        "r8-L2-P2-s12": [[0.05, 0.1]],
    }
    out = score(w, renders)
    r = out["renders"]
    assert out["scored"] == 8 and out["sets"] == [] and "previews" not in out
    assert (r["experiment_id"], r["state"], r["profile"]) == (
        EXP,
        "complete",
        "moss-full",
    )
    one, two = r["by_lora"]
    assert (one["lora"], one["epoch"], two["epoch"]) == ("L1", 28, 56)
    assert one["both"]["A"]["mean"] == 0.55 and two["both"]["A"]["mean"] == 0.7
    assert one["none"]["flags"]["bleed"] == 2 and two["none"]["flags"]["bleed"] == 0
    assert {f["kind"] for f in one["findings"]} >= {"bleed"}
    couple, plain = r["by_scene"]
    assert (couple["prompt"], couple["label"], couple["role"]) == (
        "P1",
        "couple",
        "both",
    )
    assert couple["images"] == 4 and couple["none"] is None
    assert couple["both"]["A"]["mean"] == 0.625 and plain["both"] is None
    assert [s["seed"] for s in r["by_seed"]] == SEEDS
    assert r["by_seed"][0]["both"]["A"]["mean"] == 0.6


def test_cells_compare_loras_within_a_scene(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    helper.faces = {"r1-L1-P1-s11": [[0.5, 0.1], [0.1, 0.6]]}
    cells = score(w, renders)["renders"]["cells"]
    assert cells[0] == dict(
        lora="L1",
        epoch=28,
        prompt="P1",
        role="both",
        images=2,
        mean=dict(A=0.6, B=0.6),
        median=dict(A=0.6, B=0.6),
        flagged=0,
    )
    assert [(c["lora"], c["prompt"]) for c in cells] == [
        ("L1", "P1"),
        ("L1", "P2"),
        ("L2", "P1"),
        ("L2", "P2"),
    ]


def test_a_cell_counts_flagged_pictures_not_flags(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w)
    helper.faces = {"r1-L1-P1-s11": [[0.30, 0.70], [0.45, 0.75]]}
    out = score(w, renders)
    flags = out["renders"]["by_lora"][0]["both"]["flags"]
    assert flags["swap"] == 1 and flags["blend"] == 1
    # The fake's default faces bleed in both pictures of each no-trigger scene.
    assert [c["flagged"] for c in out["renders"]["cells"]] == [1, 2, 0, 2]
    assert out["flagged_total"] == 5


def test_reply_has_no_paths_or_prompt_text(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)
    text = json.dumps(score(w, renders, per_image=True))
    assert str(w.store.root) not in text and "private words" not in text


def test_roles_can_be_given_and_solo_scenes_are_skipped(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "solo"), ("P2", "couple")])
    r = score(w, renders)["renders"]
    assert [p["role"] for p in r["prompts"]] == ["skip", "both"]
    assert len(helper.requests[-1]["images"]) == 4
    r = score(w, renders, render_roles=["both", "skip"])["renders"]
    assert [s["prompt"] for s in r["by_scene"]] == ["P1"]


def test_other_labels_need_roles(scoring):
    w, _, renders, helper, _ = scoring
    store_test(w, prompts=[("P1", "hug"), ("P2", None)])
    with pytest.raises(Problem, match="render_roles"):
        score(w, renders)
    with pytest.raises(Problem, match="one role for each"):
        score(w, renders, render_roles=["both"])
    assert not helper.requests
    assert score(w, renders, render_roles=["both", "none"])["scored"] == 8


def test_only_finished_verified_pictures_are_scored(scoring):
    w, _, renders, helper, _ = scoring

    def change(results):
        results[0].update(status="failed", sha256=None)
        results[1].update(status="not_sent")
        (w.store.root / (results[2]["sha256"] + ".png")).write_bytes(b"damaged")

    store_test(w, change=change, state="partial")
    out = score(w, renders)
    r = out["renders"]
    assert (r["planned"], r["not_finished"], r["damaged"]) == (8, 2, 1)
    assert out["scored"] == 5 and len(helper.requests[-1]["images"]) == 5
    assert "5 of 8" in out["interpretation"]
    assert [c["images"] for c in r["cells"]] == [1, 2, 2]


def test_sets_can_be_scored_in_the_same_call(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)
    out = score(w, renders, images=sets(renders)[:1])
    assert out["scored"] == 12 and out["sets"][0]["both"]["images"] == 4


def test_only_a_full_quality_test_is_accepted(scoring):
    w, _, renders, helper, _ = scoring
    w.store.put(EXP, dict(plan=dict(operation="studio"), state="complete"))
    with pytest.raises(Problem, match="full-quality"):
        score(w, renders)
    with pytest.raises(Problem, match="need an experiment_id"):
        w.score_two_subjects(subjects(renders), sets(renders), render_roles=["both"])
    assert not helper.requests


def test_the_picture_cap_covers_renders(scoring):
    w, _, renders, _, _ = scoring
    store_test(w)
    with pytest.raises(Problem, match="max_images"):
        score(w, renders, max_images=7)
