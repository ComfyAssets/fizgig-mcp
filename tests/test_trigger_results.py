"""Scoring a finished trigger test: bleed, likeness, overfitting, hypotheses and epoch choice."""

import json

import httpx
import pytest
from coach_fake import BLOCKS, CoachFake, coach_lab
from test_workbench import finish

from fizgig_mcp.catalog import sha
from fizgig_mcp.client import Problem
from fizgig_mcp.dashboard import images, project
from fizgig_mcp.flexibility import worsening
from fizgig_mcp.server import TOOLS, WRITES, build

SIZE = dict(width=256, height=256)
LEAKY = dict.fromkeys(BLOCKS, 0.08)
CLEAN = dict.fromkeys(BLOCKS, 0.005)
STRONG = dict.fromkeys(BLOCKS, 0.12)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return coach_lab(tmp_path, monkeypatch)


def run(w, *checkpoints, **args):
    p = w.plan_trigger_test(list(checkpoints) or None, **{**SIZE, **args})
    return finish(w, p["plan_id"])["experiment_id"]


def original(result, candidate=0):
    return result["candidates"][candidate]["configurations"][0]


def review(result, wrong=(), source="ai"):
    """One vote per image. wrong lists (scene, seed, image) that miss the prompt."""
    return [
        dict(
            evidence_id=t["evidence_id"],
            source=source,
            confidence="high",
            **(
                dict(decision="exclude", reasons=["prompt_miss"])
                if (t["scene"], t["seed"], t["image"]) in wrong
                else dict(decision="accept", reasons=["checked"])
            ),
        )
        for t in result["visual_review"]["targets"]
    ]


def test_clean_lora_passes_bleed_and_waits_for_image_reviews(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    result = w.score_experiment(run(w, ck))
    found = original(result)
    assert found["gates"]["plain_lift:person"] == "pass"
    assert found["gates"]["separation:class"] == "pass"
    assert found["gates"]["prompt_following"] == "not_judged"
    assert found["verdict"] == "inconclusive" and found["open"] == ["prompt_following"]
    row = found["bleed"]["person"]["seeds"][0]
    assert row == dict(
        seed=61417, triggered=73, plain=4, base=1, separation=69, plain_lift=3
    )


def test_leaking_lora_fails_on_plain_lift(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, LEAKY
    found = original(w.score_experiment(run(w, ck)))
    assert found["gates"]["plain_lift:class"] == "fail" and found["verdict"] == "fail"


def test_screening_passes_once_the_images_are_reviewed(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    votes = review(w.score_experiment(exp), wrong=[("hair", 61417, "original")])
    result = w.score_experiment(exp, visual_reviews=votes, save_review="new")
    found = original(result)
    assert found["verdict"] == "pass" and result["review_memory"]["status"] == "saved"
    assert found["overfitting"]["following"]["follows"] == 7
    assert found["overfitting"]["judged_by"] == "ai"
    assert original(w.score_experiment(exp))["verdict"] == "pass"  # replayed


def test_lora_that_ignores_prompts_fails_overfitting(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    wrong = [(s, 61417, "original") for s in ("hair", "style")]
    votes = review(w.score_experiment(exp), wrong=wrong)
    found = original(w.score_experiment(exp, visual_reviews=votes))
    assert found["gates"]["prompt_following"] == "fail" and found["verdict"] == "fail"


def test_images_the_base_also_misses_do_not_count_against_the_lora(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    wrong = [("style", s, i) for s in (61417, 42859) for i in ("original", "base")]
    votes = review(w.score_experiment(exp), wrong=wrong)
    found = original(w.score_experiment(exp, visual_reviews=votes))
    assert found["overfitting"]["following"]["left_out"] == 2
    assert found["verdict"] == "pass"


def test_early_epoch_shows_overfitting_without_failing_on_it(lab):
    f, w, (early, _) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, early)
    wrong = [(s, 61417, "original") for s in ("hair", "style", "clothing")]
    votes = review(w.score_experiment(exp), wrong=wrong)
    found = original(w.score_experiment(exp, visual_reviews=votes))
    assert found["overfitting"]["following"]["status"] == "fail"
    assert "prompt_following" not in found["gates"] and found["verdict"] == "pass"


def test_screening_reports_likeness_without_judging_it(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = dict.fromkeys(BLOCKS, 0.09), CLEAN  # 55, below p25 of 60
    found = original(w.score_experiment(run(w, ck)))
    assert "likeness" not in found["gates"]
    assert found["likeness"]["p25"] == 60 and found["likeness"]["mean"] == 55
    assert "style" not in found["likeness"]["by_scene"]


def test_p25_is_unusable_when_the_face_model_differs(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    f.embedder = "Another model"
    result = w.score_experiment(run(w, ck, purpose="accept"))
    assert original(result)["gates"]["likeness"] == "unavailable"


def test_frozen_composition_warns_but_never_gates(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain, f.frozen = STRONG, CLEAN, True
    found = original(w.score_experiment(run(w, ck)))
    variety = found["overfitting"]["variety"]
    assert variety["lora"] == 1 and variety["excess"] > 0.10
    assert any("composition" in x for x in found["warnings"])
    assert "fail" not in found["gates"].values()


def test_varied_composition_does_not_warn(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    found = original(w.score_experiment(run(w, ck)))
    assert not any("composition" in x for x in found["warnings"])


def test_synthetic_pictures_do_not_depend_on_the_test_folder(tmp_path):
    def drawn(name):
        (tmp_path / name).mkdir()
        f = CoachFake(tmp_path / name)
        blocks = {b: dict(primary_strength=1.0) for b in BLOCKS}
        state = dict(prompt="token, a person", seed=1, blocks=blocks)
        f.status["primary"] = str(f.paths[0])
        f.posts.append(("studio/render", dict(state=state)))
        return f.picture("baseline")

    assert drawn("one") == drawn("two")


def test_quality_is_reported_against_the_base_and_names_blown_pixels(lab):
    _, w, (_, ck) = lab
    quality = original(w.score_experiment(run(w, ck)))["overfitting"]["quality"]
    assert quality == dict(
        saturation=15, blown_pixels_percent=1.4, face_texture=-60, patch_grid=-0.03
    )


def test_mid_run_failure_keeps_finished_scenes_and_is_never_retried(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    f.stop_after = 10  # both bleed scenes finish, then a flexibility render fails
    p = w.plan_trigger_test([ck], **SIZE)
    r = finish(w, p["plan_id"])
    assert r["state"] == "partial"
    sent = len(f.posts)
    result = w.score_experiment(r["experiment_id"])
    found = original(result)
    assert found["gates"]["plain_lift:person"] == "pass"
    assert found["verdict"] == "inconclusive"
    assert set(result["unfinished_scenes"]) >= {"lighting", "style"}
    assert w.run_experiment(p["plan_id"]) == r and len(f.posts) == sent


def test_damaged_snapshot_withholds_only_its_scene(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    row = next(x for x in w.get_experiment(exp)["pairs"] if x["scene"] == "person")
    name = w.store.get("pair", row["pair"])["sha256"][0]
    (w.store.root / f"{name}.png").write_bytes(b"damaged")
    result = w.score_experiment(exp)
    assert result["damaged_snapshots"] == 1
    gates = original(result)["gates"]
    assert gates["plain_lift:person"] == "unavailable"
    assert gates["plain_lift:class"] == "pass"


def test_altered_record_is_reported_as_an_evidence_issue(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck, scenes=["person"])
    record = w.get_experiment(exp)
    record["pairs"][0]["metrics"]["like"]["baseline"] = 0.99
    w.store.put(exp, record)
    result = w.score_experiment(exp)
    assert result["evidence_issues"][0]["reason"] == "metrics_mismatch"
    assert original(result)["gates"]["plain_lift:person"] == "unavailable"


class Epochs(CoachFake):
    def __init__(self, root):
        super().__init__(root)
        first, last = map(str, self.paths)
        self.by_epoch = {
            first: (dict.fromkeys(BLOCKS, 0.08), CLEAN),
            last: (STRONG, CLEAN),
        }


def test_two_epochs_are_compared_and_the_base_controls_match(tmp_path, monkeypatch):
    _, w, cks = coach_lab(tmp_path, monkeypatch, Epochs)
    result = w.score_experiment(run(w, *cks))
    assert result["base_control_matches"] is True
    assert result["choice"]["epoch"] == 2 and result["choice"]["provisional"]
    assert [c["epoch"] for c in result["candidates"]] == [1, 2]


def test_later_epoch_that_leaks_is_not_chosen(tmp_path, monkeypatch):
    f, w, cks = coach_lab(tmp_path, monkeypatch, Epochs)
    f.by_epoch[str(f.paths[1])] = (STRONG, LEAKY)
    result = w.score_experiment(run(w, *cks, scenes=["person", "class"]))
    assert result["choice"]["epoch"] == 1


def hypothesis(w, ck):
    return w.store.handle(
        "hyp",
        dict(
            checkpoint=ck,
            source_sha256=sha(w.resolve(ck)),
            blocks=["b3", "b4"],
            strength=0.0,
            label="supported",
            sources=["single_blocks"],
            predicted=dict(bleed_cut_percent=None, likeness_loss_percent=None),
        ),
    )


@pytest.mark.parametrize(
    ("plain", "trigger", "expected"),
    [
        (dict(b3=0.12, b4=0.12), dict(b3=0.005, b4=0.005), "confirmed"),
        (dict(b3=0.0, b4=0.0), dict(b3=0.2, b4=0.2), "refuted"),
        (dict(b3=0.02, b4=0.02), dict(b3=0.08, b4=0.08), "inconclusive"),
    ],
)
def test_confirming_test_returns_a_verdict_on_the_advice(lab, plain, trigger, expected):
    f, w, (ck, _) = lab
    f.plain = {**dict.fromkeys(BLOCKS, 0.05), **plain}
    f.trigger = {**dict.fromkeys(BLOCKS, 0.12), **trigger}
    result = w.score_experiment(run(w, hypothesis=hypothesis(w, ck)))
    assert result["hypothesis"]["verdict"] == expected
    assert result["hypothesis"]["blocks"] == ["b3", "b4"]
    assert len(result["candidates"][0]["configurations"]) == 2


def test_grid_shows_one_scene_with_the_base_control(lab):
    _, w, (ck, _) = lab
    exp = run(w, ck, scenes=["person", "hair"])
    data, images = w.comparison_grid(exp, 61417, scene="person")
    assert [r["role"] for r in data["rows"]] == ["trigger", "class"] and len(
        images
    ) == 1
    data, _ = w.comparison_grid(exp, 61417, scene="hair")
    assert [r["role"] for r in data["rows"]] == ["trigger"]
    for args in (dict(), dict(scene="style"), dict(scene="hair", candidate=2)):
        with pytest.raises(Problem):
            w.comparison_grid(exp, 61417, **args)


def test_sweep_only_tools_still_refuse_a_trigger_test(lab):
    _, w, (ck, _) = lab
    exp = run(w, ck, scenes=["person"])
    with pytest.raises(Problem, match="sweep"):
        w.rank_variants(exp)
    with pytest.raises(Problem, match="reference_experiment"):
        w.score_experiment(exp, reference_experiment=exp)


def test_result_carries_no_paths(lab):
    f, w, (ck, _) = lab
    result = w.score_experiment(run(w, ck))
    assert str(f.root) not in json.dumps(result)


def test_a_client_reported_human_review_is_not_called_a_person(lab):
    f, w, (_, ck) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    votes = review(w.score_experiment(exp), source="human")
    found = original(w.score_experiment(exp, visual_reviews=votes))
    assert found["overfitting"]["judged_by"] == "reported_human"


def test_dashboard_shows_scene_role_and_checkpoint(lab):
    f, w, cks = lab
    exp = run(w, *cks, scenes=["person"])
    shown = project(w.store, exp)
    titles = [g["title"] for g in shown["groups"]]
    assert titles[0] == "Checkpoint 1 · person · trigger · seed 61417"
    assert len(titles) == 8 and titles[-1].startswith("Checkpoint 2")
    assert [t["label"] for t in shown["groups"][0]["tiles"]] == ["Original", "base · 0"]
    assert len(images(w.store, exp)) == 12 and str(f.root) not in json.dumps(shown)


def test_tool_is_listed_over_stdio_schema_and_marked_as_planning_only(lab):
    _, w, _ = lab
    assert "plan_trigger_test" in TOOLS and "plan_trigger_test" not in WRITES
    build(w)


def test_saved_reviews_that_no_longer_fit_are_reported_stale(lab):
    f, w, (_, ck) = lab
    exp = run(w, ck)
    votes = review(w.score_experiment(exp))
    w.score_experiment(exp, visual_reviews=votes, save_review="new")
    row = next(x for x in w.get_experiment(exp)["pairs"] if x["scene"] == "hair")
    name = w.store.get("pair", row["pair"])["sha256"][0]
    (w.store.root / f"{name}.png").write_bytes(b"damaged")
    result = w.score_experiment(exp)
    assert result["review_memory"]["status"] == "stale"
    assert original(result)["gates"]["prompt_following"] == "not_judged"


def test_temporary_reviews_of_unknown_images_are_refused(lab):
    _, w, (_, ck) = lab
    exp = run(w, ck)
    votes = review(w.score_experiment(exp))
    votes[0]["evidence_id"] = "view-" + "0" * 24
    with pytest.raises(Problem, match="stale"):
        w.score_experiment(exp, visual_reviews=votes)


def test_later_epoch_that_drifts_further_from_the_base_is_flagged():
    early = {
        ("hair", 1): dict(sat=5, clip=1.0, grid=0.01),
        ("hair", 2): dict(sat=6, clip=2.0, grid=0.02),
    }
    late = {
        ("hair", 1): dict(sat=9, clip=0.5, grid=0.03),
        ("hair", 2): dict(sat=8, clip=3.0, grid=0.04),
    }
    assert worsening(early, late) == ["saturation", "patch_grid"]
    assert worsening({}, {}) == []


def test_quality_compares_only_images_of_the_same_scene_and_seed():
    low, high = dict(sat=5), dict(sat=9)
    early = {("hair", 1): low, ("style", 1): high}
    late = {("clothing", 1): high, ("style", 1): high}
    assert worsening(early, late) == []
    assert worsening({("hair", 1): low}, {("style", 1): high}) == []


def edit(w, exp, **changes):
    w.store.put(exp, {**w.get_experiment(exp), **changes})


def everything_reviewed(w, exp):
    return w.score_experiment(
        exp, visual_reviews=review(w.score_experiment(exp)) or None
    )


@pytest.mark.parametrize("after", [14, 15])  # no style image, or one seed of two
def test_late_test_that_stopped_early_cannot_pass(lab, after):
    f, w, (_, ck) = lab
    f.trigger, f.plain, f.stop_after = STRONG, CLEAN, after
    found = original(everything_reviewed(w, run(w, ck)))
    assert found["verdict"] == "inconclusive"
    assert "run partial" in found["missing"]
    assert "scene style, seed 42859" in found["missing"]
    assert ("scene style, seed 61417" in found["missing"]) == (after == 14)


def test_early_test_that_stopped_after_the_bleed_scenes_cannot_pass(lab):
    f, w, (ck, _) = lab
    f.trigger, f.plain, f.stop_after = STRONG, CLEAN, 8
    found = original(w.score_experiment(run(w, ck)))
    assert set(found["gates"].values()) == {"pass"}
    assert found["verdict"] == "inconclusive" and len(found["missing"]) == 9


@pytest.mark.parametrize("state", ["submitted", "running", "partial", "unknown"])
def test_a_run_without_its_final_checks_cannot_pass(lab, state):
    f, w, (ck, _) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    assert original(w.score_experiment(exp))["verdict"] == "pass"
    edit(w, exp, state=state)
    with w.store.lock():  # its worker is alive; without one the state becomes unknown
        found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive"
    assert found["missing"] == [f"run {state}"]


def test_a_leaking_lora_still_fails_when_its_test_stopped_early(lab):
    f, w, (ck, _) = lab
    f.trigger, f.plain, f.stop_after = STRONG, LEAKY, 8
    found = original(w.score_experiment(run(w, ck)))
    assert found["verdict"] == "fail" and found["missing"]


def damage(w, exp, scene):
    row = next(x for x in w.get_experiment(exp)["pairs"] if x["scene"] == scene)
    name = w.store.get("pair", row["pair"])["sha256"][0]
    (w.store.root / f"{name}.png").write_bytes(b"damaged")


@pytest.mark.parametrize("index", [0, 1])
def test_a_damaged_flexibility_image_blocks_a_pass_at_every_stage(lab, index):
    f, w, cks = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, cks[index])
    damage(w, exp, "style")
    found = original(everything_reviewed(w, exp))
    assert found["verdict"] == "inconclusive"
    assert found["missing"] == ["scene style, seed 61417"]


def test_a_row_outside_the_plan_blocks_a_pass(lab):
    f, w, (ck, _) = lab
    f.trigger, f.plain = STRONG, CLEAN
    exp = run(w, ck)
    record = w.get_experiment(exp)
    stray = dict(record["pairs"][0], scene=None)
    edit(w, exp, pairs=[*record["pairs"], stray])
    found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive"
    assert found["missing"] == ["unexplained saved images"]


def test_advice_is_not_confirmed_by_an_unfinished_run(lab):
    f, w, (ck, _) = lab
    f.plain = {**dict.fromkeys(BLOCKS, 0.05), "b3": 0.12, "b4": 0.12}
    f.trigger = {**dict.fromkeys(BLOCKS, 0.12), "b3": 0.005, "b4": 0.005}
    exp = run(w, hypothesis=hypothesis(w, ck))
    assert w.score_experiment(exp)["hypothesis"]["verdict"] == "confirmed"
    edit(w, exp, state="partial")
    advice = w.score_experiment(exp)["hypothesis"]
    assert advice["verdict"] == "inconclusive" and "finish" in advice["reason"]


def test_advice_seeds_name_their_scene(lab):
    _, w, (ck, _) = lab
    exp = run(w, hypothesis=hypothesis(w, ck), scenes=["person", "class"])
    seeds = w.score_experiment(exp)["hypothesis"]["seeds"]
    assert [(s["scene"], s["seed"]) for s in seeds] == [
        ("person", 61417),
        ("person", 42859),
        ("class", 61417),
        ("class", 42859),
    ]


def test_choice_is_provisional_when_the_second_checkpoint_did_not_finish(
    tmp_path, monkeypatch
):
    f, w, cks = coach_lab(tmp_path, monkeypatch, Epochs)
    f.stop_after = 10  # the second checkpoint stops inside its first bleed scene
    result = w.score_experiment(run(w, *cks, scenes=["person", "class"]))
    assert result["choice"]["epoch"] == 1 and result["choice"]["provisional"]
    assert "other checkpoint" in result["choice"]["reason"]
    missing = [original(result, n)["missing"] for n in (0, 1)]
    assert missing[0] == ["run partial"]
    assert "scene class, seed 61417" in missing[1]


class Drifting(Epochs):
    """The second checkpoint saturates more. Both epochs look alike in likeness."""

    def __init__(self, root):
        super().__init__(root)
        first, last = map(str, self.paths)
        self.by_epoch = {
            first: (STRONG, CLEAN),
            last: ({**STRONG, "b0": 0.125}, CLEAN),
        }
        self.jitter = {42859: 0.02}

    def measure(self, req):
        body = super().measure(req).json()
        if self.status["primary"] == str(self.paths[1]) and body["sat_base"] == 70:
            body["sat_base"] = 80
        return httpx.Response(200, json=body)


class TwoRuns(Drifting):
    """The same two files, the second one saved by another run."""

    def __call__(self, req):
        reply = super().__call__(req)
        path = req.url.path.removeprefix("/api/")
        if req.method != "GET" or path not in ("runs", "checkpoints"):
            return reply
        data = reply.json()
        if path == "runs":
            data["runs"].append(dict(data["runs"][0], id="run02", lora="other"))
        else:
            data["items"][1]["run"] = "other"
        return httpx.Response(200, json=data)


def test_two_epochs_of_one_run_use_the_epoch_rules(tmp_path, monkeypatch):
    _, w, cks = coach_lab(tmp_path, monkeypatch, Drifting)
    result = w.score_experiment(run(w, *cks))
    assert result["choice"]["epoch"] == 1 and "earlier" in result["choice"]["reason"]
    warnings = original(result, 1)["warnings"]
    assert any("earlier epoch" in x and "saturation" in x for x in warnings)


def test_checkpoints_of_two_runs_have_no_earlier_or_later_epoch(tmp_path, monkeypatch):
    _, w, first = coach_lab(tmp_path, monkeypatch, TwoRuns)
    other = w.list_checkpoints(run=w.list_runs()["runs"][1]["run"])["items"]
    result = w.score_experiment(run(w, *first, other[0]["checkpoint"]))
    assert result["choice"]["epoch"] == 2
    assert "earlier" not in json.dumps([result["choice"], result["candidates"]])


def test_likeness_names_the_scene_and_seed_of_each_value(lab):
    _, w, (ck, _) = lab
    seeds = original(w.score_experiment(run(w, ck, scenes=["person"])))["likeness"]
    assert seeds["seeds"] == [
        dict(scene="person", seed=61417, points=67),
        dict(scene="person", seed=42859, points=67),
    ]


WITH_GROUP = ["person", "class", "group"]


def group_lab(lab, after=None):
    f, w, (ck, _) = lab
    f.trigger, f.plain, f.stop_after = STRONG, CLEAN, after
    return f, w, run(w, ck, scenes=WITH_GROUP)


@pytest.mark.parametrize("after", [8, 9])  # no group image, or only the first
def test_a_group_scene_that_did_not_finish_never_blocks_a_pass(lab, after):
    _, w, exp = group_lab(lab, after)
    assert w.get_experiment(exp)["state"] == "partial"
    result = w.score_experiment(exp)
    assert original(result)["verdict"] == "pass"
    assert original(result)["missing"] == []
    assert result["group"]["complete"] is False
    assert "scene group, seed 42859" in result["group"]["missing"]
    assert result["unfinished_scenes"] == ["group"]


def test_a_damaged_group_image_never_blocks_a_pass(lab):
    _, w, exp = group_lab(lab)
    assert w.score_experiment(exp)["group"]["complete"] is True
    damage(w, exp, "group")
    result = w.score_experiment(exp)
    assert original(result)["verdict"] == "pass"
    assert result["group"]["complete"] is False
    assert result["group"]["missing"] == ["scene group, seed 61417"]


def test_another_face_model_in_the_group_scene_never_blocks_a_pass(lab):
    f, w, (ck, _) = lab
    f.trigger, f.plain = STRONG, CLEAN

    def switch(path):
        if sum(p == "studio/render" for p, _ in f.posts) == 9:
            f.embedder = "Another model"

    f.hold = switch
    result = w.score_experiment(run(w, ck, scenes=WITH_GROUP))
    assert original(result)["verdict"] == "pass"


def test_a_missing_bleed_scene_still_blocks_a_pass_beside_the_group(lab):
    _, w, exp = group_lab(lab, after=7)
    found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive"
    assert found["missing"] == ["run partial", "scene class, seed 42859"]


def test_a_checkpoint_changed_after_the_group_scene_stopped_blocks_a_pass(lab):
    f, w, exp = group_lab(lab, after=8)
    f.paths[0].write_bytes(b"retrained since")
    found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive" and found["missing"] == ["run partial"]


@pytest.mark.parametrize("state", ["submitted", "running", "unknown"])
def test_an_unresolved_run_cannot_pass_even_if_only_the_group_is_missing(lab, state):
    _, w, exp = group_lab(lab, after=8)
    edit(w, exp, state=state)
    with w.store.lock():  # its worker is alive; without one the state becomes unknown
        found = original(w.score_experiment(exp))
    assert found["verdict"] == "inconclusive" and found["missing"] == [f"run {state}"]
