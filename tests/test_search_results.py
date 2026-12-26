"""What a search may say: matched evidence only, ties, trade-offs, limits, never a winner."""

import json

import pytest
from search_fake import (
    BENCHMARK,
    HOLDOUT,
    approve,
    go_on,
    make_search_lab,
    store_test,
)
from test_face_scoring import Helper, subjects

from fizgig_mcp import face_scoring
from fizgig_mcp.client import Problem
from fizgig_mcp.search_facts import (
    best_supported,
    cells,
    evidence_problems,
    over_budget,
    recipe_problems,
    standing,
)

EXP, OTHER = "exp-" + "a" * 32, "exp-" + "b" * 32


# -- the rules


def row(metric="likeness_alone", mean=0.1, favours="current", higher=True, **extra):
    return dict(
        dict(
            metric=metric,
            higher_is_better=higher,
            missing=dict(current=0, reference=0),
            difference=dict(mean=mean, standard_deviation=0.01),
            favours=favours,
        ),
        **extra,
    )


def comparison(*rows, **change):
    return dict(
        dict(
            metrics=list(rows),
            training_differences=["rank"],
            dataset=dict(status="same"),
            test_differences=[],
            unmatched=[],
        ),
        **change,
    )


BLEED = dict(metric="bleed", subject=None)
ALONE = dict(metric="likeness_alone", subject=None)


@pytest.mark.parametrize(
    "rows, limits, expected",
    [
        ([row()], [], "supported"),
        ([row(favours="reference", mean=-0.1)], [], "worse"),
        ([row(favours="unclear")], [], "no_clear_difference"),
        ([row(favours="too_few_pairs")], [], "no_clear_difference"),
        (
            [row(), row("bleed", 0.1, "reference", False)],
            [],
            "trade_off",
        ),
        (
            [row(), row("bleed", 0.1, "reference", False)],
            [dict(BLEED, max_loss=0.05)],
            "breaks_a_limit",
        ),
        ([row(), row("bleed", -0.2, "current", False)], [], "supported"),
    ],
)
def test_the_standing_of_a_trial(rows, limits, expected):
    goals = [ALONE] + ([BLEED] if len(rows) > 1 else [])
    name, broken = standing(comparison(*rows), goals, limits)
    assert name == expected and bool(broken) == (expected == "breaks_a_limit")


def test_a_limit_may_guard_a_score_that_is_no_objective():
    found = comparison(row(), row("bleed", 0.04, "reference", False))
    assert standing(found, [ALONE], [dict(BLEED, max_loss=0.05)])[0] == "supported"
    assert standing(found, [ALONE], [dict(BLEED, max_loss=0.03)])[0] == "breaks_a_limit"


def test_an_objective_can_name_one_person():
    found = comparison(
        row(subject="A"), row(subject="B", mean=-0.1, favours="reference")
    )
    assert standing(found, [ALONE], [])[0] == "trade_off"
    assert standing(found, [dict(ALONE, subject="A")], [])[0] == "supported"


@pytest.mark.parametrize(
    "change, problem",
    [
        (dict(training_differences=["rank", "batch"]), "batch"),
        (dict(dataset=dict(status="different")), "pictures or captions"),
        (dict(test_differences=["render: width"]), "render: width"),
        (dict(unmatched=[dict(reason="damaged in current")]), "damaged"),
        (dict(metrics=[]), "not measured"),
        (
            dict(metrics=[row(missing=dict(current=1, reference=0))]),
            "not measured",
        ),
        (dict(metrics=[row(difference=None)]), "not measured"),
    ],
)
def test_unmatched_evidence_is_not_judged(change, problem):
    goals, changed = [ALONE], ["NETWORK_DIM"]
    assert evidence_problems(comparison(row()), changed, goals) == []
    skipped = comparison(row(), unmatched=[dict(reason="skipped by its role")])
    assert evidence_problems(skipped, changed, goals) == []
    swap = comparison(row(), training_differences=["memory.blocks_to_swap"])
    assert evidence_problems(swap, changed, goals) == []
    (found,) = evidence_problems(comparison(row(), **change), changed, goals)
    assert problem in found


@pytest.mark.parametrize(
    "gains, best, relation",
    [
        ({}, [], "none"),
        ({1: dict(x=(0.1, 0.01))}, [1], "one_candidate"),
        ({1: dict(x=(0.1, 0.01)), 2: dict(x=(0.2, 0.01))}, [2], "one_candidate"),
        ({1: dict(x=(0.1, 0.01)), 2: dict(x=(0.105, 0.0))}, [1, 2], "tie"),
        ({1: dict(x=(0.1, 0.0)), 2: dict(x=(0.1, 0.0))}, [1, 2], "tie"),
        (
            {
                1: dict(x=(0.1, 0.01), y=(0.3, 0.01)),
                2: dict(x=(0.2, 0.01), y=(0.1, 0.01)),
            },
            [1, 2],
            "trade_off",
        ),
        (
            {
                1: dict(x=(0.1, 0.01), y=(0.3, 0.01)),
                2: dict(x=(0.2, 0.01), y=(0.305, 0.01)),
                3: dict(x=(0.01, 0.01), y=(0.01, 0.01)),
            },
            [2],
            "one_candidate",
        ),
    ],
)
def test_ties_and_trade_offs_are_kept(gains, best, relation):
    assert best_supported(gains) == (best, relation)


def test_scores_of_other_people_are_not_ranked_together():
    gains = {1: dict(a=(0.1, 0.01)), 2: dict(b=(0.2, 0.01))}
    assert best_supported(gains) == ([], "no_ranking")


def test_the_budget_rules():
    budget = dict(gpu_hours=5.0)
    unknown = dict(state="unknown")
    hour = dict(state="recorded", minutes=[30, 60])
    assert over_budget(budget, 4.0, 0, 3600, hour) is None
    assert "estimated to exceed" in over_budget(budget, 4.1, 0, 9999, hour)
    assert "estimated to end" in over_budget(budget, 0.0, 1, 3600, hour)
    assert over_budget(budget, 4.99, 0, 1, unknown) is None
    assert "used up" in over_budget(budget, 5.0, 0, 1, unknown)
    assert "wall-clock" in over_budget(budget, 0.0, 1, 1, unknown)
    assert "cannot be read" in over_budget(budget, None, 0, 1, unknown)


def test_a_file_that_records_nothing_confirms_nothing():
    names = ("rank", "alpha", "epochs", "epoch", "seed", "adaptive_lr", "learning_rate")
    ran = dict.fromkeys(names)
    launch = dict(rank="8", alpha="8", epochs="12", learning_rate="4e-4")
    wrong, unconfirmed = recipe_problems(launch, 42, ran)
    assert not wrong and "rank" in unconfirmed and "learning_rate" in unconfirmed
    adaptive = dict(launch, adaptive_lr=["1e-5", "4e-4"])
    right = dict(rank=8, alpha=8, epochs=12, epoch=12, seed=42, learning_rate=6e-5)
    assert recipe_problems(adaptive, 42, right | dict(adaptive_lr=[1e-5, 4e-4])) == (
        [],
        [],
    )
    for other in ([1e-5, 2e-4], False):
        wrong, _ = recipe_problems(adaptive, 42, right | dict(adaptive_lr=other))
        assert wrong == ["adaptive_lr"]


# -- through the tools


@pytest.fixture
def done(tmp_path, monkeypatch):
    """(fake, workbench, search, LoRA handles by trial, helper, reference folders)."""
    f, w = make_search_lab(tmp_path, monkeypatch)
    renders = tmp_path / "renders"
    for name in ("a", "b"):
        (renders / name).mkdir(parents=True)
        for i in range(3):
            (renders / name / f"{i}.png").write_bytes(b"x")
    python = tmp_path / "venv" / "bin" / "python.exe"  # as Windows needs
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    (tmp_path / "src" / "fizgig").mkdir(parents=True)
    (tmp_path / "src" / "fizgig" / "face_utils.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("FIZGIG_RENDERS", json.dumps([str(renders)]))
    monkeypatch.setenv("FIZGIG_PYTHON", str(python))
    monkeypatch.delenv("FIZGIG_SOURCE", raising=False)
    helper = Helper()
    monkeypatch.setattr(face_scoring.subprocess, "run", helper)
    f.saved["DATASET_CAPTION_EXT"] = ".txt"
    search, _ = approve(w)
    for _ in range(3):
        f.train_to_end()
        view = go_on(w, search)
    assert view["state"] == "complete"
    return f, w, search, [t["checkpoint"] for t in view["trials"]], helper, renders


def score(helper, side, values):
    """Person A's likeness in each picture of one side: a is the trial, b the baseline."""
    helper.faces |= {f"{side}{n}": [[v, 0.0]] for n, v in enumerate(values)}


def judge(w, search, renders, *tests, **kw):
    view = w.get_search(search, list(tests), subjects=subjects(renders), **kw)
    return view["results"]


def by_trial(results):
    return {x["trial"]: x["standing"] for x in results["interpretations"]}


def test_supported_trials_come_with_a_held_out_plan_and_no_winner(done):
    f, w, search, loras, helper, renders = done
    form = dict(f.saved)
    store_test(w, EXP, loras)
    score(helper, "a", [0.80, 0.81, 0.80, 0.81])
    score(helper, "b", [0.60, 0.60, 0.61, 0.61])
    found = judge(w, search, renders, EXP)
    assert by_trial(found) == {1: "supported", 2: "supported"}, found["interpretations"]
    assert found["best_supported"]["trials"] == [1, 2]
    assert found["best_supported"]["relation"] == "tie"
    first = found["observations"][0]
    assert first["matched_pictures"] == 4 and first["tests"] == [EXP, EXP]
    assert set(first["training_differences"]) == {"rank", "alpha"}
    assert "standing" not in first and "metrics" not in found["interpretations"][0]
    assert [h["trial"] for h in found["hypotheses"]] == [1, 2]
    assert found["hypotheses"][1]["refuted_if"]
    plan = found["confirmation"]
    assert plan["prompts"] == HOLDOUT["prompts"] and plan["seeds"] == HOLDOUT["seeds"]
    assert plan["checkpoints"] == loras
    assert "No trial is promoted" in found["decision"]
    assert f.saved == form and f.sent == ["start"] * 3


def test_the_holdout_is_judged_on_its_own_pictures_only(done):
    f, w, search, loras, helper, renders = done
    store_test(w, EXP, loras, HOLDOUT)
    assert set(by_trial(judge(w, search, renders, EXP)).values()) == {"not_comparable"}
    found = judge(w, search, renders, EXP, stage="holdout")
    assert set(by_trial(found).values()) == {"no_clear_difference"}
    assert found["best_supported"]["relation"] == "none"
    assert "Keep the baseline" in found["best_supported"]["meaning"]
    assert found["confirmation"] is None and found["hypotheses"] == []


def test_evidence_that_does_not_match_is_named_and_never_ranked(done):
    f, w, search, loras, helper, renders = done
    score(helper, "a", [0.9, 0.9, 0.9, 0.9])
    fewer = dict(BENCHMARK, seeds=[11])
    store_test(w, EXP, loras, fewer)
    found = judge(w, search, renders, EXP)
    assert set(by_trial(found).values()) == {"not_comparable"}
    assert "exactly the search's prompts" in found["interpretations"][0]["problems"][0]
    # Two tests, rendered at different sizes.
    store_test(w, EXP, loras[:2])
    store_test(w, OTHER, loras[2:], width=512)
    found = judge(w, search, renders, EXP, OTHER)
    assert by_trial(found) == {1: "supported", 2: "not_comparable"}
    assert "render: width" in found["interpretations"][1]["problems"][0]
    assert found["best_supported"]["trials"] == [1]
    # The same trial in two tests is ambiguous for that trial only.
    store_test(w, OTHER, loras[1:])
    found = judge(w, search, renders, EXP, OTHER)
    assert by_trial(found)[1] == "not_comparable"
    assert "Several given tests" in found["interpretations"][0]["problems"][0]


def test_two_tests_of_the_baseline_give_no_ranking(done):
    f, w, search, loras, helper, renders = done
    score(helper, "a", [0.9, 0.9, 0.9, 0.9])
    store_test(w, EXP, loras[:2])
    store_test(w, OTHER, [loras[0], loras[2]], width=512)
    found = judge(w, search, renders, EXP, OTHER)
    assert set(by_trial(found).values()) == {"not_comparable"}
    assert "the baseline" in found["interpretations"][0]["problems"][0]
    assert found["best_supported"]["relation"] == "no_ranking"
    assert found["best_supported"]["trials"] == [] and not helper.requests


def test_roles_given_by_position_need_one_prompt_order(done):
    f, w, search, loras, helper, renders = done
    score(helper, "a", [0.9, 0.9, 0.9, 0.9])
    turned = dict(BENCHMARK, prompts=BENCHMARK["prompts"][::-1])
    store_test(w, EXP, loras[:2], role=None)
    store_test(w, OTHER, loras[2:], turned, role=None)
    with pytest.raises(Problem, match="same order"):
        judge(w, search, renders, EXP, OTHER, render_roles=["A", "skip"])
    store_test(w, OTHER, loras[2:], role=None)
    found = judge(w, search, renders, EXP, OTHER, render_roles=["A", "skip"])
    assert by_trial(found) == {1: "supported", 2: "supported"}


def test_another_difference_in_the_training_disqualifies_a_trial(done):
    f, w, search, loras, helper, renders = done
    store_test(w, EXP, loras)
    score(helper, "a", [0.9, 0.9, 0.9, 0.9])
    path = str(w.resolve(loras[1]))
    f.metas[path] = f.metas[path] | dict(ss_batch_size_per_device="4")
    found = judge(w, search, renders, EXP)
    assert by_trial(found) == {1: "not_comparable", 2: "supported"}
    assert "batch" in found["interpretations"][0]["problems"][0]


def test_epoch_comparisons_are_recognised_by_their_cases(done):
    f, w, search, loras, helper, renders = done
    record = w.store.get("srch", search)
    cases = [dict(prompt=p, seed=s) for s in (11, 12) for p in BENCHMARK["prompts"]]
    plan = dict(operation="royale", cases=cases, candidates=[dict(sha256="x")])
    w.store.put(EXP, dict(experiment_id=EXP, state="complete", plan=plan))
    ((key, held, exact),) = w.rendered([EXP], {(c["prompt"], c["seed"]) for c in cases})
    assert (key, held, exact) == (EXP, {"x"}, True)
    assert record["benchmark"] == BENCHMARK


def test_every_finished_trial_can_be_tested_by_compare_epochs(tmp_path, monkeypatch):
    f, w = make_search_lab(tmp_path, monkeypatch)
    f.gallery = [str(f.root / "dataset" / f"pic{n}.png") for n in range(3)]
    pair = dict(prompts=["zwxem, a woman at sea", "a woman at sea"], seeds=[1, 2])
    held = dict(prompts=["zwxem, a woman in a hall", "a woman in a hall"], seeds=[3, 4])
    goals = [dict(metric="separation")]
    search, _ = approve(w, objectives=goals, benchmark=pair, holdout=held)
    for _ in range(3):
        f.train_to_end()
        view = go_on(w, search)
    assert view["state"] == "complete"
    record = w.store.get("srch", search)
    for trial in view["trials"]:
        plan = w.compare_epochs(
            trial["run"], *pair["prompts"], pair["seeds"], width=256, height=256
        )
        assert plan["plan_id"] and plan["candidates"][-1]["epoch"] == 12
        w.store.put(EXP, dict(experiment_id=EXP, state="complete", plan=plan))
        ((_, shas, exact),) = w.rendered([EXP], cells(record["benchmark"]))
        assert exact and w.lora_sha(trial["checkpoint"]) in shas


def test_results_need_tests_and_a_valid_baseline(done):
    f, w, search, loras, helper, renders = done
    with pytest.raises(Problem, match="need tests"):
        w.get_search(search, subjects=subjects(renders))
    w.store.put(OTHER, dict(experiment_id=OTHER, state="complete", plan=dict(operation="sweep")))  # fmt: skip
    with pytest.raises(Problem, match="full-quality tests or epoch"):
        judge(w, search, renders, OTHER)
    store_test(w, EXP, loras)
    record = w.store.get("srch", search)
    record["trials"][0]["state"] = "invalid"
    w.store.put(search, record)
    with pytest.raises(Problem, match="baseline has no finished"):
        judge(w, search, renders, EXP)
