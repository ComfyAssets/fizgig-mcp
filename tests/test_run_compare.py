"""compare_runs over two synthetic runs, their LoRA files, datasets and saved tests."""

import hashlib
import json
import os

import pytest
import test_face_scoring
import test_royale
from comfy_fake import edit_profiles, finish, make_lab
from test_recipe import metadata
from test_render_scoring import EXP

from fizgig_mcp.client import Problem
from fizgig_mcp.run_compare import epoch_cells, render_settings
from fizgig_mcp.run_triggers import PromptKey, prompt_keys, run_triggers, trigger_fields
from fizgig_mcp.server import TOOLS, WRITES

tour = test_royale.tour
scoring = test_face_scoring.scoring
subjects = test_face_scoring.subjects

OTHER = "exp-" + "b" * 32
STARTED = 1_700_000_000
SEEDS = (11, 12)


def dataset(folder, count=3, caption="words"):
    folder.mkdir(exist_ok=True)
    for i in range(count):
        for name, data in ((f"s{i}.png", b"%d" % i), (f"s{i}.txt", caption.encode())):
            (folder / name).write_bytes(data)
            os.utime(folder / name, (STARTED - 100, STARTED - 100))


def with_config(meta, **changes):
    """The metadata with changed top-level fields of its training record; None removes one."""
    cfg = json.loads(meta["fizgig_training_config"]) | changes
    cfg = {k: v for k, v in cfg.items() if v is not None}
    return meta | dict(fizgig_training_config=json.dumps(cfg))


def with_spec(meta, section, **changes):
    spec = json.loads(meta["fizgig_training_config"])["training_spec"]
    return with_config(meta, training_spec=spec | {section: spec[section] | changes})


@pytest.fixture
def two(scoring, tmp_path, monkeypatch):
    """(workbench, helper, renders, checkpoint handles, metadata by run, history values)."""
    w, _, renders, helper, _ = scoring
    real = w.api
    metas, runs = {}, []
    for n in ("one", "two"):
        root = tmp_path / f"run-{n}"
        root.mkdir()
        (root / f"{n}-000020.safetensors").write_bytes(n.encode())
        dataset(tmp_path / f"photos-{n}")
        metas[n] = metadata() | dict(
            ss_training_started_at=str(STARTED),
            ss_num_train_images="3",
            ss_num_datasets="1",
        )
        metas[n] = with_config(
            metas[n],
            fizgig_version="v10",
            fizgig_commit="c" * 40,
            fizgig_files_changed=False,
            resolution="1024x1024",
        )
        runs.append(
            dict(
                id=n,
                lora=n,
                family="test",
                output_dir=str(root),
                image_folder=str(tmp_path / f"photos-{n}"),
                result="finished",
                values=dict(CAPTION_TRIGGER_WORD="zwxem", DATASET_CAPTION_EXT=".txt"),
            )
        )

    def api(route, *args, **kw):
        if route == "runs":
            return dict(runs=runs)
        if route == "checkpoints":
            name = kw["run"]
            path = tmp_path / f"run-{name}" / f"{name}-000020.safetensors"
            return dict(items=[dict(path=str(path), kind="lora", size=3, run=name)])
        if route == "metadata":
            return dict(meta=metas["one" if "run-one" in kw["path"] else "two"])
        return real(route, *args, **kw)

    monkeypatch.setattr(w, "api", api)
    handles = [
        w.list_checkpoints(run=r["run"])["items"][0]["checkpoint"]
        for r in w.list_runs()["runs"]
    ]
    return w, helper, renders, handles, metas, runs


def store_render_test(w, key, loras, prompts, seeds=SEEDS, change=None, **plan):
    """A finished full-quality test; loras are run names, prompts are stored prompt fields."""
    prompts = [dict(prompt=f"P{i}", label=None, **p) for i, p in enumerate(prompts, 1)]
    cases, results = [], []
    for i, _ in enumerate(loras, 1):
        for p in prompts:
            for seed in seeds:
                n = len(cases) + 1
                case = dict(render=n, lora=f"L{i}", prompt=p["prompt"], seed=seed)
                cases.append(case)
                data = f"{key}-{n}".encode()
                results.append(
                    dict(case, status="complete", sha256=w.store.image(data))
                )
    if change:
        change(results)
    whole = dict(
        operation="full_quality",
        profile="moss-full",
        width=256,
        height=256,
        strength=1.0,
        negative="private negative",
        comfyui_version="0.49.0",
        comfyui_commit="abc",
        comfyui_dirty=False,
        settings={"KSampler#9.cfg": 2.5},
        loras=[
            dict(
                lora=f"L{i}",
                name=f"{n}-000020.safetensors",
                epoch=20,
                sha256=hashlib.sha256(n.encode()).hexdigest(),
            )
            for i, n in enumerate(loras, 1)
        ],
        prompts=prompts,
        cases=cases,
    )
    w.store.put(
        key,
        dict(
            experiment_id=key, state="complete", plan=whole | plan, results=results
        ),
    )  # fmt: skip


def remember_workflow(w, key):
    """The plan entry and stored profile a real test leaves behind."""
    w.store.put(key.replace("exp-", "plan-"), dict(binding="d" * 64))
    w.store.put("cfp-" + "d" * 24, dict(profile=dict(slots={}, graph={})))


COUPLE = dict(text="private couple words", role="both")
PLAIN = dict(text="private plain words", role="none")


def test_two_runs_in_one_test_are_compared_on_the_same_cells(two):
    w, helper, renders, (a, b), metas, _ = two
    metas["two"] = with_spec(metas["two"], "network", rank=16)
    store_render_test(w, EXP, ["one", "two"], [COUPLE, PLAIN])
    remember_workflow(w, EXP)
    helper.faces = {
        "a0": [[0.8, 0.1], [0.1, 0.6]],
        "a1": [[0.82, 0.1], [0.1, 0.6]],
        "b2": [[0.0, 0.0]],
        "b3": [[0.01, 0.0]],
    }
    before = w.store.database.read_bytes()
    out = w.compare_runs(a, b, EXP, subjects=subjects(renders))
    assert out["verdict"] == "one_recorded_difference", out["unknown"]
    assert out["training_differences"] == ["rank"]
    assert out["dataset"]["status"] == "same"
    assert out["samples"]["matched"] == 4 and out["unmatched"] == []
    assert len(helper.requests) == 1 and len(helper.requests[0]["images"]) == 8
    rows = {(m["metric"], m["subject"]): m for m in out["metrics"]}
    assert rows["likeness_together", "A"]["favours"] == "current"
    assert rows["likeness_together", "B"]["favours"] == "tied"
    assert rows["bleed", "A"]["favours"] == "reference"
    assert out["trade_offs"]["present"]
    assert w.store.database.read_bytes() == before
    text = json.dumps(out)
    for private in ("private", "zwxem", "photos-", str(w.store.root), str(renders)):
        assert private not in text


def test_other_test_settings_and_unknown_evidence_are_listed(two):
    w, _, renders, (a, b), metas, _ = two
    metas["two"] = {}  # an old file without any record
    store_render_test(
        w,
        EXP,
        ["one"],
        [COUPLE, PLAIN],
        settings={
            "KSampler#9.cfg": 2.5,
            "UNETLoader#1.unet_name": "private-a.safetensors",
        },
    )
    store_render_test(
        w,
        OTHER,
        ["two"],
        [PLAIN, COUPLE, dict(text="extra", role="both")],
        seeds=(12, 13),
        settings={
            "KSampler#9.cfg": 4.0,
            "UNETLoader#1.unet_name": "private-b.safetensors",
        },
        comfyui_commit="unknown",
        negative="another",
    )
    out = w.compare_runs(a, b, EXP, OTHER, subjects(renders))
    assert out["verdict"] == "observed_difference"
    assert out["samples"]["matched"] == 2  # seed 12, prompts found by their text
    assert out["samples"]["reference"]["planned"] == 6
    assert out["test_differences"] == [
        "render: negative",
        "render: KSampler#9.cfg",
        "render: UNETLoader#1.unet_name",
    ]
    assert "private" not in json.dumps(out)
    assert {"training: rank", "training: other_settings", "render: comfyui_commit"} <= {
        *out["unknown"]
    }
    assert "dataset" in out["unknown"]


def test_a_setting_outside_the_recipe_counts_as_a_difference(two):
    w, _, _, (a, b), metas, _ = two
    metas["two"] = metas["two"] | dict(ss_face_weight="2.5", ss_odd="private words")
    out = w.compare_runs(a, b)
    assert out["training_differences"] == ["ss_face_weight", "ss_odd"]
    different = {x["field"]: x for x in out["training"]["different"]}
    assert different["ss_face_weight"]["current"] == "not set"
    assert "private words" not in json.dumps(out)


def test_a_comparison_without_a_test_still_lists_the_training(two):
    w, helper, _, (a, b), _, runs = two
    runs[1]["values"] = runs[1]["values"] | dict(FAMILY_DOP_TRIGGER2="other")
    out = w.compare_runs(a, b)
    assert out["verdict"] == "no_matched_pictures" and out["metrics"] == []
    assert out["training_differences"] == ["isolation_triggers"]
    assert not helper.requests


def test_datasets_are_compared_by_content(two, tmp_path):
    w, _, _, (a, b), _, _ = two
    dataset(tmp_path / "photos-two", caption="other words")
    found = w.compare_runs(a, b)["dataset"]
    assert (found["status"], found["captions_changed"]) == ("different", 3)
    (tmp_path / "photos-two" / "s0.txt").write_text("edited now", encoding="utf-8")
    found = w.compare_runs(a, b)["dataset"]
    assert found["status"] == "unknown"
    assert "1 file(s) changed" in found["reference"]["unverified"]
    dataset(tmp_path / "photos-two")
    (tmp_path / "photos-two" / "s2.png").unlink()
    found = w.compare_runs(a, b)["dataset"]
    assert "records 3 training pictures" in found["reference"]["unverified"]


def test_damaged_and_unfinished_pictures_are_left_out(two):
    w, helper, renders, (a, b), _, _ = two

    def change(results):
        (w.store.root / (results[0]["sha256"] + ".png")).write_bytes(b"damaged")
        results[5].update(status="failed", sha256=None)

    store_render_test(w, EXP, ["one", "two"], [COUPLE, PLAIN], change=change)
    out = w.compare_runs(a, b, EXP, subjects=subjects(renders))
    assert out["samples"]["current"] == dict(planned=4, finished=4, damaged=1)
    assert out["samples"]["reference"] == dict(planned=4, finished=3, damaged=0)
    assert out["samples"]["matched"] == 2 and len(helper.requests[0]["images"]) == 4
    assert {x["reason"] for x in out["unmatched"]} == {
        "damaged in current",
        "not finished in reference",
    }


def test_older_records_use_labels_or_given_roles(two):
    w, _, renders, (a, b), _, _ = two
    store_render_test(w, EXP, ["one", "two"], [dict(text="x"), dict(text="y")])
    out = w.compare_runs(a, b, EXP, subjects=subjects(renders))
    assert out["verdict"] == "no_matched_pictures"
    assert {x["reason"] for x in out["unmatched"]} == {"expected people unknown"}
    out = w.compare_runs(
        a, b, EXP, subjects=subjects(renders), render_roles=["both", "A"]
    )
    assert out["samples"]["matched"] == 4
    alone = [m for m in out["metrics"] if m["metric"] == "likeness_alone"]
    assert [m["subject"] for m in alone] == ["A"]
    record = w.store.get("exp", EXP)
    for p, label in zip(record["plan"]["prompts"], ("couple", "solo"), strict=True):
        p["label"] = label
    w.store.put(EXP, record)
    out = w.compare_runs(a, b, EXP, subjects=subjects(renders))
    assert out["samples"]["matched"] == 2


def test_pictures_without_subjects_are_matched_but_not_scored(two):
    w, helper, _, (a, b), _, _ = two
    store_render_test(w, EXP, ["one", "two"], [COUPLE])
    out = w.compare_runs(a, b, EXP)
    assert out["verdict"] == "not_scored" and out["samples"]["matched"] == 2
    assert not helper.requests


def test_bad_inputs_are_refused(two):
    w, helper, renders, (a, b), _, _ = two
    who = subjects(renders)
    store_render_test(w, EXP, ["one"], [dict(text="x", role="C")])
    w.store.put(OTHER, dict(plan=dict(operation="sweep"), state="complete"))
    for args, match in (
        ((a, a), "two different"),
        ((a, b, EXP), "not rendered"),
        ((a, b, OTHER), "score_experiment"),
        ((a, b, EXP, OTHER), "score_experiment"),
        ((a, b, None, OTHER), "needs an experiment_id"),
        ((a, b, None, None, who), "need an experiment_id"),
        ((a, b, EXP, None, who, ["both", "both"]), "one role for each"),
        ((a, b, EXP, None, who, ["Couple"]), "both, none, skip"),
    ):
        with pytest.raises(Problem, match=match):
            w.compare_runs(*args)
    store_render_test(w, EXP, ["one", "two"], [dict(text="x", role="C")])
    with pytest.raises(Problem, match="names neither subject"):
        w.compare_runs(a, b, EXP, subjects=who)
    assert not helper.requests


def test_epoch_comparisons_use_their_saved_scores(tour):
    f, w, run = tour
    r = test_royale.finish(w, test_royale.plan(w, run)["plan_id"])
    items = w.list_checkpoints(run)["items"]
    one, two = items[0]["checkpoint"], items[1]["checkpoint"]
    key = r["experiment_id"]
    posts = len(f.posts)
    out = w.compare_runs(two, one, key)
    assert out["test"] == "royale" and out["samples"]["matched"] == 2
    rows = {m["metric"]: m for m in out["metrics"]}
    assert rows["triggered_likeness"]["difference"]["mean"] == 30
    assert rows["plain_likeness"]["favours"] == "current"
    assert rows["separation"]["difference"]["mean"] == 50
    assert out["same_experiment"] and out["scores_comparable"]
    # The test does not record its Fizgig version: sharing the test does not make it known.
    assert out["render"]["unknown"] == ["fizgig_version"]
    # Another scoring photo set: the scores stay visible, the difference is withheld.
    record = w.store.get("exp", key)
    record["plan"]["references"] = record["plan"]["references"][:2]
    w.store.put(OTHER, record)
    out = w.compare_runs(two, one, key, OTHER)
    assert out["scores_comparable"] is False and out["verdict"] == "not_scored"
    assert "evaluation: scoring_photos" in out["test_differences"]
    (w.store.root / (r["batches"][0]["images"][0]["sha256"] + ".png")).unlink()
    out = w.compare_runs(two, one, key)
    assert out["samples"]["reference"]["damaged"] >= 1
    assert len(f.posts) == posts


def test_the_tool_is_listed_as_read_only():
    assert "compare_runs" in TOOLS and "compare_runs" not in WRITES


def test_the_workflow_is_recognised_across_real_records(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda _: None)
    _, _, w, _ = make_lab(tmp_path, monkeypatch)

    def run(**changes):
        args = dict(
            profile="moss-full",
            loras=["set/subjecta-000001.safetensors"],
            prompts=[dict(text="two people", role="both")],
            seeds=[11],
        )
        r = finish(w, w.plan_full_quality_test(**{**args, **changes})["plan_id"])
        return render_settings(w.store, r["experiment_id"], r["plan"])

    first = run()
    assert first["workflow"] and None not in {
        first[k] for k in ("width", "strength", "comfyui_version")
    }
    # Values a render fills in are compared on their own, not as another workflow.
    second = run(strength=0.5, negative="words")
    assert second["workflow"] == first["workflow"]
    assert second["strength"] != first["strength"]

    def rewire(profiles):
        graph = profiles["moss-full"]["graph"]
        key = next(k for k, n in graph.items() if n["class_type"] == "KSampler")
        graph[key]["inputs"]["steps"] += 1

    edit_profiles(tmp_path, rewire)
    assert run()["workflow"] != first["workflow"]


def test_a_shared_test_does_not_make_missing_evidence_known(two):
    w, _, renders, (a, b), metas, _ = two
    metas["two"] = with_spec(metas["two"], "network", rank=16)
    store_render_test(
        w, EXP, ["one", "two"], [COUPLE], comfyui_commit="unknown", comfyui_dirty=True
    )
    out = w.compare_runs(a, b, EXP, subjects=subjects(renders))
    assert out["same_experiment"] and out["verdict"] == "observed_difference"
    assert out["render"]["unknown"] == ["workflow", "comfyui_commit", "comfyui_changes"]


@pytest.mark.parametrize(
    ("values", "meta", "reason"),
    [
        (dict(TRAIN_SUBFOLDERS=True), {}, "folders"),
        (dict(FAMILY_MULTICONCEPT=True), {}, "folders"),
        ({}, dict(ss_num_datasets="2"), "folders"),
        ({}, dict(ss_num_datasets=""), "folders"),
        (dict(DATASET_CAPTION_EXT=""), {}, "caption"),
        ({}, dict(ss_num_train_images=""), "how many"),
    ],
)
def test_an_incompletely_read_dataset_is_never_the_same(two, values, meta, reason):
    w, _, _, (a, b), metas, runs = two
    assert w.compare_runs(a, b)["dataset"]["status"] == "same"
    for n in (0, 1):
        runs[n]["values"] = runs[n]["values"] | values
        metas[("one", "two")[n]] |= meta
    found = w.compare_runs(a, b)["dataset"]
    assert found["status"] == "unknown"
    assert reason in found["current"]["unverified"]


def test_two_empty_folders_are_not_the_same_dataset(two, tmp_path):
    w, _, _, (a, b), metas, _ = two
    for n in ("one", "two"):
        metas[n]["ss_num_train_images"] = "0"
        for file in (tmp_path / f"photos-{n}").iterdir():
            file.unlink()
    found = w.compare_runs(a, b)["dataset"]
    assert (
        found["status"] == "unknown" and "no pictures" in found["current"]["unverified"]
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_the_base_model_is_always_compared_and_never_shown(two, legacy):
    w, _, _, (a, b), metas, _ = two

    def model(name, value):
        if legacy:
            metas[name].pop("fizgig_training_config", None)
        else:
            metas[name] = with_config(metas[name], base_model=None)
        metas[name]["ss_sd_model_name"] = value

    model("one", "private-a.safetensors")
    model("two", "private-b.safetensors")
    out = w.compare_runs(a, b)
    assert "base_model" in out["training_differences"]
    assert "private" not in json.dumps(out)
    model("two", "")
    assert "base_model" in w.compare_runs(a, b)["training"]["unknown"]


@pytest.mark.parametrize("bounds", [{}, dict(adaptive_lr_min=1e-5)])
def test_an_adaptive_rate_without_its_limits_is_unknown(two, bounds):
    w, _, _, (a, b), metas, _ = two
    for n in metas:
        metas[n] = with_spec(metas[n], "optimizer", adaptive_lr=True, **bounds)
    assert "adaptive_lr" in w.compare_runs(a, b)["training"]["unknown"]


def test_an_unknown_or_modified_trainer_version_is_unknown(two):
    w, _, _, (a, b), metas, _ = two
    for n in metas:
        metas[n] = with_config(
            metas[n],
            fizgig_version="unknown",
            fizgig_commit=None,
            fizgig_files_changed=True,
            resolution=None,
        )
    assert {
        "fizgig_version",
        "fizgig_commit",
        "fizgig_files_changed",
        "resolution",
    } <= {*w.compare_runs(a, b)["training"]["unknown"]}


# -- runs trained with different trigger words


def retrigger(metas, runs, n, *words):
    """Give run n (0 or 1) one trigger word, or two people's."""
    metas[("one", "two")[n]]["modelspec.trigger_phrase"] = ", ".join(words)
    change = dict(CAPTION_TRIGGER_WORD=words[0])
    if len(words) == 2:
        change = dict(
            FAMILY_MULTICONCEPT=True,
            FAMILY_CONCEPT_COUNT="2",
            FAMILY_DOP_TRIGGER=words[0],
            FAMILY_DOP_TRIGGER2=words[1],
        )
    runs[n]["values"] = runs[n]["values"] | change


def matched(two, prompts_a, prompts_b, who=None, **kw):
    w, _, renders, (a, b), _, _ = two
    store_render_test(w, EXP, ["one"], [dict(text=t, role="both") for t in prompts_a])
    store_render_test(w, OTHER, ["two"], [dict(text=t, role="both") for t in prompts_b])
    out = w.compare_runs(a, b, EXP, OTHER, who or subjects(renders), **kw)
    return out["samples"]["matched_prompts"], out


def test_prompts_match_after_replacing_each_runs_own_trigger(two):
    _, _, _, _, metas, runs = two
    retrigger(metas, runs, 1, "qqword")
    count, out = matched(
        two,
        ["zwxem, a portrait", "a person", "zwxems on a wall", "a photo of zwxem"],
        ["qqword, a portrait", "a person", "qqwords on a wall", "qqword, a photo of"],
    )
    assert count == 2  # not the longer word, and not the other position
    assert out["training_differences"] == ["trigger_words"]
    assert "zwxem" not in json.dumps(out) and "qqword" not in json.dumps(out)


def test_a_prompt_with_the_other_runs_trigger_is_not_the_same_prompt(two):
    _, _, _, _, metas, runs = two
    retrigger(metas, runs, 1, "qqword")
    # Triggered for the first run only, although the text is identical.
    assert matched(two, ["zwxem, a portrait"], ["zwxem, a portrait"])[0] == 0


def test_without_a_recorded_trigger_only_identical_prompts_match(two):
    _, _, _, _, metas, runs = two
    metas["two"].pop("modelspec.trigger_phrase")
    runs[1]["values"] = dict(DATASET_CAPTION_EXT=".txt")
    count, out = matched(two, ["zwxem, a man", "a man"], ["qqword, a man", "a man"])
    assert count == 1 and "trigger_words" in out["training"]["unknown"]


def test_two_peoples_triggers_follow_the_order_of_the_subjects(two):
    w, _, _, (a, b), metas, runs = two
    retrigger(metas, runs, 0, "aaa1", "bbb2")
    retrigger(metas, runs, 1, "ccc3", "ddd4")
    texts = ["aaa1 left of bbb2"], ["ccc3 left of ddd4", "ddd4 left of ccc3"]
    count, out = matched(two, *texts)
    assert count == 1 and out["samples"]["unmatched"] == 2
    assert {x["prompt"] for x in out["unmatched"]} == {"P2"}
    assert out["training_differences"] == ["trigger_words"]
    # Nobody said who is who: the texts must be identical.
    assert w.compare_runs(a, b, EXP, OTHER)["samples"]["matched"] == 0


def test_a_shared_trigger_in_another_place_is_not_mapped_by_order(two):
    _, _, _, _, metas, runs = two
    retrigger(metas, runs, 0, "aaa1", "bbb2")
    retrigger(metas, runs, 1, "bbb2", "aaa1")
    texts = ["aaa1 left of bbb2", "bbb2 alone"], ["aaa1 left of bbb2", "aaa1 alone"]
    assert matched(two, *texts)[0] == 1  # the identical one
    retrigger(metas, runs, 1, "bbb2", "ccc3")
    assert matched(two, ["aaa1 left of bbb2"], ["bbb2 left of ccc3"])[0] == 0


def test_given_roles_reach_the_other_runs_prompts(two):
    w, _, renders, (a, b), metas, runs = two
    retrigger(metas, runs, 1, "qqword")
    who = subjects(renders)
    store_render_test(w, EXP, ["one"], [dict(text="zwxem, x")])
    store_render_test(w, OTHER, ["two"], [dict(text="y"), dict(text="qqword, x")])
    out = w.compare_runs(a, b, EXP, OTHER, who, ["A"])
    assert out["samples"]["matched"] == 2
    # One test with a prompt for each run: roles go by position on both sides.
    prompts = [dict(text="zwxem, x"), dict(text="qqword, x")]
    store_render_test(w, EXP, ["one", "two"], prompts)
    out = w.compare_runs(a, b, EXP, None, who, ["A", "A"])
    assert out["samples"]["matched"] == 2


def test_epoch_pairs_need_the_trigger_in_the_same_place(tour):
    f, w, run = tour
    items = w.list_checkpoints(run)["items"]
    one, two = items[0]["checkpoint"], items[1]["checkpoint"]

    def test(prompt):
        plan = w.compare_epochs(run, prompt, "a portrait", [0], limit=4, width=256, height=256)  # fmt: skip
        return test_royale.finish(w, plan["plan_id"])["experiment_id"]

    first, moved, again = map(
        test, ("token, a portrait", "a portrait, token", "token, a portrait")
    )
    out = w.compare_runs(two, one, first, moved)
    assert out["samples"]["matched"] == 0 and out["metrics"] == []
    assert w.compare_runs(two, one, first, again)["samples"]["matched"] == 1


def test_epoch_pairs_of_two_triggers_are_matched():
    def cells(trigger):
        cases = [
            dict(seed=1, role="trigger", prompt=f"{trigger}, a portrait"),
            dict(seed=1, role="class", prompt="a portrait"),
        ]
        plan = dict(cases=cases, candidates=[dict(epoch=1, sha256="s")])
        return epoch_cells(None, plan, {}, "s", PromptKey([trigger]))

    assert cells("zwxem")[0]["key"] == cells("qqword")[0]["key"]


PHRASE = "modelspec.trigger_phrase"
PEOPLE = {"FAMILY_DOP_TRIGGER": "aaa1", "FAMILY_DOP_TRIGGER2": "bbb2"}


def people(count, **boxes):
    return dict(PEOPLE, FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_COUNT=count, **boxes)


def test_a_display_phrase_is_never_a_training_trigger():
    def words(phrase, **values):
        return run_triggers(
            {PHRASE: phrase}, dict(METADATA_TRIGGER_PHRASE=phrase, **values)
        )

    current = words("red dress", CAPTION_TRIGGER_WORD="")
    reference = words("blue coat", CAPTION_TRIGGER_WORD="trigger_word")
    assert current is None and reference is None
    one, two = prompt_keys(current, reference, ordered=False)
    assert one("a person in a red dress") != two("a person in a blue coat")
    assert words("red dress", CAPTION_TRIGGER_WORD="zwxem") == ["zwxem"]


def test_the_older_file_word_comes_before_the_form():
    old = run_triggers(dict(ss_trigger_word="zwxem,"), {})
    other = run_triggers(
        dict(ss_trigger_word="qqword"), dict(CAPTION_TRIGGER_WORD="stale")
    )
    assert (old, other) == (["zwxem"], ["qqword"])
    one, two = prompt_keys(old, other, ordered=False)
    assert one("zwxem, a portrait") == two("qqword, a portrait")
    assert run_triggers({PHRASE: "new", "ss_trigger_word": "old"}, {}) == ["new"]
    shown = dict(METADATA_TRIGGER_PHRASE="red dress", CAPTION_TRIGGER_WORD="form")
    assert run_triggers({PHRASE: "red dress", "ss_trigger_word": "own"}, shown) == [
        "own"
    ]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (people("2"), ["aaa1", "bbb2"]),
        (people("2", FAMILY_DOP_TRIGGER3="stale"), ["aaa1", "bbb2"]),
        (people("2") | dict(FAMILY_DOP_TRIGGER2=""), None),
        (people("3"), None),  # the third person's word is missing
        (people("3", FAMILY_DOP_TRIGGER4="ddd4"), None),
        (people("3", FAMILY_DOP_TRIGGER3="ccc3"), ["aaa1", "bbb2", "ccc3"]),
        (PEOPLE, None),  # how many people were active is not recorded
        (dict(PEOPLE, FAMILY_MULTICONCEPT=False, CAPTION_TRIGGER_WORD="x"), ["x"]),
        (dict(FAMILY_MULTI_PERSON=True, CAPTION_TRIGGER_WORD="x"), None),
    ],
)
def test_every_active_person_needs_a_recorded_trigger(values, expected):
    assert run_triggers({}, values) == expected


def test_three_people_are_never_mapped_and_unused_boxes_are_no_difference():
    three = run_triggers({}, people("3", FAMILY_DOP_TRIGGER3="ccc3"))
    one, two = prompt_keys(three, ["ddd4", "eee5", "fff6"], ordered=True)
    assert one("aaa1, x") != two("ddd4, x")
    unused = people("2", FAMILY_DOP_TRIGGER3="stale")
    assert trigger_fields({}, unused) == trigger_fields({}, people("2"))
