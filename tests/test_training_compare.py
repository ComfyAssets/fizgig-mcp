"""Synthetic tests for the two opt-in advisor inputs."""

import json

import pytest
import test_royale
from platform_marks import private_folders
from test_visual_review import vote

from fizgig_mcp.caption_audit import evidence_id
from fizgig_mcp.caption_review_state import HUMAN_FILE
from fizgig_mcp.client import Problem
from fizgig_mcp.crosscheck import SETTINGS
from fizgig_mcp.training_compare import (
    Controls,
    caption_changes,
    diagnostic_rows,
    settings,
)

tour = test_royale.tour


def handles(w, run):
    return [x["checkpoint"] for x in w.list_checkpoints(run)["items"]][:2]


@private_folders
def test_private_import_is_opt_in_and_fails_closed(tour, monkeypatch):
    f, w, run = tour
    ck, _ = handles(w, run)
    folder = f.root / "private"
    folder.mkdir(mode=0o700)
    votes = []
    for i in range(6):
        photo = f.folder / f"ref{i}.png"
        caption = photo.with_suffix(".txt")
        caption.write_text(f"token, blue suit, private {i}", encoding="utf-8")
        if i < 2:
            votes.append(
                dict(
                    evidence_id=evidence_id(photo, caption),
                    source="human",
                    attribute="clothing",
                    verdict="contradicts",
                    observed=["secret garment"],
                    caption_phrase="blue suit",
                )
            )
    data = folder / HUMAN_FILE
    data.write_text(
        json.dumps(
            dict(version=2, revision=3, observations=votes, policy=dict(hair="bind"))
        ),
        encoding="utf-8",
    )
    before = data.read_bytes()
    monkeypatch.setenv("FIZGIG_CAPTION_REVIEWS", json.dumps({run: str(folder)}))

    def audit():
        out = w.review_sample_prompts(ck, advisor=True, caption_reviews=True)
        for word in ("cap-", "ref0", "secret garment", "blue suit", str(f.root)):
            assert word not in json.dumps(out)
        return out["observations"]["caption_audit"]

    assert (
        "review_import"
        not in w.review_sample_prompts(ck, advisor=True)["observations"][
            "caption_audit"
        ]
    )
    result = audit()
    assert result["review_import"] == dict(
        status="verified", revision=3, human_verdicts=2
    )
    assert result["policy"]["attributes"]["hair"]["policy"] == "bind"
    assert result["conclusion"] == "repeatable_issue"
    assert result["visual_accuracy"] == "partial"
    (f.folder / "ref1.txt").write_text("token, changed", encoding="utf-8")
    stale = audit()
    assert stale["review_import"]["status"] == "stale"
    assert (
        stale["visual_accuracy"] == "unknown" and stale["policy"]["status"] == "unknown"
    )
    assert data.read_bytes() == before
    data.write_text("not valid", encoding="utf-8")
    assert audit()["review_import"]["status"] == "unavailable"
    data.unlink()
    assert audit()["review_import"]["status"] == "no_verdicts"
    data.symlink_to(f.folder / "ref0.txt")
    assert audit()["review_import"]["status"] == "unavailable"
    monkeypatch.setenv("FIZGIG_CAPTION_REVIEWS", "{}")
    assert audit()["review_import"]["status"] == "not_configured"
    assert not f.posts


def test_comparison_connected_and_offline(tour, monkeypatch):
    f, w, run = tour
    ck, ref = handles(w, run)
    for i in range(6):
        (f.folder / f"ref{i}.txt").write_text(
            f"token, private garment {i}", encoding="utf-8"
        )
    before = w.store.database.read_bytes()
    out = w.review_sample_prompts(ck, advisor=True, compare_to=ref)[
        "training_comparison"
    ]
    assert out["current_sidecars"]["matched_images"] == 6
    assert out["current_sidecars"]["changed"] == 0 and out["trigger_changed"] is False
    assert "private garment" not in json.dumps(out)
    assert out["reference"]["checkpoint"] == ref
    assert not f.posts
    monkeypatch.setattr(w, "api", lambda *args: pytest.fail("offline used HTTP"))
    offline = w.review_sample_prompts(
        ck, advisor=True, compare_to=ref, saved_only=True
    )["training_comparison"]
    assert offline["current_sidecars"] is None and offline["trigger_changed"] is None
    assert (
        offline["current"]["settings"] is None
        and offline["reference"]["settings"] is None
    )
    assert before == w.store.database.read_bytes()
    for args in (
        dict(compare_to=ref),
        dict(advisor=True, compare_to=ck),
        dict(caption_reviews=True),
        dict(advisor=True, caption_reviews=True, saved_only=True),
    ):
        with pytest.raises(Problem):
            w.review_sample_prompts(ck, **args)


def test_compare_unique_photos_and_requested_settings(tmp_path):
    def run(trigger, reg):
        folder = tmp_path / trigger
        folder.mkdir()
        for i in range(4):
            (folder / f"{trigger}{i}.png").write_bytes(bytes([min(i, 2)]))
            (folder / f"{trigger}{i}.txt").write_text(
                trigger + (", red" if reg or i else ", green"), encoding="utf-8"
            )
        return dict(
            image_folder=str(folder),
            values=dict(
                CAPTION_TRIGGER_WORD=trigger,
                FAMILY_DOP=True,
                FAMILY_DOP_CLASS="woman",
                FAMILY_REG_ON=reg,
            ),
        )

    a, b = run("alpha", False), run("beta", True)
    assert caption_changes(a, b) == dict(
        matched_images=2,
        current_unmatched=2,
        reference_unmatched=2,
        changed=2,
        trigger_only=1,
    )
    assert settings(a)["dop_setup"] == "configured"
    assert settings(b)["dop_setup"] == "regularisation_selected"
    a["values"]["FAMILY_DOP_CLASS"] = ""
    assert settings(a)["dop_setup"] == "incomplete"


def test_diagnostic_pairs_are_seed_scoped():
    r = dict(
        plan=dict(variants={"A": {"x": 0}, "B": {"x": 0.5}}),
        pairs=[
            dict(
                seed=seed,
                variant=variant,
                role=role,
                metrics=dict(like=dict(baseline=a, tweaked=b, delta=b - a)),
            )
            for seed in (1, 2)
            for variant in ("A", "B")
            for role, a, b in [("trigger", 0.7, 0.1), ("class", 0.4, 0.15)]
        ],
    )
    assert diagnostic_rows(r, [1]) == [
        dict(
            seed=1,
            variant="A",
            zeroed_blocks=1,
            zeroed_blocks_group=None,
            triggered=70,
            plain=40,
            separation=30,
            plain_lift=25,
        )
    ]
    r["pairs"][0]["metrics"]["like"]["baseline"] = None
    assert diagnostic_rows(r, [1]) == []


def test_verified_sweep_controls_and_damage(tour):
    f, w, run = tour
    ck, ref = handles(w, run)
    w.enabled.add("sweep")
    plan = w.sweep_blocks(
        ck, "private trigger", "private class", [101, 102], [{"a": 0.0}], 256, 256
    )
    record = test_royale.finish(w, plan["plan_id"])

    def read():
        result = w.review_sample_prompts(
            ck, advisor=True, saved_only=True, compare_to=ref
        )
        assert "private class" not in json.dumps(result)
        return result["training_comparison"]["current"]["sweeps"][0]

    row = read()
    assert row["plain_prompt_group"] == 1 and len(row["diagnostics"]) == 2
    record["pairs"][0]["prompt"] = "incorrect"
    w.store.put(record["experiment_id"], record)
    assert "diagnostics" not in read()


PLAN = dict(
    operation="sweep",
    family="test",
    class_prompt="plain",
    trigger_prompt="token",
    seeds=[1],
    width=256,
    height=256,
    model_choices=dict(render_choice=None, inference_int8=""),
    render_settings="digest",
    sampler="upstream default",
    fast=True,
    turbo=False,
    baseline="Original LoRA at 1.0",
    variants={"A": {"a": 0.0}},
)


class Stamps:
    def reference_stamps(self, record):
        return [(1, 2)]


def sweep_record(embedder="one", **changes):
    plan = {**PLAN, **changes}
    return dict(
        plan=plan,
        pairs=[
            dict(
                seed=seed,
                variant=variant,
                role=role,
                metrics=dict(
                    embedder=embedder, like=dict(baseline=0.6, tweaked=0.5, delta=-0.1)
                ),
            )
            for seed in plan["seeds"]
            for variant in plan["variants"]
            for role in ("trigger", "class")
        ],
    )


def compared(*records):
    controls = Controls()
    for i, record in enumerate(records):
        controls.add(Stamps(), record, dict(experiment_id=str(i)))
    return [controls.rows[str(i)] for i in range(len(records))]


DIFFERENT = dict(
    width=1024,
    height=1024,
    family="other",
    model_choices=dict(render_choice=None, inference_int8="1"),
    render_settings="another digest",
    sampler="euler",
    fast=False,
    turbo=True,
    baseline="Another baseline",
)


def test_every_comparable_setting_is_covered():
    """A field added to crosscheck.SETTINGS must get a case in DIFFERENT."""
    assert set(DIFFERENT) == {"width", "height", *(k for k, _ in SETTINGS)}


def test_identical_render_controls_share_a_group():
    a, b = compared(sweep_record(), sweep_record())
    assert a["render_settings_group"] == b["render_settings_group"] == 1


@pytest.mark.parametrize("field", DIFFERENT)
def test_each_differing_setting_separates_render_groups(field):
    a, b = compared(sweep_record(), sweep_record(**{field: DIFFERENT[field]}))
    assert (a["render_settings_group"], b["render_settings_group"]) == (1, 2)


def test_different_face_models_separate_render_groups():
    a, b = compared(sweep_record(), sweep_record(embedder="two"))
    assert (a["render_settings_group"], b["render_settings_group"]) == (1, 2)


@pytest.mark.parametrize("field", DIFFERENT)
def test_a_missing_setting_has_no_render_group(field):
    (row,) = compared(sweep_record(**{field: None}))
    assert row["render_settings_group"] is None


def test_an_unknown_face_model_has_no_render_group():
    (row,) = compared(sweep_record(embedder=None))
    assert row["render_settings_group"] is None


def test_rows_identify_the_variant_and_the_zeroed_block_set():
    first, second = compared(
        sweep_record(variants={"A": {"a": 0.0}, "B": {"b": 0.0}}),
        sweep_record(variants={"A": {"b": 0}, "B": {"b": 0.0, "a": 0.0}}),
    )

    def rows(side):
        return [(r["variant"], r["zeroed_blocks_group"]) for r in side["diagnostics"]]

    assert rows(first) == [("A", 1), ("B", 2)]
    assert rows(second) == [("A", 2), ("B", 3)]


def test_rejected_seeds_stay_out_of_the_comparison(tour):
    _, w, run = tour
    ck, ref = handles(w, run)
    w.enabled.add("sweep")
    preview = w.sweep_blocks(
        ck, "token person", "person", [101, 102], [{"a": 0.0}], 256, 256
    )
    exp = test_royale.finish(w, preview["plan_id"])["experiment_id"]
    targets = w.score_experiment(exp)["visual_review"]["targets"]
    votes = [
        vote(t, decision="exclude", reasons=["cropped_face"])
        if t["seed"] == 102
        else vote(t)
        for t in targets
    ]
    w.score_experiment(exp, visual_reviews=votes, save_review="new")
    result = w.review_sample_prompts(ck, advisor=True, saved_only=True, compare_to=ref)
    (row,) = result["training_comparison"]["current"]["sweeps"]
    assert row["status"] == "reviewed"
    assert [d["seed"] for d in row["diagnostics"]] == [101]


def test_errors_name_the_comparison_checkpoint(tour, monkeypatch):
    _, w, run = tour
    ck, ref = handles(w, run)
    real, calls = w.history, []

    def history(key):
        calls.append(key)
        if len(calls) == 2:
            raise Problem("This folder belongs to a newer run.")
        return real(key)

    monkeypatch.setattr(w, "history", history)
    with pytest.raises(Problem, match="^Comparison checkpoint: This folder belongs"):
        w.review_sample_prompts(ck, advisor=True, compare_to=ref)

    def primary(key):
        raise Problem("This folder belongs to a newer run.")

    monkeypatch.setattr(w, "history", primary)
    with pytest.raises(Problem, match="^This folder belongs"):
        w.review_sample_prompts(ck, advisor=True, compare_to=ref)


# ---------------------------------------------------------------- caption review import


@pytest.fixture
def imported(tour, monkeypatch):
    """A connected run whose private review holds two human contradictions."""
    f, w, run = tour
    folder = f.root / "private"
    folder.mkdir(mode=0o700)
    votes = []
    for i in range(6):
        photo = f.folder / f"ref{i}.png"
        caption = photo.with_suffix(".txt")
        caption.write_text(f"token, blue suit {i}", encoding="utf-8")
        if i < 2:
            votes.append(
                dict(
                    evidence_id=evidence_id(photo, caption),
                    source="human",
                    attribute="clothing",
                    verdict="contradicts",
                    observed=["red dress"],
                    caption_phrase="blue suit",
                )
            )

    def save(target=folder, observations=votes):
        (target / HUMAN_FILE).write_text(
            json.dumps(dict(version=2, revision=1, observations=observations)),
            encoding="utf-8",
        )
        monkeypatch.setenv("FIZGIG_CAPTION_REVIEWS", json.dumps({run: str(target)}))

    def read():
        ck, _ = handles(w, run)
        return w.review_sample_prompts(ck, advisor=True, caption_reviews=True)

    save()
    return f, folder, votes, save, read


def status(result):
    return result["observations"]["caption_audit"]["review_import"]["status"]


@private_folders
def test_verified_import_drives_the_next_check(imported):
    _, _, _, _, read = imported
    out = read()
    audit = out["observations"]["caption_audit"]
    assert status(out) == "verified" and audit["conclusion"] == "repeatable_issue"
    assert out["hypothesis"] == audit["finding"]
    assert out["next_check"]["test"] == audit["check"]["test"]


@private_folders
def test_failed_import_is_surfaced_in_the_next_check(imported):
    f, _, _, _, read = imported
    (f.folder / "ref1.txt").write_text("token, changed", encoding="utf-8")
    out = read()
    assert status(out) == "stale"
    assert "caption review could not be verified" in out["hypothesis"]
    assert "run mapping" in out["next_check"]["test"]


@private_folders
def test_import_refuses_an_observation_without_a_readable_caption(imported):
    f, _, votes, save, read = imported
    photo = f.folder / "ref2.png"
    photo.with_suffix(".txt").unlink()
    bare = dict(
        evidence_id=evidence_id(photo, photo.with_suffix(".txt")),
        source="human",
        attribute="clothing",
        verdict="omits",
        observed=["red dress"],
        caption_phrase=None,
    )
    save(observations=[*votes, bare])
    assert status(read()) == "stale"


@private_folders
@pytest.mark.parametrize("place", ["same", "inside", "around"])
def test_import_refuses_overlapping_folders(imported, place):
    f, _, _, save, read = imported
    target = dict(same=f.folder, inside=f.folder / "nested", around=f.root)[place]
    target.mkdir(mode=0o700, exist_ok=True)
    target.chmod(0o700)
    save(target)
    assert status(read()) == "unavailable"


@private_folders
@pytest.mark.parametrize("mode", [0o750, 0o705])
def test_import_refuses_a_folder_others_can_open(imported, mode):
    _, folder, _, _, read = imported
    folder.chmod(mode)
    assert status(read()) == "unavailable"
