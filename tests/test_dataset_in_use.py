"""Every folder a run reads is in use, not only its training folder."""

import pytest
from dataset_fake import ONE_FOLDER, finish, make_lab, private, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import image_id
from fizgig_mcp.run_folders import secondary_folders, use_of

FOUR = dict(FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_COUNT="4 subjects")
EXTRAS = dict(FAMILY_KIND="edit", FAMILY_EDIT_PICTURES="The photo + extra pictures")
PAIRS = dict(FAMILY_KIND="slider", FAMILY_SLIDER_SOURCE="Photo pairs")
KINDS = {
    "subject 2": (dict(FAMILY_MULTICONCEPT=True), "FAMILY_CONCEPT_DIR"),
    "subject 3": (FOUR, "FAMILY_CONCEPT_DIR3"),
    "subject 4": (FOUR, "FAMILY_CONCEPT_DIR4"),
    "regularisation": (dict(FAMILY_REG_ON=True), "FAMILY_REG_DIR"),
    "fine-tune regularisation": (dict(FAMILY_KIND="finetune"), "FAMILY_FT_REG_DIR"),
    "edit originals": (dict(FAMILY_KIND="edit"), "FAMILY_EDIT_DIR"),
    "edit extras": (EXTRAS, "FAMILY_EDIT_EXTRAS_DIR"),
    "slider": (dict(FAMILY_KIND="slider"), "FAMILY_SLIDER_DIR"),
    "slider, as the form saves it": (PAIRS, "FAMILY_SLIDER_DIR"),
}
STATES = ("starting", "running", "paused", "queued")


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def run_with(f, state, values, main=None):
    """A run on another folder (by default one far from the dataset) with these settings."""
    main = main or f.root / "far" / "main"
    main.mkdir(parents=True, exist_ok=True)
    if state == "queued":
        f.run_state["web_queue"]["items"] = [dict(id="q1", image_folder=str(main))]
        f.queued_values["q1"] = values
        return
    f.train_here(paused=state == "paused")
    f.run_state.update(state=state, image_folder=str(main), values=values)


def plan(w):
    return w.plan_caption_edit("current", "add", end="film grain")


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_folder_the_run_also_reads_is_never_changed(ds, kind, state):
    f, w = ds
    change, key = KINDS[kind]
    run_with(f, state, ONE_FOLDER | change | {key: str(f.folder)})
    with pytest.raises(Problem, match="this dataset"):
        plan(w)
    assert not writes(f)


@pytest.mark.parametrize("state", STATES)
def test_every_write_plan_is_refused(ds, state):
    f, w = ds
    values = ONE_FOLDER | dict(FAMILY_REG_ON=True, FAMILY_REG_DIR=str(f.folder))
    run_with(f, state, values)
    for refused in (
        lambda: w.plan_masks("current", kind="person"),
        lambda: w.plan_image_prep("current", "Resize Only"),
        lambda: w.plan_picture_removal("current", [image_id("a.png")]),
        lambda: w.plan_dataset_screen("current", "scan", checks=["duplicates"]),
    ):
        with pytest.raises(Problem, match="this dataset"):
            refused()


@pytest.mark.parametrize("state", STATES)
def test_a_run_that_appears_after_the_preview_stops_the_write(ds, state):
    f, w = ds
    values = ONE_FOLDER | dict(
        FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_DIR=str(f.folder)
    )
    p = plan(w)
    f.on_worker_read = lambda: run_with(f, state, values)
    r = finish(w, p["plan_id"])
    assert r["state"] == "busy" and not writes(f), r


@pytest.mark.parametrize("state", STATES)
def test_a_folder_named_behind_a_switch_that_is_off_is_free(ds, state):
    f, w = ds
    beside = f.root / "beside"
    run_with(f, state, ONE_FOLDER | dict(FAMILY_REG_DIR=str(f.folder)), beside)
    p = plan(w)
    assert "warnings" not in p
    assert finish(w, p["plan_id"])["state"] == "complete"


@pytest.mark.parametrize("state", STATES)
def test_without_settings_only_a_folder_nearby_is_refused(ds, state):
    f, w = ds
    run_with(f, state, {}, f.root / "beside")
    with pytest.raises(Problem, match="does not say"):
        plan(w)
    run_with(f, state, {})
    p = plan(w)
    assert any("does not say" in x for x in p["warnings"])
    private(f, p)
    assert finish(w, p["plan_id"])["state"] == "complete"


def test_a_queued_caption_job_reads_its_own_folder_only(ds):
    f, w = ds
    job = dict(id="c1", kind="captions", image_folder=str(f.root / "beside"))
    f.run_state["web_queue"]["items"] = [job]
    assert "warnings" not in plan(w)
    job["image_folder"] = str(f.folder)
    with pytest.raises(Problem, match="queued on this dataset"):
        plan(w)


@pytest.mark.parametrize("starts", [True, False], ids=["started", "removed"])
def test_a_queue_that_changes_during_the_check_is_busy(ds, monkeypatch, starts):
    """Its entry is gone when its settings are asked for: it may be the run that began now."""
    f, w = ds
    values = ONE_FOLDER | dict(FAMILY_REG_ON=True, FAMILY_REG_DIR=str(f.folder))

    class Leaving(dict):
        def get(self, key, default=None):
            f.run_state["web_queue"]["items"] = []
            if starts:
                run_with(f, "running", values)
            return None

    def leave():
        run_with(f, "queued", values)
        monkeypatch.setattr(f, "queued_values", Leaving())

    p = plan(w)
    f.on_worker_read = leave
    r = finish(w, p["plan_id"])
    assert r["state"] == "busy" and not writes(f), r


def test_a_queued_run_whose_settings_cannot_be_read_refuses(ds):
    """Fizgig still lists it, so it may be about to train on this folder."""
    f, w = ds
    run_with(f, "queued", None)
    with pytest.raises(Problem, match="Try again"):
        plan(w)
    run_with(f, "queued", ONE_FOLDER)
    p = plan(w)
    f.on_worker_read = lambda: run_with(f, "queued", None)
    r = finish(w, p["plan_id"])
    assert r["state"] == "busy" and not writes(f), r


@pytest.mark.parametrize("state", STATES)
def test_a_relative_folder_may_be_this_one(ds, monkeypatch, state):
    """Fizgig resolves it against its own folder, which it does not tell."""
    f, w = ds
    monkeypatch.chdir(f.root / "store")
    values = ONE_FOLDER | dict(FAMILY_REG_ON=True, FAMILY_REG_DIR=f.folder.name)
    run_with(f, state, values)
    with pytest.raises(Problem, match="may read this dataset"):
        plan(w)
    run_with(f, state, values | dict(FAMILY_REG_DIR="sets/other"))
    p = plan(w)
    assert any("does not say" in x for x in p["warnings"])
    assert finish(w, p["plan_id"])["state"] == "complete"


def test_an_old_subject_behind_regularisation_is_free(ds):
    f, w = ds
    values = ONE_FOLDER | dict(
        FAMILY_REG_ON=True,
        FAMILY_REG_DIR=str(f.root / "far" / "reg"),
        FAMILY_MULTICONCEPT=True,
        FAMILY_CONCEPT_DIR=str(f.folder),
    )
    run_with(f, "running", values)
    f.run_state["family"] = "krea2"
    assert "warnings" not in plan(w)
    assert w.inspect_dataset("current")["locked_by_training"] is False
    assert w.get_training_status()["other_datasets_locked"] == []


# -- the rule itself


@pytest.fixture
def places(tmp_path):
    main, inside = tmp_path / "main", tmp_path / "main" / "inside"
    crops = main / "fizgig_detail_crops" / "1mp"
    inside.mkdir(parents=True)
    crops.mkdir(parents=True)
    return main, inside, crops


def test_sub_folders_count_when_the_run_trains_them(places):
    main, inside, crops = places
    assert use_of(inside, str(main), ONE_FOLDER | dict(TRAIN_SUBFOLDERS=True)) == (
        "further"
    )
    assert use_of(inside, str(main), ONE_FOLDER) is None
    unsaid = {k: v for k, v in ONE_FOLDER.items() if k != "TRAIN_SUBFOLDERS"}
    assert use_of(inside, str(main), unsaid) == "possible"
    assert use_of(inside, str(main), {}) == "possible"
    # Detail crops are trained without that switch.
    assert use_of(crops, str(main), ONE_FOLDER) == "further"
    assert use_of(main.parent, str(main), ONE_FOLDER) is None


def test_a_named_folder_counts_when_its_switch_is_not_recorded(places):
    main, inside, _ = places
    values = ONE_FOLDER | dict(FAMILY_REG_DIR=str(inside))
    assert use_of(inside, str(main), values) is None
    del values["FAMILY_REG_ON"]
    assert use_of(inside, str(main), values) == "possible"


def test_a_run_without_a_training_folder_is_not_the_working_directory(tmp_path):
    assert use_of(tmp_path, "", ONE_FOLDER) is None
    assert use_of(".", None, {}) == "unknown"


# -- what the read-only tools say


@pytest.mark.parametrize("state", STATES[:3])
def test_the_read_only_tools_say_it_is_locked(ds, state):
    f, w = ds
    values = ONE_FOLDER | dict(
        FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_DIR=str(f.folder)
    )
    run_with(f, state, values)
    seen = w.inspect_dataset("current")
    assert seen["locked_by_training"] is True
    assert any("refused" in x for x in seen["next_checks"])
    assert w.review_dataset()["locked_by_training"] is True
    status = w.get_training_status()
    here = w.dataset("current")[0]
    assert status["dataset_locked"] not in (None, here)
    assert status["other_datasets_locked"] == [here]
    private(f, status)


def test_the_read_only_tools_say_when_it_cannot_be_told(ds):
    f, w = ds
    run_with(f, "running", {})
    seen = w.inspect_dataset("current")
    assert seen["locked_by_training"] == "unknown"
    assert any("does not say" in x for x in seen["next_checks"])
    assert w.review_dataset()["locked_by_training"] == "unknown"
    assert w.get_training_status()["other_datasets_locked"] is None


def test_a_folder_no_run_reads_is_not_locked(ds):
    f, w = ds
    f.train_elsewhere()
    assert w.inspect_dataset("current")["locked_by_training"] is False
    assert w.review_dataset()["locked_by_training"] is False
    assert w.get_training_status()["other_datasets_locked"] == []


def test_status_does_not_list_part_of_the_folders(ds):
    f, w = ds
    values = dict(FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_DIR="sets/second")
    run_with(f, "running", ONE_FOLDER | values)
    assert w.get_training_status()["other_datasets_locked"] is None
    assert w.inspect_dataset("current")["locked_by_training"] == "unknown"


# -- the mode the run really trains in (families/form.py inputs(), launch.py)

REG = dict(FAMILY_REG_ON=True)
SECOND = dict(FAMILY_MULTICONCEPT=True)


@pytest.mark.parametrize(
    "change, family, uses",
    [
        (SECOND, "krea2", ["subject_2"]),
        (SECOND | REG, "krea2", ["regularisation"]),
        # This family has no such regularisation, so its tick changes nothing there.
        (SECOND | REG, "minimax", ["subject_2", "regularisation"]),
        (SECOND | REG, None, ["subject_2", "regularisation"]),
        (SECOND | dict(FAMILY_KIND="edit"), "klein", ["edit_originals"]),
        (SECOND | dict(FAMILY_KIND="slider"), "krea2", ["slider_other_end"]),
        (SECOND | dict(FAMILY_KIND="finetune") | REG, "krea2", ["subject_2"]),
    ],
)
def test_only_the_folders_of_the_real_mode_are_listed(change, family, uses):
    found, _ = secondary_folders(ONE_FOLDER | change, family)
    assert [use for use, _ in found] == uses


SUBS = dict(TRAIN_SUBFOLDERS=True)


@pytest.mark.parametrize(
    "change, family, use",
    [
        ({}, "krea2", "further"),
        (REG, "krea2", "further"),
        (REG | dict(FAMILY_DOP=True), "krea2", "further"),
        (SECOND, "krea2", None),
        (dict(FAMILY_DOP=True), "krea2", None),
        (dict(FAMILY_MULTI_PERSON=True), "krea2", None),
        (dict(FAMILY_KIND="edit"), "klein", None),
        (dict(FAMILY_KIND="slider"), None, None),
        (dict(FAMILY_KIND="finetune", FAMILY_MULTI_PERSON=True), "krea2", "further"),
        # Not every family has DOP: unlisted ones keep the lock.
        (dict(FAMILY_DOP=True), "acestep15xl", "further"),
        (dict(FAMILY_DOP=True), None, "further"),
    ],
)
def test_sub_folders_count_only_in_a_mode_that_trains_them(places, change, family, use):
    main, inside, _ = places
    values = ONE_FOLDER | SUBS | change
    assert use_of(inside, str(main), values, family) == use


@pytest.mark.parametrize(
    "change, family, use",
    [
        ({}, "krea2", "further"),
        (dict(FAMILY_KIND="finetune"), "krea2", None),
        (dict(FAMILY_KIND="slider"), "krea2", None),
        (dict(FAMILY_MULTI_PERSON=True), "krea2", None),
        ({}, "minimax", None),
    ],
)
def test_detail_crops_count_only_in_a_mode_that_takes_them(places, change, family, use):
    main, _, crops = places
    assert use_of(crops, str(main), ONE_FOLDER | change, family) == use


def test_a_relative_folder_is_compared_by_its_last_parts(tmp_path):
    folder = tmp_path / "sets" / "bob"
    folder.mkdir(parents=True)
    main = str(tmp_path / "far")

    def use(name):
        return use_of(folder, main, ONE_FOLDER | REG | dict(FAMILY_REG_DIR=name))

    assert [use(n) for n in ("bob", "sets/bob", "./x/../bob", "../sets/bob")] == [
        "possible"
    ] * 4
    assert [use(n) for n in ("ob", "other/bob", "..", ".")] == ["unknown"] * 4
    # A relative training folder too, and what lies inside it.
    assert use_of(folder, "sets/bob", ONE_FOLDER) == "possible"
    assert use_of(folder, "sets", ONE_FOLDER | SUBS) == "possible"
    assert use_of(folder, "elsewhere", ONE_FOLDER) == "unknown"


def test_a_relative_folder_follows_the_case_rule_of_the_disk(tmp_path):
    folder = tmp_path / "Bob"
    folder.mkdir()
    ignores_case = (tmp_path / "bob").exists()
    values = ONE_FOLDER | REG | dict(FAMILY_REG_DIR="bob")
    use = use_of(folder, str(tmp_path / "far"), values)
    assert use == ("possible" if ignores_case else "unknown")
