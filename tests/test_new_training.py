"""A folder Fizgig never trained, from its pictures to a started run (synthetic Fizgig only)."""

import json
import os
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest
from new_training_fake import OLD_WORD, make_fresh
from test_lifecycle import finish

from fizgig_mcp import training_places
from fizgig_mcp.client import Problem
from fizgig_mcp.lifecycle_facts import CHECKED
from fizgig_mcp.new_training import FOLDER_KEYS


@pytest.fixture
def lab(tmp_path, monkeypatch):
    return make_fresh(tmp_path.resolve(), monkeypatch)


def ds(w, folder):
    return w.dataset_handle(Path(folder))


def plan(f, w, folder=None, **change):
    args = dict(family="second", name="alice_v1", trigger="newzwx") | change
    return w.plan_new_training(folder=ds(w, folder or f.fresh), **args)


def start_body(f):
    bodies = [b for p, b in f.posts if p == "start"]
    assert len(bodies) == 1
    return bodies[0]


def link(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not make links")


# -- listing


def test_picture_folders_are_listed_without_absolute_paths(lab):
    f, w = lab
    f.pictures("people/bob", 4, captions=False, masks=2)
    f.pictures("people/bob/removed", 1)  # Fizgig's own folder
    f.pictures(".hidden", 1)
    (f.sets / "empty").mkdir()
    found = w.plan_new_training()
    rows = {r["name"]: r for r in found["folders"]}
    assert set(rows) == {"alice", "people/bob"}
    bob = rows["people/bob"]
    assert (bob["pictures"], bob["captions"], bob["masks"]) == (4, 0, 2)
    assert bob["dataset"] == ds(w, f.sets / "people" / "bob")
    assert bob["root"] == "FIZGIG_DATASETS entry 1"
    assert found["models"] == ["test", "second"]
    assert [p["output_root"] for p in found["output_places"]] == ["fizgig"]
    assert str(f.root) not in json.dumps(found) and not f.posts


def test_the_listing_follows_no_link_and_is_bounded(lab, monkeypatch):
    f, w = lab
    outside = f.root / "outside"
    outside.mkdir()
    (outside / "a.png").write_bytes(b"x")
    link(f.sets / "away", outside)
    f.pictures("a/b/c/d/e/f", 1)
    found = w.plan_new_training()
    assert [r["name"] for r in found["folders"]] == ["alice"]
    assert found["links_skipped"] == 1 and found["complete"] is False
    monkeypatch.setattr(training_places, "MAX_LISTED", 1)
    f.pictures("bob", 1)
    found = w.plan_new_training()
    assert len(found["folders"]) == 1 and found["complete"] is False


def test_the_listing_can_show_the_settings_of_a_model(lab):
    _, w = lab
    fields = {x["key"] for x in w.plan_new_training(family="second")["fields"]}
    assert "NETWORK_DIM" in fields and "LORA_OUTPUT_DIR" not in fields


def test_without_a_datasets_setting_nothing_is_offered(lab, monkeypatch):
    f, w = lab
    monkeypatch.setenv("FIZGIG_DATASETS", "[]")
    with pytest.raises(Problem, match="FIZGIG_DATASETS"):
        w.plan_new_training()
    with pytest.raises(Problem, match="FIZGIG_DATASETS"):
        plan(f, w)


# -- the whole way


@pytest.mark.parametrize("commit", CHECKED)
def test_a_new_folder_trains_and_no_form_changes(lab, commit):
    f, w = lab
    f.commit = commit
    before = f.forms
    draft = plan(f, w, changes=dict(NETWORK_DIM=16))
    assert draft["state"] == "ready" and draft["problems"] == []
    assert draft["folder"] == "FIZGIG_DATASETS entry 1 / alice"
    assert draft["output"] == "Fizgig's LoRA output folder / alice_v1"
    assert f.forms == before and not f.sent and not f.writes
    assert not (f.output / "alice_v1").exists()
    review = w.plan_training_start(setup=draft["setup"])
    assert review["folder"] == draft["folder"] and review["output"] == draft["output"]
    assert review["family"] == "second" and review["dataset_pictures"] == 3
    assert not (f.output / "alice_v1").exists()
    r = finish(w, review["plan_id"])
    assert r["state"] == "complete" and r["outcome"] == "started"
    body = start_body(f)
    assert body["family"] == "second" and body["image_folder"] == str(f.fresh)
    assert body["values"]["LORA_OUTPUT_DIR"] == str(f.output / "alice_v1")
    assert body["values"]["LORA_NAME"] == "alice_v1"
    assert body["values"]["NETWORK_DIM"] == "16"
    assert body["values"]["CAPTION_TRIGGER_WORD"] == "newzwx"
    assert f.forms == before and not f.writes
    assert w.run_experiment(review["plan_id"]) == r and f.sent == ["start"]
    for reply in (draft, review, r):
        text = json.dumps(reply)
        assert str(f.root) not in text and "newzwx" not in text


def test_a_setup_needs_the_start_grant(tmp_path, monkeypatch):
    f, w = make_fresh(tmp_path.resolve(), monkeypatch, "settings,captions")
    review = w.plan_training_start(setup=plan(f, w)["setup"])
    assert review["enabled"] is False
    with pytest.raises(Problem, match="train_start"):
        w.run_experiment(review["plan_id"])
    assert not f.sent


def test_a_lost_reply_is_read_back_and_never_sent_again(lab):
    f, w = lab
    f.lost["start"] = "after"
    key = w.plan_training_start(setup=plan(f, w)["setup"])["plan_id"]
    r = finish(w, key)
    assert r["outcome"] == "started" and "lost" in r["note"]
    w.run_experiment(key)
    assert f.sent == ["start"]


def test_a_start_that_never_arrived_is_not_sent_again(lab, monkeypatch):
    f, w = lab
    f.lost["start"] = "before"
    key = w.plan_training_start(setup=plan(f, w)["setup"])["plan_id"]
    assert finish(w, key)["state"] == "unknown"
    w.run_experiment(key)
    assert f.sent == ["start"]


def test_warnings_must_be_accepted_as_before(lab):
    f, w = lab
    f.warnings = ["Learning rate looks high."]
    setup = plan(f, w)["setup"]
    review = w.plan_training_start(setup=setup)
    assert review["state"] == "warnings" and review["plan_id"] is None
    ids = [x["id"] for x in review["warnings_to_accept"]]
    key = w.plan_training_start(accept_warnings=ids, setup=setup)["plan_id"]
    assert finish(w, key)["outcome"] == "started"
    assert start_body(f)["anyway"] is True


def test_the_saved_form_still_starts_without_a_setup(lab):
    f, w = lab
    f.words[f.dataset] = "zwxem"
    review = w.plan_training_start()
    assert not {"setup", "folder", "output", "checks"} & set(review)
    assert finish(w, review["plan_id"])["outcome"] == "started"
    body = start_body(f)
    assert body["family"] == "test" and body["image_folder"] == f.dataset
    assert body["values"]["LORA_OUTPUT_DIR"] == str(f.output)


# -- the base


def test_a_run_of_another_folder_leaves_its_person_behind(lab):
    f, w = lab
    run = w.run_handle(f.record("old_person_v3", image_folder=f.run_folder))
    draft = plan(f, w, family="test", base="run", run=run)
    assert draft["state"] == "ready"
    dropped = {x["key"] for x in draft["dropped"]}
    assert dropped >= {
        "CAPTION_TRIGGER_WORD",
        "SAMPLE_PROMPT",
        "SAMPLE_NEGATIVE",
        "SAMPLE_REFERENCE",
        "CONTEXT_LORA_PATH",
        "FAMILY_CONCEPT_DIR",
        "FAMILY_DOP_CLASS",
        "FAMILY_REG_DIR",
        "RESUME_TRAINING",
        "LORA_OUTPUT_DIR",
        "METADATA_AUTHOR",
    }
    assert OLD_WORD not in json.dumps(draft) and "old" not in json.dumps(
        draft["dropped"]
    )
    assert any("SAMPLE_PROMPT" in c["fix"] for c in draft["checks"])
    finish(w, w.plan_training_start(setup=draft["setup"])["plan_id"])
    values = start_body(f)["values"]
    assert values["NETWORK_DIM"] == "16" and values["LEARNING_RATE"] == "2e-4"
    assert values["MAX_TRAIN_EPOCHS"] == "20"
    text = json.dumps(values).lower()
    for old in (OLD_WORD, "oldsecond", "old_person", "old-", "old person", "woman"):
        assert old not in text, old
    assert not values["FAMILY_REG_ON"] and not values.get("FAMILY_MULTICONCEPT")
    assert not values["RESUME_TRAINING"]


MODE = "Leave the rest of the model alone"


def dop_run(f, w):
    """A past run of an old person that trained with DOP."""
    f.run_values.update(
        FAMILY_REG_ON=False,
        FAMILY_SUBJECTS="1 subject",
        FAMILY_MULTICONCEPT=False,
        FAMILY_CONCEPT_COUNT="",
        FAMILY_SUBJECT_KIND="A person",
        FAMILY_REG_MULT="0.7",
        FAMILY_MP_FACECROPS_FIRST=False,
        TRAIN_SUBFOLDERS=True,
    )
    return w.run_handle(f.record("old_person_v3", image_folder=f.run_folder))


def test_dropped_choices_switches_and_numbers_say_what_they_were(lab):
    f, w = lab
    f.run_values["FAMILY_DOP_CLASS"] = "florist"
    draft = plan(f, w, family="test", base="run", run=dop_run(f, w))
    was = {x["key"]: x["was"] for x in draft["dropped"] if "was" in x}
    assert was == dict(
        FAMILY_PEOPLE_MODE=MODE,
        FAMILY_DOP=True,
        FAMILY_REG_MULT=0.7,
        TRAIN_SUBFOLDERS=True,
    )
    others = {x["key"] for x in draft["dropped"] if "was" not in x}
    assert others >= {"FAMILY_DOP_CLASS", "FAMILY_DOP_TRIGGER", "SAMPLE_PROMPT"}
    assert "florist" not in json.dumps(draft)


def dop_hints(reply):
    return [c for c in reply["checks"] if "FAMILY_DOP_CLASS" in c["fix"]]


@pytest.mark.parametrize("saved", [False, True], ids=["given word", "saved word"])
def test_a_run_with_dop_gives_its_recipe_to_the_new_person(lab, saved):
    f, w = lab
    if saved:
        f.words[str(f.fresh)] = "newzwx"
    base = dict(family="test", base="run", run=dop_run(f, w))
    base["trigger"] = None if saved else "newzwx"
    (hint,) = dop_hints(plan(f, w, **base))
    assert MODE in hint["fix"] and "FAMILY_PEOPLE_MODE" in hint["fix"]
    changes = dict(FAMILY_PEOPLE_MODE=MODE, FAMILY_DOP_CLASS="woman")
    draft = plan(f, w, **base, changes=changes)
    assert draft["state"] == "ready" and not dop_hints(draft)
    assert draft["will_run"]["dop"] and draft["will_run"]["dop_class"] == "a woman"
    assert not [x for x in draft["warnings"] if "hidden trigger" in x]
    review = w.plan_training_start(setup=draft["setup"])
    assert review["plan_id"] and review["will_run"]["dop"]
    assert "newzwx" not in json.dumps([draft, review])
    assert finish(w, review["plan_id"])["outcome"] == "started"
    values = start_body(f)["values"]
    assert values["FAMILY_PEOPLE_MODE"] == MODE and values["FAMILY_DOP"] is True
    assert values["FAMILY_DOP_CLASS"] == "woman"
    assert values["CAPTION_TRIGGER_WORD"] == values["FAMILY_DOP_TRIGGER"] == "newzwx"
    text = json.dumps(values).lower()
    assert OLD_WORD not in text and "old_person" not in text and "old-" not in text


def test_dop_without_a_known_word_asks_for_it(lab):
    f, w = lab
    changes = dict(FAMILY_PEOPLE_MODE=MODE, FAMILY_DOP_CLASS="woman")
    (found,) = plan(f, w, trigger=None, changes=changes)["checks"]
    assert "guess" in found["text"] and "trigger" in found["fix"]


def test_a_typed_dop_word_is_kept(lab):
    f, w = lab
    changes = dict(
        FAMILY_PEOPLE_MODE=MODE, FAMILY_DOP_CLASS="woman", FAMILY_DOP_TRIGGER="newzwx x"
    )
    values = w.store.get("setup", plan(f, w, changes=changes)["setup"])["values"]
    assert values["FAMILY_DOP_TRIGGER"] == "newzwx x"


def test_dop_that_regularisation_switched_off_is_not_offered(lab):
    f, w = lab
    run = w.run_handle(f.record(image_folder=f.run_folder))
    assert not dop_hints(plan(f, w, family="test", base="run", run=run))


def test_every_key_upstream_clears_for_a_new_folder_is_dropped():
    """form.py FOLDER_KEYS at bf6ccddc, which holds those of 56dfb585."""
    assert len(FOLDER_KEYS) == 32
    assert {"FAMILY_SUBJECT_FIX", "FAMILY_REG_DIR", "FAMILY_FT_REG_DIR"} <= FOLDER_KEYS


def test_a_run_of_another_model_is_refused(lab):
    f, w = lab
    run = w.run_handle(f.record())
    with pytest.raises(Problem, match="another model"):
        plan(f, w, base="run", run=run)


def test_a_preset_brings_its_settings_but_no_name(lab):
    f, w = lab
    f.upstream_presets["Mine"] = dict(
        LEARNING_RATE=0.001, LORA_NAME="other", FAMILY_REG_DIR="/old/reg"
    )
    draft = plan(f, w, base="preset", preset="Mine")
    assert {x["key"] for x in draft["dropped"]} == {"LORA_NAME", "FAMILY_REG_DIR"}
    values = w.store.get("setup", draft["setup"])["values"]
    assert values["LEARNING_RATE"] == 0.001 and values["LORA_NAME"] == "alice_v1"
    assert not values["FAMILY_REG_DIR"]
    with pytest.raises(Problem, match="preset"):
        plan(f, w, base="preset", preset="Unknown")


@pytest.mark.parametrize(
    "change",
    [
        dict(base="run"),
        dict(base="preset"),
        dict(preset="Fast"),
        dict(family=None),
        dict(name=None),
        dict(changes=dict(LORA_NAME="x")),
        dict(changes=dict(LORA_OUTPUT_DIR="/tmp/x")),
        dict(changes=dict(NOT_A_SETTING=1)),
        dict(changes=dict(FAMILY_SUBJECTS="2 subjects")),
        dict(changes=dict(FAMILY_REG_ON=True)),
        dict(trigger="two\nlines"),
    ],
    ids=str,
)
def test_requests_that_cannot_work_are_refused(lab, change):
    f, w = lab
    with pytest.raises(Problem):
        plan(f, w, **change)
    assert not f.sent


def test_a_blocked_setting_withholds_the_setup(lab):
    f, w = lab
    mode = dict(FAMILY_PEOPLE_MODE="Leave the rest of the model alone")
    draft = plan(f, w, changes=mode)
    assert draft["state"] == "blocked" and draft["setup"] is None
    assert "FAMILY_DOP_CLASS" in draft["blocked"][0]
    assert plan(f, w, changes=mode | dict(FAMILY_DOP_CLASS="woman"))["setup"]


# -- what the folder still needs


def fixes(reply):
    return " ".join(c["fix"] for c in reply["checks"])


def test_missing_captions_name_the_tool_that_writes_them(lab):
    f, w = lab
    draft = plan(f, w, f.pictures("bare", captions=False))
    assert draft["state"] == "problems" and draft["setup"] is None
    assert "plan_recaption" in fixes(draft) and "p0" not in json.dumps(draft)


def test_captions_without_the_trigger_word_are_counted(lab):
    f, w = lab
    (f.fresh / "p1.txt").write_text("a person", encoding="utf-8")
    draft = plan(f, w)
    assert draft["setup"] and "plan_caption_edit" in fixes(draft)
    assert any(c["text"].startswith("1 of 3") for c in draft["checks"])
    # The start plan says so again, from the files as they are then.
    assert "plan_caption_edit" in fixes(w.plan_training_start(setup=draft["setup"]))


def test_an_unknown_trigger_word_is_asked_for(lab):
    f, w = lab
    assert "trigger" in fixes(plan(f, w, trigger=None))
    f.words[str(f.fresh)] = "newzwx,"
    draft = plan(f, w, trigger=None)
    assert draft["checks"] == []
    values = w.store.get("setup", draft["setup"])["values"]
    assert values["CAPTION_TRIGGER_WORD"] == "newzwx"
    with pytest.raises(Problem, match="Captions tab"):
        plan(f, w, trigger="another")


@pytest.mark.parametrize("masks, said", [(0, "plan_masks"), (1, "plan_masks"), (3, "")])
def test_masked_training_needs_masks(lab, masks, said):
    f, w = lab
    folder = f.pictures("masked", word="newzwx", masks=masks)
    text = fixes(plan(f, w, folder, changes=dict(MASKED_TRAINING=True)))
    assert said in text and (said or not text)


def test_masks_that_would_not_be_used_are_mentioned(lab):
    f, w = lab
    folder = f.pictures("masked", word="newzwx", masks=2)
    assert "MASKED_TRAINING" in fixes(plan(f, w, folder))


def test_a_missing_model_file_refuses_and_downloads_nothing(lab):
    f, w = lab
    setup = plan(f, w)["setup"]
    key = w.plan_training_start(setup=setup)["plan_id"]
    os.unlink(f.model)
    draft = plan(f, w)
    assert draft["setup"] is None and "does not exist" in draft["problems"][0]
    assert str(f.root) not in json.dumps(draft)
    with pytest.raises(Problem, match="would not start"):
        w.plan_training_start(setup=setup)
    with pytest.raises(Problem):
        w.run_experiment(key)
    assert not f.sent


def test_detail_crops_leave_no_setup_and_no_dry_run(lab):
    f, w = lab
    (f.fresh / "fizgig_detail_crops.json").write_text('{"on": true}', encoding="utf-8")
    draft = plan(f, w)
    assert draft["setup"] is None and "Detail crops" in draft["problems"][0]
    assert f.plans == 0


# -- changes after the review


@pytest.mark.parametrize(
    "edit",
    [
        lambda f, w: (f.fresh / "p0.txt").write_text("other", encoding="utf-8"),
        lambda f, w: (f.fresh / "new.png").write_bytes(b"new"),
        lambda f, w: f.words.update({str(f.fresh): "another"}),
        lambda f, w: f.other_schema["sections"][1]["rows"][1].update(hint="new"),
        lambda f, w: (f.output / "alice_v1").mkdir(),
        lambda f, w: (f.output / "ALICE_v1").mkdir(),
        lambda f, w: f.prefs.update(output_default=str(f.root)),
        lambda f, w: setattr(f, "commit", None) or setattr(w, "checked", None),
        lambda f, w: f.record(output_dir=str(f.output / "alice_v1")),
        lambda f, w: shutil.rmtree(f.fresh),
        lambda f, w: os.environ.update(FIZGIG_DATASETS="[]"),
    ],
    ids="caption picture trigger schema taken case preferences version run gone root".split(),
)
def test_any_change_after_the_review_refuses(lab, edit):
    f, w = lab
    key = w.plan_training_start(setup=plan(f, w)["setup"])["plan_id"]
    edit(f, w)
    with pytest.raises(Problem):
        w.run_experiment(key)
    assert not f.sent


def test_an_edited_setup_refuses(lab):
    f, w = lab
    setup = plan(f, w)["setup"]
    key = w.plan_training_start(setup=setup)["plan_id"]
    record = w.store.get("setup", setup)
    record["values"]["MAX_TRAIN_EPOCHS"] = "999"
    w.store.put(setup, record)
    for act in (
        lambda: w.plan_training_start(setup=setup),
        lambda: w.run_experiment(key),
    ):
        with pytest.raises(Problem, match="setup was changed"):
            act()
    assert not f.sent


def test_an_output_folder_taken_at_the_last_moment_stops_the_request(lab):
    f, w = lab
    key = w.plan_training_start(setup=plan(f, w)["setup"])["plan_id"]
    real, taken = w.ready, f.output / "alice_v1"

    def ready(*args):
        draft = real(*args)
        taken.mkdir()
        return draft

    w.ready = ready
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


def test_the_same_setup_never_starts_twice(lab):
    f, w = lab
    setup = plan(f, w)["setup"]
    finish(w, w.plan_training_start(setup=setup)["plan_id"])
    f.finish_run()
    with pytest.raises(Problem, match="already"):
        w.plan_training_start(setup=setup)


def test_a_launch_that_would_write_elsewhere_refuses(lab):
    f, w = lab
    setup = plan(f, w)["setup"]
    f.flags = ["--output_dir", str(f.root)]
    with pytest.raises(Problem, match="output folder"):
        w.plan_training_start(setup=setup)


# -- places


def test_a_folder_outside_the_roots_refuses(lab):
    f, w = lab
    for folder in (f.dataset, f.sets / "alice" / ".." / ".." / "dataset"):
        with pytest.raises(Problem):
            plan(f, w, folder)


def test_a_linked_training_folder_refuses(lab):
    f, w = lab
    link(f.sets / "away", f.dataset)
    with pytest.raises(Problem, match="link"):
        plan(f, w, f.sets / "away")


@pytest.mark.parametrize(
    "name",
    ["../x", "a/b", "a\\b", "/abs", "C:x", "..", ".x", "x.", "x ", "", "CON", "nul.x"]
    + ["a\nb", "x" * 81, "COM1", "com\u00b9", "LPT\u00b2.x", "COM\u00b3"],
)
def test_only_plain_names_become_folders(lab, name):
    f, w = lab
    with pytest.raises(Problem):
        plan(f, w, name=name)
    with pytest.raises(Problem):
        plan(f, w, output_name=name)


def test_a_taken_output_name_refuses_whatever_its_case(lab):
    f, w = lab
    (f.output / "Alice_V1").mkdir()
    with pytest.raises(Problem, match="already"):
        plan(f, w)
    os.rmdir(f.output / "Alice_V1")
    (f.output / "alice_v1").mkdir()  # empty, but not new
    with pytest.raises(Problem, match="already"):
        plan(f, w)


def test_a_link_in_place_of_the_output_refuses(lab):
    f, w = lab
    (f.root / "elsewhere").mkdir()
    link(f.output / "alice_v1", f.root / "elsewhere")
    with pytest.raises(Problem, match="link"):
        plan(f, w)


def test_a_folder_an_earlier_run_wrote_to_refuses(lab):
    f, w = lab
    f.record(output_dir=str(f.output / "ALICE_v1"))
    with pytest.raises(Problem, match="earlier run"):
        plan(f, w)
    # The same name in another Unicode form, as macOS may report it.
    f.record(output_dir=str(f.output / "Zoe\u0308"))
    with pytest.raises(Problem, match="earlier run"):
        plan(f, w, name="ZO\u00cb")


def test_configured_outputs_are_chosen_by_position(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    (root / "loras").mkdir()
    f, w = make_fresh(root, monkeypatch, outputs=[root / "loras"])
    places = w.plan_new_training()["output_places"]
    assert [p["output_root"] for p in places] == ["fizgig", "outputs-1"]
    draft = plan(f, w, output_root="outputs-1", output_name="alice first")
    assert draft["output"] == "FIZGIG_OUTPUTS entry 1 / alice first"
    finish(w, w.plan_training_start(setup=draft["setup"])["plan_id"])
    out = start_body(f)["values"]["LORA_OUTPUT_DIR"]
    assert out == str(root / "loras" / "alice first")
    with pytest.raises(Problem, match="output_root"):
        plan(f, w, output_root="outputs-2")


@pytest.mark.parametrize("where", ["own", "earlier", "pictures"])
def test_an_output_inside_a_training_folder_refuses(tmp_path, monkeypatch, where):
    root = tmp_path.resolve()
    folder = root / "sets" / ("alice" if where == "own" else "bob") / "out"
    f, w = make_fresh(root, monkeypatch, outputs=[folder])
    if where == "pictures":
        f.pictures("bob", 1)
    folder.mkdir(parents=True)
    if where == "earlier":
        f.record(image_folder=str(folder.parent))
    with pytest.raises(Problem, match="inside a"):
        plan(f, w, output_root="outputs-1")


def test_windows_paths_are_named_relative_to_their_root():
    root = PureWindowsPath("C:/Training/Sets")
    name = training_places.relative_name
    assert name(PureWindowsPath(r"c:\training\sets\People\Alice"), root) == (
        "People/Alice"
    )
    assert name(PureWindowsPath(r"C:\Training\Sets2\Alice"), root) is None
    assert name(PureWindowsPath(r"D:\Training\Sets\Alice"), root) is None
    assert name(root, root) == "."
    assert name(PurePosixPath("/sets/a"), PurePosixPath("/sets")) == "a"


# -- found by the review of round 2


def odd_folder(path):
    """A folder whose name ends in a space, which Windows cannot hold."""
    path.mkdir()
    if path.name not in os.listdir(path.parent):
        pytest.skip("this system drops the trailing space")
    return path


def asked_fizgig(f):
    return [p for p, _ in f.posts if p in ("plan", "form/state", "start")]


def test_a_folder_that_fizgig_would_read_as_its_sibling_refuses(lab):
    f, w = lab
    odd = odd_folder(f.sets / "bob ")
    (odd / "a.png").write_bytes(b"x")
    link(f.sets / "bob", f.dataset)
    with pytest.raises(Problem, match="space"):
        plan(f, w, odd)
    assert not asked_fizgig(f)
    found = w.plan_new_training()
    assert [r["name"] for r in found["folders"]] == ["alice"]
    assert found["unusable_names"] == 1


def test_a_setup_on_such_a_folder_refuses_before_any_dry_run(lab):
    f, w = lab
    record = w.store.get("setup", plan(f, w)["setup"])
    odd = odd_folder(f.sets / "bob ")
    setup = w.store.handle("setup", record | dict(folder=str(odd)))
    f.posts.clear()
    with pytest.raises(Problem, match="space"):
        w.plan_training_start(setup=setup)
    assert not asked_fizgig(f)


def test_an_output_root_with_an_outer_space_refuses(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    f, w = make_fresh(root, monkeypatch, outputs=[odd_folder(root / "loras ")])
    with pytest.raises(Problem, match="space"):
        plan(f, w, output_root="outputs-1")
    assert not asked_fizgig(f)


LOOK = "FAMILY_PREVIEW_LOOK"


def with_look(f):
    """MOSS-Image: the preview look is on by default, and a start fetches a missing file."""
    rows = [r for s in f.other_schema["sections"] for r in s["rows"]]
    next(r for r in rows if r["key"] == LOOK)["default"] = True


def started(f, w, draft):
    review = w.plan_training_start(setup=draft["setup"])
    assert "download" not in " ".join(review["effects"]).lower()
    assert finish(w, review["plan_id"])["outcome"] == "started"
    return start_body(f)["values"]


@pytest.mark.parametrize("named", [True, False])
def test_a_missing_preview_look_is_turned_off_not_downloaded(lab, named):
    f, w = lab
    with_look(f)
    f.look_named = named
    draft = plan(f, w)
    assert [x["key"] for x in draft["settings"]["linked"]] == [LOOK]
    (said,) = draft["checks"]
    assert "look" in said["text"] and ("Samples tab" in said["fix"]) is named
    assert ("not here" in said["text"]) is named
    assert started(f, w, draft)[LOOK] is False and not f.downloads


def test_the_look_note_does_not_undo_a_requested_preview_model(lab):
    f, w = lab
    with_look(f)
    f.look_named = False
    draft = plan(f, w, changes=dict(SAMPLE_CHECKPOINT=True))
    (said,) = draft["checks"]
    assert (
        "do not use the preview look" in said["text"] and "turned off" in said["text"]
    )
    assert said["fix"] == ""
    changes = {LOOK: True, "SAMPLE_CHECKPOINT": True}
    (problem,) = plan(f, w, changes=changes)["problems"]
    assert "SAMPLE_CHECKPOINT" not in problem and f"Leave {LOOK} out." in problem
    (said,) = plan(f, w, changes=dict(SAMPLE_CHECKPOINT=False))["checks"]
    assert "SAMPLE_CHECKPOINT to false" in said["fix"]
    values = started(f, w, draft)
    assert values[LOOK] is False and values["SAMPLE_CHECKPOINT"] is True


def test_a_preview_look_that_was_asked_for_must_be_there(lab):
    f, w = lab
    with_look(f)
    draft = plan(f, w, changes={LOOK: True})
    assert draft["setup"] is None and "Samples tab" in draft["problems"][0]
    f.look_named = False
    draft = plan(f, w, changes={LOOK: True})
    assert draft["setup"] is None and "leave it out" in draft["problems"][0]
    assert "download" not in draft["problems"][0]
    assert plan(f, w, changes={LOOK: False})["checks"] == []


def test_a_preview_look_that_is_there_is_used_and_bound(lab):
    f, w = lab
    with_look(f)
    Path(f.look).write_bytes(b"look")
    draft = plan(f, w)
    assert draft["checks"] == []
    key = w.plan_training_start(setup=draft["setup"])["plan_id"]
    Path(f.look).write_bytes(b"another look")
    with pytest.raises(Problem):
        w.run_experiment(key)
    assert started(f, w, draft)[LOOK] is True and not f.downloads


@pytest.mark.parametrize("when", ["before the start plan", "at the last moment"])
def test_a_preview_look_that_goes_missing_stops_the_start(lab, when):
    f, w = lab
    with_look(f)
    Path(f.look).write_bytes(b"look")
    setup = plan(f, w)["setup"]
    if when == "before the start plan":
        os.unlink(f.look)
        with pytest.raises(Problem, match="look"):
            w.plan_training_start(setup=setup)
        assert not f.sent
        return
    key, real = w.plan_training_start(setup=setup)["plan_id"], w.ready

    def ready(*args):
        draft = real(*args)
        os.unlink(f.look)
        return draft

    w.ready = ready
    r = finish(w, key)
    assert r["state"] == "failed" and "Nothing was sent" in r["detail"]
    assert not f.sent


def inherited(f, w, **values):
    """(dropped keys, values) of a setup made from a run with these settings."""
    f.run_values.update(values)
    run = w.run_handle(f.record("old_person_v3", image_folder=f.run_folder))
    draft = plan(f, w, family="test", base="run", run=run)
    kept = w.store.get("setup", draft["setup"])["values"]
    return {x["key"] for x in draft["dropped"]}, kept


def test_free_text_of_a_run_is_never_inherited(lab):
    f, w = lab
    dropped, kept = inherited(
        f,
        w,
        METADATA_AUTHOR="Someone Else",
        METADATA_TITLE="2019",
        OPTIMIZER_ARGS="weight_decay=0.02",
        MAX_TRAIN_EPOCHS="someone",
        FAMILY_PRECISION="Someone's own precision",
        SAVE_UNTIL_EPOCH="15",
    )
    assert dropped >= {
        "METADATA_AUTHOR",
        "METADATA_TITLE",
        "MAX_TRAIN_EPOCHS",
        "FAMILY_PRECISION",
    }
    assert "omeone" not in json.dumps(kept) and not kept["METADATA_TITLE"]
    assert kept["OPTIMIZER_ARGS"] == "weight_decay=0.02"
    assert kept["SAVE_UNTIL_EPOCH"] == "15"


@pytest.mark.parametrize(
    "blocks, stays",
    [
        ({"double.0": True, "single-3": False}, True),
        ({"double.0": "Someone Else"}, False),
        ({"/home/x": True}, False),
        (["Someone Else"], False),
    ],
)
def test_chosen_blocks_stay_only_as_names_and_switches(lab, blocks, stays):
    f, w = lab
    dropped, kept = inherited(f, w, TRAINING_BLOCKS=blocks)
    assert kept["TRAINING_BLOCKS"] == (blocks if stays else {})
    assert ("TRAINING_BLOCKS" in dropped) is not stays


@pytest.mark.parametrize(
    "args, word, stays",
    [
        ("state=/home/x/a", "zwx", False),
        ("state=C:x", "zwx", False),
        ("state=..\\x", "zwx", False),
        ("betas=(0.9,0.99)", "zwx", True),
        ("tag=ab", "ab", False),
        ("stable=True", "ab", True),
        ("decay=1234", "1234", False),
        ("decay=12345", "1234", True),
        ("made by someone", "zwx", False),
    ],
)
def test_optimizer_arguments_stay_unless_they_tell(lab, args, word, stays):
    f, w = lab
    dropped, kept = inherited(f, w, OPTIMIZER_ARGS=args, CAPTION_TRIGGER_WORD=word)
    assert kept["OPTIMIZER_ARGS"] == (args if stays else "")
    assert ("OPTIMIZER_ARGS" in dropped) is not stays


@pytest.mark.parametrize("word", [",", " ", ",newzwx", "newzwx, ", "Trigger_Word"])
def test_a_saved_word_that_fizgig_would_read_otherwise_refuses(lab, word):
    f, w = lab
    setup = plan(f, w)["setup"]
    f.words[str(f.fresh)] = word
    for given in (None, "newzwx"):
        with pytest.raises(Problem, match="Captions tab"):
            plan(f, w, trigger=given)
    with pytest.raises(Problem, match="Captions tab"):
        w.plan_training_start(setup=setup)


def test_the_placeholder_is_no_trigger_word(lab):
    f, w = lab
    with pytest.raises(Problem, match="placeholder"):
        plan(f, w, trigger="TRIGGER_word")
