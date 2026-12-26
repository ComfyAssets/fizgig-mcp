"""review_dataset: ranked pictures to look at, on a synthetic Fizgig. Nothing is ever changed."""

import json
import os
import time

import pytest
import test_run_compare
from dataset_fake import ONE_FOLDER, make_lab, private, writes

from fizgig_mcp import review_candidates
from fizgig_mcp.client import Problem
from fizgig_mcp.dataset_drift import dataset_drift
from fizgig_mcp.datasets import image_id
from fizgig_mcp.server import TOOLS, WRITES

tour = test_run_compare.tour
scoring = test_run_compare.scoring
subjects = test_run_compare.subjects
two = test_run_compare.two

IMG = {s: image_id(f"{s}.png") for s in "abcdef"}


@pytest.fixture
def ds(tmp_path, monkeypatch):
    """Five tidy pictures; a has a stuck loss, b a suspect one, c an easy one."""
    f, w = make_lab(tmp_path, monkeypatch)
    for stem in "ef":
        (f.folder / f"{stem}.txt").write_text(f"zwxem, photo {stem}", encoding="utf-8")
        (f.folder / f"{stem}-masklabel.png").write_bytes(b"mask")
    for stem in "abcd":
        (f.folder / f"{stem}.txt").write_text(f"zwxem, photo {stem}", encoding="utf-8")
    old = time.time() - 9000
    for p in f.folder.iterdir():
        os.utime(p, (old, old))
    os.utime(f.folder, (old, old))
    f.times = dict(
        started_at=time.time() - 7200,
        ended_at=time.time() - 3600,
        values=dict(
            CAPTION_TRIGGER_WORD="zwxem",
            DATASET_CAPTION_EXT=".txt",
            KREA2_LOSS_WATCH=True,
            MASKED_TRAINING=True,
        ),
    )
    f.trigger = "zwxem"
    return f, w


def rows(out):
    return {c["image"]: c for c in out["candidates"]}


def finding(out, stem, signal):
    return next(
        x for x in rows(out)[IMG[stem]]["findings"] if x["signal"] == signal
    )  # fmt: skip


def every_plan(out):
    for c in out["candidates"]:
        for x in c["findings"]:
            if x["proposal"]["plan"]:
                yield x


def test_high_loss_alone_is_only_something_to_look_at(ds):
    f, w = ds
    out = w.review_dataset()
    x = finding(out, "a", "loss_high_all_through")
    assert x["proposal"]["action"] == "look_at"
    assert "removal" not in json.dumps(x["proposal"])
    assert x["evidence"] == dict(count=8, unit="training samples")
    assert x["against"] and out["candidates"][0]["image"] == IMG["a"]
    assert IMG["c"] not in rows(out)
    assert not writes(f)
    private(f, out)
    assert "zwxem" not in json.dumps(out)


def test_ranking_puts_more_and_stronger_evidence_first(ds):
    f, w = ds
    (f.folder / "d.txt").write_text("", encoding="utf-8")
    (f.folder / "d-masklabel.png").unlink()
    out = w.review_dataset()
    assert [c["rank"] for c in out["candidates"]] == [1, 2, 3]
    assert [c["image"] for c in out["candidates"]] == [IMG["d"], IMG["a"], IMG["b"]]
    first = w.review_dataset(limit=1)
    assert first["next_cursor"] == 1 and first["total"] == 3
    assert w.review_dataset(limit=1, cursor=1)["candidates"][0]["rank"] == 2


def test_ids_are_stable_and_differ_per_picture_and_signal(ds):
    _, w = ds
    ids = [
        [x["finding_id"] for c in w.review_dataset()["candidates"] for x in c["findings"]]
        for _ in range(2)
    ]  # fmt: skip
    assert ids[0] == ids[1] and len(set(ids[0])) == len(ids[0])


# -- unknown is never good


def test_an_unrecorded_loss_is_unknown(ds):
    f, w = ds
    f.image_loss = False
    f.times["values"]["KREA2_LOSS_WATCH"] = False
    out = w.review_dataset()
    loss = out["coverage"]["loss"]
    assert loss["state"] == "unknown" and "off" in loss["why"]
    (f.folder / "a.txt").unlink()
    row = rows(w.review_dataset())[IMG["a"]]
    assert "loss" in row["missing"] and "loss" not in row["clean"]


def test_a_family_without_per_picture_loss_says_so(ds, monkeypatch):
    f, w = ds
    f.image_loss = False
    real = w.api

    def api(route, *args, **kw):
        if route == "schema":
            return dict(families=[dict(key="test", loss_watch=False)])
        return real(route, *args, **kw)

    monkeypatch.setattr(w, "api", api)
    assert "model family" in w.review_dataset()["coverage"]["loss"]["why"]


@pytest.mark.parametrize("cause", ["another run", "old log"])
def test_a_log_that_cannot_be_tied_to_the_run_says_nothing(ds, cause):
    """Neither accused nor cleared: the verdicts may be another run's."""
    f, w = ds
    if cause == "another run":
        later = f.times["started_at"] + 60
        f.more_runs = [
            f.run_record() | dict(id="run02", lora="next", image_folder="/elsewhere", started_at=later)
        ]  # fmt: skip
    else:
        os.utime(f.logs["picture"], (f.times["started_at"] - 30,) * 2)
    out = w.review_dataset(dataset=w.list_runs()["runs"][-1]["run"])
    loss = out["coverage"]["loss"]
    assert loss["state"] == "unknown" and "cannot be tied" in loss["why"]
    assert not out["candidates"]
    assert out["dataset_drift"]["pictures_gone"] is None
    assert out["dataset_drift"]["status"] == "unchanged"


def test_an_earlier_run_in_the_folder_does_not_hide_the_newest(ds):
    f, w = ds
    early = f.times["started_at"] - 5000
    f.more_runs = [
        f.run_record() | dict(id="run00", image_loss=False, started_at=early, ended_at=early + 60)
    ]  # fmt: skip
    assert finding(w.review_dataset(), "a", "loss_high_all_through")


def test_a_log_owned_by_another_run_is_unknown(ds):
    f, w = ds
    f.image_loss = False
    f.more_runs = [f.run_record() | dict(id="run02", image_folder="/elsewhere")]
    why = w.review_dataset()["coverage"]["loss"]["why"]
    assert "another run" in why


def test_no_run_on_the_folder_is_unknown(ds):
    f, w = ds
    other = f.root / "fresh"
    other.mkdir()
    (other / "x.png").write_bytes(b"x")
    handle = w.dataset_handle(other)
    out = w.review_dataset(dataset=handle)
    assert out["run"] is None and out["coverage"]["loss"]["state"] == "unknown"
    assert out["dataset_drift"]["status"] == "unknown"


def test_a_same_named_picture_elsewhere_does_not_lend_its_loss(ds, monkeypatch):
    f, w = ds
    real = w.api

    def api(route, *args, **kw):
        data = real(route, *args, **kw)
        if route == "runs/image_loss":
            data["images"][0].update(key="s2:a", path=str(f.root / "two" / "a.png"))
        return data

    monkeypatch.setattr(w, "api", api)
    out = w.review_dataset()
    assert IMG["a"] not in rows(out)
    assert out["coverage"]["loss"]["elsewhere"] == 1


# -- the other signals


def scan(f, w):
    f.do_look_scan(dict(folder=str(f.folder), baselines=[str(f.folder / f"{s}.png") for s in "abc"]))  # fmt: skip
    f.do_dupes_scan(dict(folder=str(f.folder)))


def test_scans_join_their_pictures(ds):
    f, w = ds
    before = w.review_dataset()["coverage"]
    assert before["look"]["state"] == before["duplicates"]["state"] == "unknown"
    scan(f, w)
    out = w.review_dataset()
    look = finding(out, "f", "look_outlier")
    assert look["proposal"]["action"] == "look_at"
    assert look["proposal"]["plan"]["tool"] == "plan_picture_removal"
    near = finding(out, "c", "near_duplicate")
    assert near["about"]["others"] == [IMG["a"]]
    assert near["proposal"]["action"] == "look_at"
    assert "duplicates" in rows(out)[IMG["b"]]["clean"]


def test_only_the_extra_identical_copies_are_proposed_to_leave_out(ds):
    f, w = ds
    scan(f, w)
    (f.folder / "c.png").write_bytes((f.folder / "a.png").read_bytes())
    out = w.review_dataset()
    (one,) = [
        c["image"]
        for c in out["candidates"]
        for x in c["findings"]
        if x["proposal"]["action"] == "leave_out"
    ]
    assert one == IMG["c"]
    (f.folder / "a.txt").write_text("", encoding="utf-8")
    kept = w.review_dataset()
    assert finding(kept, "a", "identical_picture")["proposal"]["action"] == "leave_out"
    assert finding(kept, "c", "identical_picture")["proposal"]["action"] == "none"


def test_a_scans_identical_mark_is_checked_against_todays_files(ds):
    """c was a copy of a when Fizgig scanned; it has been replaced since."""
    f, w = ds
    scan(f, w)
    f.dupes[os.path.realpath(f.folder)]["groups"][0].update(identical=True, distance=0)
    x = finding(w.review_dataset(), "c", "near_duplicate")
    assert x["proposal"]["action"] == "look_at"


def test_a_namesake_in_a_sub_folder_is_not_this_folders_picture(ds):
    f, w = ds
    scan(f, w)
    (f.folder / "sub").mkdir()
    (f.folder / "sub" / "c.png").write_bytes((f.folder / "a.png").read_bytes())
    group = f.dupes[os.path.realpath(f.folder)]["groups"][0]
    group["items"][1]["path"] = os.path.realpath(f.folder / "sub" / "c.png")
    group["identical"] = True
    out = w.review_dataset()
    assert not [x for x in every_plan(out) if x["signal"] == "identical_picture"]
    assert IMG["c"] not in rows(out)
    # One of the counted pictures was the namesake, so one of this folder's was not scanned.
    assert out["coverage"]["duplicates"]["complete"] is False
    assert "duplicates" in rows(out)[IMG["b"]]["missing"]


@pytest.mark.parametrize(
    "change",
    [dict(scanned=5), dict(total=5, scanned=5), dict(truncated=True),
     dict(failures=["secret.png: broken"]), dict(total=None)],
)  # fmt: skip
def test_an_incomplete_duplicate_scan_clears_nothing(ds, change):
    f, w = ds
    scan(f, w)
    f.dupes[os.path.realpath(f.folder)].update(change)
    out = w.review_dataset()
    row = rows(out)[IMG["b"]]
    assert "duplicates" in row["missing"] and "duplicates" not in row["clean"]
    assert finding(out, "c", "near_duplicate")
    assert out["coverage"]["duplicates"]["complete"] is False
    assert "secret" not in json.dumps(out)


def test_undo_fits_what_the_plan_will_do(ds):
    f, w = ds
    (f.folder / "d.txt").unlink()
    (f.folder / "c.txt").write_text("a photo", encoding="utf-8")
    out = w.review_dataset()
    new = finding(out, "d", "caption_missing")["proposal"]["plan"]["undo"]
    old = finding(out, "c", "trigger_missing")["proposal"]["plan"]["undo"]
    assert "new caption file" in new and "backup" not in new
    assert "backups/" in old and "by hand" in old


def test_a_picture_newer_than_its_look_score_is_unknown(ds):
    f, w = ds
    scan(f, w)
    later = time.time() + 60
    os.utime(f.folder / "f.png", (later, later))
    row = rows(w.review_dataset()).get(IMG["f"])
    assert not row or "look_outlier" not in [x["signal"] for x in row["findings"]]


def test_captions_without_the_trigger_or_any_text(ds):
    f, w = ds
    (f.folder / "c.txt").write_text("a photo", encoding="utf-8")
    (f.folder / "d.txt").unlink()
    (f.folder / "e.txt").write_bytes(b"\xff\xfe\x00")
    out = w.review_dataset()
    assert (
        finding(out, "c", "trigger_missing")["proposal"]["action"] == "change_caption"
    )
    assert (
        finding(out, "d", "caption_missing")["proposal"]["action"] == "change_caption"
    )
    assert finding(out, "e", "caption_not_utf8")["proposal"]["action"] == "look_at"
    private(f, out)


def test_an_unknown_trigger_is_not_a_clean_caption(ds):
    f, w = ds
    f.times["values"].pop("CAPTION_TRIGGER_WORD")
    f.trigger = ""
    (f.folder / "c.txt").write_text("a photo", encoding="utf-8")
    out = w.review_dataset()
    assert out["coverage"]["trigger"]["state"] == "unknown"
    assert IMG["c"] not in rows(out)


def test_missing_masks_count_only_for_masked_training(ds):
    f, w = ds
    (f.folder / "c-masklabel.png").unlink()
    x = finding(w.review_dataset(), "c", "no_mask")
    assert x["proposal"]["plan"]["tool"] == "plan_masks"
    assert x["counterexamples"]["count"] == 0
    f.times["values"]["MASKED_TRAINING"] = False
    out = w.review_dataset()
    assert IMG["c"] not in rows(out) and out["coverage"]["masks"]["state"] == "not_used"


def test_counterexamples_are_pictures_with_the_same_trait_that_train_well(ds):
    f, w = ds
    for stem in "bc":
        (f.folder / f"{stem}-masklabel.png").unlink()
    x = finding(w.review_dataset(), "b", "no_mask")
    assert x["counterexamples"] == dict(count=1, images=[IMG["c"]])


def test_pictures_sharing_one_caption_get_no_plan(ds):
    f, w = ds
    (f.folder / "a.jpg").write_bytes(b"other")
    out = w.review_dataset()
    row = rows(out)[IMG["a"]]
    assert "shared_name" in [x["signal"] for x in row["findings"]]
    assert all(x["proposal"]["plan"] is None for x in row["findings"])


def test_a_persons_caption_verdict_is_joined(ds, monkeypatch):
    f, w = ds
    from fizgig_mcp.caption_audit import Observation, evidence_id

    seen = Observation(
        evidence_id=evidence_id(f.folder / "c.png", f.folder / "c.txt"),
        source="human",
        attribute="clothing",
        verdict="contradicts",
        caption_phrase="photo c",
        observed=["blue coat"],
    )
    human = type("Human", (), dict(observations=[seen], policy=None))()
    monkeypatch.setattr(
        review_candidates, "load_review", lambda *_: ("ok", human, None)
    )
    out = w.review_dataset()
    x = finding(out, "c", "caption_contradicts_picture")
    assert x["proposal"]["action"] == "change_caption"
    assert "blue coat" not in json.dumps(out)
    monkeypatch.undo()


def test_a_system_without_private_folders_says_why(ds, monkeypatch):
    f, w = ds
    from fizgig_mcp import review_import

    def refuse():
        raise review_import.Unsupported("Private folders do not work here.")

    monkeypatch.setattr(review_import, "need_private_folders", refuse)
    run = w.review_dataset()["run"]
    monkeypatch.setenv("FIZGIG_CAPTION_REVIEWS", json.dumps({run: str(f.root)}))
    covered = w.review_dataset()["coverage"]["caption_review"]
    assert covered["state"] == "unknown"
    assert covered["why"] == "Private folders do not work here."


def test_trigger_tokens_are_checked_only_on_request(ds, monkeypatch):
    f, w = ds
    assert w.review_dataset()["coverage"]["trigger_tokens"]["state"] == "unknown"
    row = dict(
        trigger="zwxem",
        pieces=["zwxem"],
        start_pieces=["zwxem"],
        joined_pieces=None,
        single_token_forms=["exact"],
        class_word_whole=None,
    )
    monkeypatch.setattr(review_candidates, "run_helper", lambda _: ([row], []))
    out = w.review_dataset(check_tokens=True)
    (x,) = out["dataset_findings"]
    assert x["signal"] == "trigger_splits_badly" and x["about"]["scope"] == "dataset"
    assert x["strength"]["problems"] == ["existing_token"]
    assert "zwxem" not in json.dumps(out)

    def missing(_):
        raise Problem("Tokenizer checks are off.")

    monkeypatch.setattr(review_candidates, "run_helper", missing)
    out = w.review_dataset(check_tokens=True)
    assert out["coverage"]["trigger_tokens"]["why"] == "Tokenizer checks are off."


# -- proposals are real plans, and only plans


def test_every_proposed_plan_is_accepted_and_nothing_ran(ds):
    f, w = ds
    scan(f, w)
    (f.folder / "b.txt").write_text("", encoding="utf-8")
    (f.folder / "d-masklabel.png").unlink()
    out = w.review_dataset()
    tried = set()
    given = dict(texts=["zwxem, new words"], kind="person")
    for x in every_plan(out):
        plan = x["proposal"]["plan"]
        extra = {k: given[k] for k in plan["you_provide"]}
        made = getattr(w, plan["tool"])(**plan["arguments"], **extra)
        assert made["plan_id"] and plan["undo"]
        assert x["proposal"]["person_decides"] is True
        tried.add(plan["tool"])
    assert tried == {"plan_caption_edit", "plan_picture_removal", "plan_masks"}
    assert not writes(f)


def test_a_folder_in_training_says_edits_must_wait(ds):
    f, w = ds
    f.train_here()
    f.times["ended_at"] = None
    out = w.review_dataset()
    assert out["locked_by_training"] is True


# -- drift


def test_drift_is_dated_against_the_run(ds):
    f, _ = ds
    record = f.run_record()
    assert dataset_drift(f.folder, record)["status"] == "unchanged"
    during = record["started_at"] + 60
    os.utime(f.folder / "b.txt", (during, during))
    d = dataset_drift(f.folder, record)
    assert d["status"] == "changed" and d["during_run"]["captions"] == 1
    assert d["during_run"]["images"] == [IMG["b"]]
    os.utime(f.folder / "b.txt")
    d = dataset_drift(f.folder, record)
    assert d["after_run"]["captions"] == 1 and d["during_run"]["captions"] == 0


def test_drift_that_leaves_no_date_is_unknown(ds):
    f, _ = ds
    (f.folder / "e.png").unlink()
    d = dataset_drift(f.folder, f.run_record())
    assert d["status"] == "unknown" and "added, removed or renamed" in d["reason"]
    f.times["started_at"] = None
    assert dataset_drift(f.folder, f.run_record())["status"] == "unknown"


def test_drift_sees_removed_pictures_and_in_run_captions_in_the_loss_log(ds):
    f, w = ds
    out = w.review_dataset()
    # The fake log holds a caption that the trainer took over at epoch 3.
    assert out["dataset_drift"]["captions_replaced_in_run"] == [IMG["b"]]
    assert out["dataset_drift"]["status"] == "changed"
    x = finding(out, "b", "caption_changed_in_run")
    assert x["strength"]["epoch"] == 3
    rows = [dict(key="gone", path=""), dict(key="s2:x", path="")]
    d = dataset_drift(f.folder, f.run_record(), rows)
    assert d["pictures_gone"] == 1 and d["status"] == "changed"


def test_a_picture_edited_since_has_no_known_loss(ds):
    f, w = ds
    os.utime(f.folder / "a.txt")
    os.utime(f.folder / "c.txt")
    (f.folder / "c-masklabel.png").unlink()
    out = w.review_dataset()
    assert IMG["a"] not in rows(out)
    row = rows(out)[IMG["c"]]
    assert "loss" in row["missing"] and "loss" not in row["clean"]


def test_a_caption_the_trainer_replaced_keeps_its_loss(ds):
    f, w = ds
    during = f.times["started_at"] + 60
    os.utime(f.folder / "b.txt", (during, during))
    assert finding(w.review_dataset(), "b", "loss_high_early")
    for name in ("b.png", "b-masklabel.png"):
        path = f.folder / name
        before = path.stat().st_mtime
        os.utime(path, (during, during))
        out = w.review_dataset()
        assert out["coverage"]["loss"]["changed_since"] == 1
        assert "loss" in rows(out)[IMG["b"]]["missing"]
        os.utime(path, (before, before))


def test_the_picture_index_is_built_once(ds, monkeypatch):
    from fizgig_mcp.datasets import Snapshot

    _, w = ds
    real, built = Snapshot.by_id.fget, []
    monkeypatch.setattr(
        Snapshot, "by_id", property(lambda s: built.append(1) or real(s))
    )
    w.review_dataset()
    assert len(built) == 1


def test_every_changed_picture_counts_not_only_the_shown_ones(ds, monkeypatch):
    from fizgig_mcp import dataset_drift as module

    f, w = ds
    monkeypatch.setattr(module, "MAX_IMAGES", 1)
    for stem in "da":
        os.utime(f.folder / f"{stem}.txt")
    out = w.review_dataset()
    assert len(out["dataset_drift"]["after_run"]["images"]) == 1
    assert out["dataset_drift"]["after_run"]["captions"] == 2
    assert not {IMG["a"], IMG["d"]} & rows(out).keys()


@pytest.mark.parametrize("verdict", ["warmup", "exhausted", "novel", None])
def test_a_provisional_or_unknown_verdict_clears_nothing(ds, monkeypatch, verdict):
    f, w = ds
    (f.folder / "a-masklabel.png").unlink()
    real = w.api

    def api(route, *args, **kw):
        data = real(route, *args, **kw)
        if route == "runs/image_loss":
            data["images"][0]["verdict"] = verdict
        return data

    monkeypatch.setattr(w, "api", api)
    row = rows(w.review_dataset())[IMG["a"]]
    assert "loss" in row["missing"] and "loss" not in row["clean"]


def test_another_caption_extension_never_borrows_the_runs_evidence(ds, monkeypatch):
    """The review and the run read .txt; the caller looks at .caption."""
    f, w = ds
    for stem in "abcdef":
        (f.folder / f"{stem}.caption").write_text("zwxem, other text", encoding="utf-8")
    called = []
    monkeypatch.setattr(
        review_candidates, "load_review", lambda *a: called.append(a) or ("ok", object(), None)
    )  # fmt: skip
    old = f.times["started_at"] - 100
    os.utime(f.folder, (old, old))
    f.image_loss = False
    out = w.review_dataset(caption_ext=".caption")
    assert ".txt" in out["coverage"]["caption_review"]["why"] and not called
    assert out["dataset_drift"]["status"] == "unchanged"
    f.times["values"].pop("DATASET_CAPTION_EXT")
    out = w.review_dataset(caption_ext=".caption")
    assert out["dataset_drift"]["status"] == "unknown"
    assert out["dataset_drift"]["during_run"]["captions"] is None


def test_auto_recaption_is_named(ds):
    f, w = ds
    f.times["values"]["KREA2_AUTO_RECAPTION"] = True
    assert w.review_dataset()["dataset_drift"]["auto_recaption"] is True


# -- the other folders the run read

EXTRAS = dict(FAMILY_KIND="edit", FAMILY_EDIT_PICTURES="The photo + extra pictures")
FOUR = dict(FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_COUNT="4")


@pytest.mark.parametrize(
    "change, key",
    [
        (dict(FAMILY_MULTICONCEPT=True), "FAMILY_CONCEPT_DIR"),
        (FOUR, "FAMILY_CONCEPT_DIR3"),
        (FOUR, "FAMILY_CONCEPT_DIR4"),
        (dict(FAMILY_REG_ON=True), "FAMILY_REG_DIR"),
        (dict(FAMILY_KIND="finetune"), "FAMILY_FT_REG_DIR"),
        (dict(FAMILY_KIND="edit"), "FAMILY_EDIT_DIR"),
        (EXTRAS, "FAMILY_EDIT_EXTRAS_DIR"),
        (dict(FAMILY_KIND="slider"), "FAMILY_SLIDER_DIR"),
    ],
)
def test_every_kind_of_further_folder_is_reported(ds, change, key):
    f, w = ds
    f.times["values"] |= ONE_FOLDER | change | {key: str(f.root / "second")}
    assert w.review_dataset()["other_folders"] is True


@pytest.mark.parametrize("key", ["TRAIN_SUBFOLDERS", "FAMILY_MULTI_PERSON"])
def test_folders_that_no_setting_names_are_reported(ds, key):
    f, w = ds
    f.times["values"] |= ONE_FOLDER | {key: True}
    assert w.review_dataset()["other_folders"] is True


def test_no_other_folder_is_claimed_only_when_the_record_says_so(ds):
    f, w = ds
    f.times["values"] |= ONE_FOLDER
    # Named, but its switch is off: the run did not read it.
    f.times["values"]["FAMILY_REG_DIR"] = str(f.root / "second")
    assert w.review_dataset()["other_folders"] is False


@pytest.mark.parametrize("key", ["FAMILY_KIND", "FAMILY_REG_ON", "FAMILY_MULTICONCEPT"])
def test_other_folders_are_unknown_when_the_record_does_not_say(ds, key):
    f, w = ds
    f.times["values"] |= ONE_FOLDER
    del f.times["values"][key]
    assert w.review_dataset()["other_folders"] == "unknown"


def test_the_training_folder_named_again_is_not_another_folder(ds):
    f, w = ds
    again = dict(FAMILY_REG_ON=True, FAMILY_REG_DIR=str(f.folder))
    f.times["values"] |= ONE_FOLDER | again
    assert w.review_dataset()["other_folders"] is False


@pytest.mark.parametrize("sign", ["fizgig_detail_crops", "fizgig_detail_crops.json"])
def test_detail_crops_that_may_have_trained_leave_it_unknown(ds, sign):
    f, w = ds
    f.times["values"] |= ONE_FOLDER
    if sign.endswith("json"):
        (f.folder / sign).write_text('{"on": false}', encoding="utf-8")
    else:
        (f.folder / sign).mkdir()
    assert w.review_dataset()["other_folders"] == "unknown"
    f.times["values"]["FAMILY_KIND"] = "finetune"  # never takes crops
    f.times["values"]["FAMILY_FT_REG_DIR"] = ""
    assert w.review_dataset()["other_folders"] is False


def test_a_crop_in_the_loss_log_shows_that_crops_trained(ds, monkeypatch):
    f, w = ds
    f.times["values"] |= ONE_FOLDER
    rows = f.get("runs/image_loss", {})
    rows["images"].append(
        dict(rows["images"][0], key="fizgig_detail_crops/a", path=None)
    )
    real = f.get
    monkeypatch.setattr(
        f, "get", lambda path, q: rows if path == "runs/image_loss" else real(path, q)
    )
    assert w.review_dataset()["other_folders"] is True


# -- after a correction


def test_a_correction_is_judged_by_compare_runs_on_matched_pictures(
    two, tmp_path, monkeypatch
):
    """The reviewed caption is corrected for the second run; only that differs."""
    w, _, _, (before, after), *_ = two
    real = w.api

    def api(route, *args, **kw):
        idle = {
            "trigger": dict(word="words"),
            "look/status": dict(state="idle"),
            "dupes/status": dict(stage="idle"),
        }
        return idle[route] if route in idle else real(route, *args, **kw)

    monkeypatch.setattr(w, "api", api)
    folder = tmp_path / "photos-one"
    wrong = folder / "s1.txt"
    wrong.write_text("", encoding="utf-8")
    corrected = tmp_path / "photos-two"
    stamp = (test_run_compare.STARTED - 100,) * 2
    os.utime(wrong, stamp)
    assert (corrected / "s1.txt").read_text(encoding="utf-8") == "words"
    out = w.review_dataset(dataset=w.dataset_handle(folder))
    assert out["candidates"][0]["image"] == image_id("s1.png")
    assert out["after_a_correction"]["tool"] == "compare_runs"
    test_run_compare.store_render_test(
        w,
        test_run_compare.EXP,
        ["one", "two"],
        [test_run_compare.COUPLE, test_run_compare.PLAIN],
    )
    result = w.compare_runs(
        checkpoint=after, compare_to=before, experiment_id=test_run_compare.EXP
    )
    assert result["samples"]["matched"] == 4 and result["samples"]["unmatched"] == 0
    assert result["dataset"]["status"] == "different"
    assert result["dataset"]["captions_changed"] == 1
    assert result["training_differences"] == ["dataset"]


def test_the_tool_is_read_only_and_checks_its_input(ds):
    _, w = ds
    assert "review_dataset" in TOOLS and "review_dataset" not in WRITES
    with pytest.raises(Problem, match="Unknown dataset"):
        w.review_dataset(dataset="nowhere")
