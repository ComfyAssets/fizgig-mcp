"""evaluation export on a synthetic Fizgig: what is written, and what never is."""

import errno
import hashlib
import json
import os
import time

import pytest
import test_review_dataset
import test_royale
from dataset_fake import writes
from test_recipe import metadata

from fizgig_mcp import cli, evaluation_build, evaluation_export
from fizgig_mcp.client import Problem
from fizgig_mcp.curate_record import NAME as RECORD
from fizgig_mcp.evaluation_export import evaluate, export
from fizgig_mcp.evaluation_file import check_evaluation, load

ds = test_review_dataset.ds
tour = test_royale.tour
SECRET = "qvx-planted"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_of(w):
    return w.list_runs()["runs"][0]["run"]


def states(found):
    return {m.check: m.state for m in found.measured}


def freeze(folder, written=None, **change):
    """A Curate record of the folder as it is now."""
    files = []
    pictures = sorted(p for p in folder.glob("*.png") if "-masklabel" not in p.name)
    for n, p in enumerate(pictures, 21):
        for role, path in (
            ("media", p),
            ("caption", p.with_suffix(".txt")),
            ("mask", p.with_name(p.stem + "-masklabel.png")),
        ):
            if path.exists():
                content = dict(sha256=sha(path), len=path.stat().st_size)
                files.append(
                    dict(item=n, role=role, name=path.name, content=content, origin="linked")
                )  # fmt: skip
    data = dict(format=1, freeze="0" * 32, target={}, settings={}, files=files) | change
    path = folder / RECORD
    path.write_text(json.dumps(data), encoding="utf-8")
    stamp = written or time.time() - 9000
    os.utime(path, (stamp, stamp))
    return path


@pytest.fixture
def out(tmp_path):
    folder = tmp_path / "exports"
    folder.mkdir()
    return folder


# -- what is written


def test_a_run_becomes_a_file_about_content_hashes(ds, out):
    f, w = ds
    found, target = export(w, run_of(w), out)
    assert target == out / "evaluation.json" and load(target) == found
    assert [p.name for p in out.iterdir()] == ["evaluation.json"]
    if os.name == "posix":  # Windows has no such modes; the folder's permissions apply
        assert target.stat().st_mode & 0o777 == 0o600
    first = found.datasets[0].items[0]
    assert first.sha("media") == sha(f.folder / "a.png")
    assert first.sha("mask") == sha(f.folder / "a-masklabel.png")
    assert (
        found.datasets[0].trained_on == "unknown" and found.datasets[0].curate is None
    )
    loss = next(x for x in found.findings if x.signal == "loss_high_all_through")
    assert loss.about.items == [1] and loss.proposal == "look_at"
    assert loss.evidence.count == 8 and loss.against
    # The loss log says something about a, b and c only.
    row = next(m for m in found.measured if m.check == "loss")
    assert row.state == "measured" and row.unknown_items == {"d1": [4, 5, 6]}
    assert states(found)["duplicates"] == states(found)["likeness"] == "unknown"
    tokens = next(m for m in found.measured if m.check == "trigger_tokens")
    assert tokens.state == "unknown" and "check_tokens" not in tokens.why
    assert not writes(f)
    assert check_evaluation(found, {"d1": f.folder})["stale"] == 0


def test_two_evaluations_of_a_run_differ_and_keep_their_finding_ids(ds):
    _, w = ds
    one, two = (evaluate(w, run_of(w)) for _ in range(2))
    assert one.evaluation != two.evaluation
    assert [f.id for f in one.findings] == [f.id for f in two.findings]


def test_unknown_stays_apart_from_what_the_family_cannot_do(ds, monkeypatch):
    f, w = ds
    f.image_loss = False
    real = w.api

    def api(route, *args, **kw):
        if route == "schema":
            return dict(families=[dict(key="test", loss_watch=False)])
        return real(route, *args, **kw)

    monkeypatch.setattr(w, "api", api)
    found = evaluate(w, run_of(w))
    assert {c.check: c.available for c in found.can_measure}["loss"] is False
    assert states(found)["loss"] == "unknown"
    assert not any(x.signal.startswith("loss") for x in found.findings)


def test_a_log_of_another_run_is_marked(ds):
    f, w = ds
    run = run_of(w)
    later = f.times["started_at"] + 60
    f.more_runs = [
        f.run_record()
        | dict(id="run02", lora="next", image_folder="/elsewhere", started_at=later)
    ]
    found = evaluate(w, run)
    assert states(found)["loss"] == "not_tied_to_run"
    assert found.run.trainer.commit is None and found.run.settings["rank"] is None


def test_files_changed_since_the_run_are_marked(ds):
    f, w = ds
    (f.folder / "a.txt").write_text("zwxem, another text", encoding="utf-8")
    found = evaluate(w, run_of(w))
    changed = {i.item: i.changed_since_run_started for i in found.datasets[0].items}
    # b's caption was replaced by the trainer itself.
    assert [n for n, v in changed.items() if v] == [1, 2]
    assert "loss_high_all_through" not in {x.signal for x in found.findings}


def test_duplicates_name_items_and_the_one_to_keep(ds):
    f, w = ds
    (f.folder / "c.png").write_bytes((f.folder / "a.png").read_bytes())
    f.do_dupes_scan(dict(folder=str(f.folder)))
    rows = [
        x for x in evaluate(w, run_of(w)).findings if x.signal == "identical_picture"
    ]
    assert {x.proposal for x in rows} == {"leave_out", "none"}
    assert {x.strength["suggested_to_keep"] for x in rows} == {1}
    assert {(*x.about.items, *x.about.compared_with) for x in rows} == {(1, 3), (3, 1)}


def test_a_folder_that_changes_while_it_is_read_is_refused(ds, monkeypatch):
    f, w = ds
    real = evaluation_build.compare

    def compare(folder, found):
        (f.folder / "a.txt").write_text("changed just now", encoding="utf-8")
        return real(folder, found)

    monkeypatch.setattr(evaluation_build, "compare", compare)
    with pytest.raises(Problem, match="changed while it was read"):
        evaluate(w, run_of(w))


# -- review round 1


@pytest.mark.parametrize("ref", ["local", "current", "ds"])
def test_only_a_run_handle_names_a_run(ds, out, ref):
    f, w = ds
    w.libraries["alice"] = f.folder
    name = {"local": "alice", "ds": w.dataset_handle(f.folder)}.get(ref, ref)
    with pytest.raises(Problem, match="run handle"):
        export(w, name, out)
    assert not list(out.iterdir())


def test_the_file_names_the_run_the_evidence_is_about(ds, monkeypatch):
    _, w = ds
    real = w.joined_evidence
    monkeypatch.setattr(
        w, "joined_evidence", lambda run: real(run)._replace(run="run-" + "1" * 24)
    )
    with pytest.raises(Problem, match="another run"):
        evaluate(w, run_of(w))


FULL = dict(
    TRAIN_SUBFOLDERS=False,
    FAMILY_MULTI_PERSON=False,
    FAMILY_MULTICONCEPT=False,
    FAMILY_DOP=False,
    FAMILY_REG_ON=False,
    FAMILY_KIND="Standard",
)


def other_folder(root, name="second"):
    folder = root / name
    folder.mkdir()
    (folder / "x.png").write_bytes(b"other " + name.encode())
    (folder / "x.txt").write_text("other words", encoding="utf-8")
    return folder


@pytest.mark.parametrize(
    "change, key, use",
    [
        (dict(FAMILY_MULTICONCEPT=True), "FAMILY_CONCEPT_DIR", "subject_2"),
        (dict(FAMILY_REG_ON=True), "FAMILY_REG_DIR", "regularisation"),
        (dict(FAMILY_KIND="finetune"), "FAMILY_FT_REG_DIR", "regularisation"),
    ],
)
def test_a_second_training_folder_is_listed_with_its_own_numbers(ds, change, key, use):
    f, w = ds
    folder = other_folder(f.root)
    f.times["values"] |= FULL | change | {key: str(folder)}
    found = evaluate(w, run_of(w))
    first, second = found.datasets
    assert (first.use, second.use, second.dataset) == ("training", use, "d2")
    assert [i.item for i in second.items] == [1]
    assert second.items[0].sha("media") == sha(folder / "x.png")
    assert found.datasets_complete is True
    # Nothing was looked at there, so every check says so.
    captions = next(m for m in found.measured if m.check == "captions")
    assert captions.unknown_items["d2"] == [1]


def test_completeness_is_never_claimed_without_every_folder(ds):
    f, w = ds
    values = f.times["values"]
    run = run_of(w)
    assert evaluate(w, run).datasets_complete is None  # the switches are not recorded
    values |= FULL
    assert evaluate(w, run).datasets_complete is True
    values |= dict(FAMILY_MULTICONCEPT=True, FAMILY_CONCEPT_DIR=str(f.root / "gone"))
    found = evaluate(w, run)
    assert found.datasets_complete is False and len(found.datasets) == 1
    values |= dict(FAMILY_MULTICONCEPT=False, TRAIN_SUBFOLDERS=True)
    assert evaluate(w, run).datasets_complete is False


def test_detail_crops_leave_completeness_open(ds):
    f, w = ds
    f.times["values"] |= FULL
    (f.folder / "fizgig_detail_crops").mkdir()
    assert evaluate(w, run_of(w)).datasets_complete is None


@pytest.mark.parametrize("place", ["history", "form", "another model's form"])
def test_a_second_training_folder_is_never_written_into(
    ds, tmp_path, monkeypatch, place
):
    """History keeps one flat map of settings; the current form keeps one for each model."""
    f, w = ds
    target = tmp_path / "reg" / "empty"
    target.mkdir(parents=True)
    named = dict(FAMILY_REG_DIR=str(tmp_path / "reg"))
    if place == "history":
        f.times["values"] |= named
    else:
        family = "test" if place == "form" else "krea2"
        real = f.get
        monkeypatch.setattr(
            f,
            "get",
            lambda path, q: (
                real(path, q)
                | (
                    dict(values={"other": None, family: named})
                    if path == "state"
                    else {}
                )
            ),
        )
    with pytest.raises(Problem, match="part of a dataset"):
        export(w, run_of(w), target)
    assert not list(target.iterdir())


@pytest.mark.parametrize("cause", ["taken", "unsupported"])
def test_publishing_never_replaces_a_file(ds, out, monkeypatch, cause):
    _, w = ds
    real = os.link

    def link(source, target):
        if cause == "unsupported":
            raise OSError(errno.EOPNOTSUPP, "no links here")
        (out / "evaluation.json").write_text("theirs", encoding="utf-8")
        real(source, target)

    monkeypatch.setattr(evaluation_export.os, "link", link)
    with pytest.raises(Problem, match="already has" if cause == "taken" else "links"):
        export(w, run_of(w), out)
    left = [p.read_text(encoding="utf-8") for p in out.iterdir()]
    assert left == (["theirs"] if cause == "taken" else [])


def test_a_file_too_large_to_be_read_again_is_not_written(ds, out, monkeypatch):
    _, w = ds
    monkeypatch.setattr(evaluation_export, "LIMIT_BYTES", 2000)
    with pytest.raises(Problem, match="too large"):
        export(w, run_of(w), out)
    assert list(out.iterdir()) == []


def test_a_finding_is_never_about_an_item_its_check_says_nothing_about(ds):
    f, w = ds
    f.do_dupes_scan(dict(folder=str(f.folder)))
    f.dupes[os.path.realpath(f.folder)]["truncated"] = True  # an unfinished scan
    found = evaluate(w, run_of(w))
    row = next(m for m in found.measured if m.check == "duplicates")
    assert row.state == "measured" and row.unknown_items == {"d1": [2, 4, 5, 6]}
    out = check_evaluation(found)
    assert all(x["measured"] for x in out["findings"])


# -- a folder Curate froze


def test_a_matching_record_adds_its_id_and_item_numbers(ds):
    f, w = ds
    path = freeze(f.folder)
    old = time.time() - 9000
    os.utime(f.folder, (old, old))
    f.image_loss = False  # its log says the trainer replaced a caption
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == "matches" and dataset.curate.snapshot == sha(path)
    assert [i.curate_item for i in dataset.items] == [21, 22, 23, 24, 25, 26]
    assert dataset.trained_on == "these_files"
    # A file came or went after the start: nobody knows what was read then.
    os.utime(f.folder)
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == "matches" and dataset.trained_on == "unknown"
    assert "cannot be told" in dataset.trained_on_why


def test_a_picture_the_run_had_and_the_folder_lacks_disproves_the_match(
    ds, monkeypatch
):
    f, w = ds
    freeze(f.folder)
    old = time.time() - 9000
    os.utime(f.folder, (old, old))
    real = w.api

    def api(route, *args, **kw):
        reply = real(route, *args, **kw)
        if route == "runs/image_loss":
            rows = [r | dict(applied=None) for r in reply["images"]]
            reply["images"] = [*rows, dict(key="gone", verdict="easy", path="")]
        return reply

    monkeypatch.setattr(w, "api", api)
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == "matches" and dataset.trained_on == "unknown"
    assert "changed after the training started" in dataset.trained_on_why


def test_a_record_written_after_the_start_proves_nothing_about_the_training(ds):
    f, w = ds
    freeze(f.folder, written=time.time())
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == "matches" and dataset.trained_on == "unknown"


def test_a_record_that_does_not_match_says_which_files_differ(ds):
    f, w = ds
    freeze(f.folder)
    before = sha(f.folder / "a.txt")
    (f.folder / "a.txt").write_text("zwxem, edited", encoding="utf-8")
    (f.folder / "b-masklabel.png").unlink()
    (f.folder / "g.png").write_bytes(b"new")
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == "differs" and dataset.curate.snapshot is None
    rows = {(d.problem, d.role) for d in dataset.curate.differences}
    assert rows == {("changed", "caption"), ("missing", "mask"), ("added", "media")}
    assert before in {d.sha256 for d in dataset.curate.differences}
    assert {i.curate_item for i in dataset.items} == {None}


@pytest.mark.parametrize(
    "change, state",
    [
        (dict(format=3), "unreadable"),
        (dict(files="x"), "unreadable"),
        (
            dict(
                files=[
                    dict(
                        item=1,
                        role="media",
                        name="../a.mp4",
                        content=dict(sha256="0" * 64),
                    )
                ]
            ),
            "not_covered",
        ),
    ],
)
def test_a_record_it_cannot_use_never_stops_the_export(ds, change, state):
    f, w = ds
    freeze(f.folder, **change)
    dataset = evaluate(w, run_of(w)).datasets[0]
    assert dataset.curate.state == state and dataset.trained_on == "unknown"


# -- scores


def test_comparison_scores_and_marked_previews(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w))
    r = test_royale.finish(w, test_royale.plan(w, run)["plan_id"])
    found = evaluate(w, run, [r["experiment_id"]])
    epochs = {c.checkpoint: c.epoch for c in found.checkpoints}
    rows = {
        (epochs[s.checkpoint], s.measure): s
        for s in found.scores
        if not s.render.previews
    }
    assert rows[1, "triggered_likeness"].value == 40
    assert rows[1, "separation"].value == -10 and rows[2, "separation"].value == 40
    row = rows[2, "plain_likeness"]
    assert row.higher_is_better is False and row.scorer.name is None
    assert row.pictures == 2 and all(s.sha256 for s in row.samples)
    # Nothing says how fast Royale rendered: unknown, not full quality.
    assert row.render.previews is None and row.render.speed_addon is False
    previews = [s for s in found.scores if s.render.previews]
    assert len(previews) == 4 and {s.measure for s in previews} == {
        "triggered_likeness"
    }
    assert {c.name for c in found.checkpoints} == {f"epoch {n}" for n in range(1, 5)}
    # One checkpoint row per epoch, with the hash the comparison recorded.
    assert sorted(epochs.values()) == [1, 2, 3, 4]
    assert states(found)["likeness"] == "measured"
    text = found.model_dump_json()
    assert "token," not in text and "a person" not in text


def test_previews_that_were_switched_off_are_not_this_runs(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w, SAMPLE_ENABLED=False))
    assert evaluate(w, run).scores == []


def test_previews_of_an_epoch_with_two_files_are_left_out(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w))
    r = test_royale.finish(w, test_royale.plan(w, run)["plan_id"])
    (f.root / "subject-000002.safetensors").write_bytes(b"trained again")
    found = evaluate(w, run, [r["experiment_id"]])
    epochs = {c.checkpoint: c.epoch for c in found.checkpoints}
    previews = [epochs[s.checkpoint] for s in found.scores if s.render.previews]
    assert previews == [1, 3, 4]


def test_a_missing_score_leaves_no_average(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w))
    r = test_royale.finish(w, test_royale.plan(w, run)["plan_id"])
    name = r["batches"][0]["images"][1]["sha256"]
    (w.store.root / f"{name}.png").unlink()
    found = evaluate(w, run, [r["experiment_id"]])
    epoch = {c.checkpoint: c.epoch for c in found.checkpoints}
    rows = [
        s for s in found.scores if epoch[s.checkpoint] == 2 and not s.render.previews
    ]
    broken = next(s for s in rows if s.measure == "triggered_likeness")
    assert broken.value is None and broken.why and broken.without_score >= 1


def test_only_an_epoch_comparison_of_the_run_is_accepted(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w))
    key = "exp-" + "a" * 32
    for plan, match in (
        (dict(operation="full_quality"), "not saved"),
        (dict(operation="royale", run="run-" + "0" * 24), "another run"),
    ):
        w.store.put(key, dict(experiment_id=key, state="complete", plan=plan))
        with pytest.raises(Problem, match=match):
            evaluate(w, run, [key])


def joined(w, **values):
    """review_dataset's evidence without the scans and the trigger this fake does not serve."""
    from fizgig_mcp.dataset_drift import dataset_drift
    from fizgig_mcp.datasets import snapshot
    from fizgig_mcp.review_board import Board, shared_names
    from fizgig_mcp.review_candidates import Joined

    def evidence(run):
        handle, folder = w.dataset(run)
        runs = w.api("runs")["runs"]
        snap = snapshot(folder)
        board = Board(handle, snap, snap.ext, shared_names(snap))
        board.cover("trigger_tokens", "unknown")
        record = runs[0] | dict(values=runs[0]["values"] | values)
        drift = dataset_drift(folder, record)
        return Joined(folder, record, runs, run, board, drift, [], [])

    return evidence


# -- what is never written


def test_planted_secrets_never_reach_the_file(ds, out, monkeypatch):
    """Secrets in every place the exporter reads: names, captions, settings, the LoRA's record."""
    f, w = ds
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    (f.folder / "a.png").rename(f.folder / f"{SECRET}-name.png")
    (f.folder / "b.txt").write_text(f"{SECRET}-caption", encoding="utf-8")
    (f.folder / "d.txt").unlink()
    f.trigger = f"{SECRET}-trigger"
    f.times["values"] |= dict(
        CAPTION_TRIGGER_WORD=f"{SECRET}-trigger",
        SAMPLE_PROMPT=f"{SECRET}-prompt",
        FAMILY_DOP_TRIGGER2=f"{SECRET}-other",
    )
    f.meta = metadata(
        optimizer=dict(type=f"/{SECRET}/optimizer"),
        network=dict(type=f"{SECRET}.safetensors"),
        fizgig_version=f"/{SECRET}/v10",
        fizgig_commit=f"{SECRET}-commit",
        base_precision=f"{SECRET}.gguf",
    )
    f.look = dict(
        state="done",
        folder=str(f.folder),
        rows=[
            dict(path=str(f.folder / "c.png"), score=0.1, suggest=True, baseline=False)
        ],
        median=0.6,
        cutoff=0.4,
        embedder=f"/{SECRET}/face model",
    )
    record = freeze(f.folder, target=dict(id=f"{SECRET}-target"))
    assert SECRET in record.read_text("utf-8")
    found, target = export(w, run_of(w), out)
    assert {"look_outlier", "trigger_missing", "caption_missing"} <= {
        x.signal for x in found.findings
    }
    assert found.run.seed == 42 and found.run.settings["rank"] == 4  # it was read
    text = target.read_text("utf-8")
    secrets = (SECRET, str(f.root), f.root.name, "fake-pw", "img-", "ds-", "zwxem")
    for secret in (*secrets, "subject-0", ".png", ".safetensors", "jacket", "dataset/"):
        assert secret not in text, secret


@pytest.mark.parametrize("word", ["Alice", "img-0123456789ab", "zwxem"])
def test_a_plain_word_from_outside_never_reaches_the_file(ds, out, word):
    """No path, no extension: only known public values may pass."""
    f, w = ds
    f.trigger = word
    f.times["values"] |= dict(
        CAPTION_TRIGGER_WORD=word, DATASET_CAPTION_EXT="." + word.replace("-", "_")
    )
    f.meta = metadata(
        optimizer=dict(type=word),
        network=dict(type=word),
        fizgig_version=word,
        fizgig_commit=word,
        base_precision=word,
    )
    f.look = dict(
        state="done",
        folder=str(f.folder),
        rows=[
            dict(path=str(f.folder / "c.png"), score=0.1, suggest=True, baseline=False)
        ],
        median=0.6,
        cutoff=0.4,
        embedder=word,
    )
    real = w.api
    w.api = lambda route, *a, **kw: renamed(real(route, *a, **kw), route, word)
    found, target = export(w, run_of(w), out)
    text = target.read_text("utf-8")
    assert word not in text and word.replace("-", "_") not in text
    assert "look_outlier" in text and found.run.seed == 42
    assert found.run.family is None and found.run.settings["optimizer"] is None
    # An extension too long to be one falls back to .txt; any other unknown one is null.
    assert found.datasets[0].caption_extension in (None, ".txt")


def renamed(reply, route, family):
    if route == "runs":
        reply["runs"] = [r | dict(family=family) for r in reply["runs"]]
    return reply


def test_scorer_labels_are_known_ones_or_null(tour, monkeypatch):
    f, w, run = tour
    monkeypatch.setattr(w, "joined_evidence", joined(w))
    cache = f.root / "sample" / "likeness_subject.json"
    for label, wanted in (("Alice", None), ("AdaFace (people)", "AdaFace (people)")):
        data = json.loads(cache.read_text("utf-8")) | dict(embedder_label=label)
        cache.write_text(json.dumps(data), encoding="utf-8")
        assert {s.scorer.name for s in evaluate(w, run).scores} == {wanted}


# -- where it is written


@pytest.mark.parametrize(
    "place", ["itself", "inside", "record", "pictures", "other run"]
)
def test_it_never_writes_into_a_dataset(ds, tmp_path, place):
    f, w = ds
    target = tmp_path / "target"
    target.mkdir()
    if place == "itself":
        target = f.folder
    elif place == "inside":
        target = f.folder / "notes"
        target.mkdir()
    elif place == "record":
        (target / RECORD).write_text("{}", encoding="utf-8")
        target = target / "deeper"
        target.mkdir()
    elif place == "pictures":
        (target / "x.png").write_bytes(b"x")
    else:
        f.more_runs = [f.run_record() | dict(id="run02", image_folder=str(target))]
    before = sorted(p.name for p in target.iterdir())
    with pytest.raises(Problem, match="dataset"):
        export(w, w.run_handle(f.run_record()), target)
    assert sorted(p.name for p in target.iterdir()) == before


def test_it_wants_an_existing_plain_folder_and_replaces_nothing(ds, out, tmp_path):
    _, w = ds
    run = run_of(w)
    link = tmp_path / "link"
    link.symlink_to(out)
    for folder in (tmp_path / "missing", "relative", link):
        with pytest.raises(Problem, match="existing folder"):
            export(w, run, folder)
    (out / "evaluation.json").write_text("mine", encoding="utf-8")
    with pytest.raises(Problem, match="already has"):
        export(w, run, out)
    assert (out / "evaluation.json").read_text("utf-8") == "mine"


def test_a_failed_write_leaves_nothing_behind(ds, out, monkeypatch):
    _, w = ds

    def replace(*_):
        raise OSError

    monkeypatch.setattr(evaluation_export.os, "fsync", replace)
    with pytest.raises(Problem, match="cannot be written"):
        export(w, run_of(w), out)
    assert list(out.iterdir()) == []


# -- the command


def test_the_command_exports_and_says_what_is_unknown(ds, out, monkeypatch, capsys):
    _, w = ds
    monkeypatch.setattr("fizgig_mcp.runner.Workbench", lambda *_: w)
    cli.main(["evaluation", "export", run_of(w), "--to", str(out)])
    text = capsys.readouterr().out
    assert str(out / "evaluation.json") in text
    assert "does not mean good" in text and "likeness" in text


def test_without_a_folder_each_evaluation_gets_its_own_in_the_state_folder(
    ds, monkeypatch, capsys
):
    _, w = ds
    monkeypatch.setattr("fizgig_mcp.runner.Workbench", lambda *_: w)
    for _ in range(2):
        cli.main(["evaluation", "export", run_of(w)])
    found = list((w.store.root / "evaluations").glob("*/evaluation.json"))
    assert len(found) == 2
    assert all(load(p).evaluation == p.parent.name for p in found)
    shown = capsys.readouterr().out
    assert all(str(p) in shown for p in found)
    if os.name == "posix":
        assert (w.store.root / "evaluations").stat().st_mode & 0o777 == 0o700


# -- edit plans in a frozen folder


def test_an_edit_plan_warns_in_a_frozen_folder_and_is_not_locked(ds):
    f, w = ds
    edit = dict(
        operation="set", images=[test_review_dataset.IMG["a"]], texts=["zwxem, x"]
    )
    assert "warnings" not in w.plan_caption_edit("current", **edit)
    freeze(f.folder)
    plan = w.plan_caption_edit("current", **edit)
    assert plan["plan_id"] and any("Curate" in x for x in plan["warnings"])
    scan = w.plan_dataset_screen("current", action="scan", checks=["duplicates"])
    assert "warnings" not in scan
