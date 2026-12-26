"""The evaluation file itself: reading, checking and the offline examples. No Fizgig."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest
from pydantic import BaseModel

from fizgig_mcp import cli, evaluation_file
from fizgig_mcp.client import Problem
from fizgig_mcp.evaluation_file import (
    CHECK_OF,
    PROPOSALS,
    check_evaluation,
    match_items,
    parse,
    private_text,
    understood,
)
from fizgig_mcp.explain import explain
from fizgig_mcp.review_board import WEIGHTS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples"
FILES = ("evaluation_fizgig.json", "evaluation_ai_toolkit.json")


def body(name=FILES[0], **changes):
    return json.loads((EXAMPLES / name).read_text("utf-8")) | changes


def read(found):
    return parse(json.dumps(found).encode())


def folder_of(tmp_path):
    """The three pictures the Fizgig example is about, as files."""
    folder = tmp_path / "photos"
    folder.mkdir()
    for n in (1, 2, 3):
        (folder / f"{n}.png").write_text(f"picture {n}", encoding="utf-8")
        (folder / f"{n}.txt").write_text(f"caption {n}", encoding="utf-8")
        if n < 3:
            (folder / f"{n}-masklabel.png").write_text(f"mask {n}", encoding="utf-8")
    return folder


# -- reading


@pytest.mark.parametrize("name", FILES)
def test_both_examples_are_valid_and_survive_a_round_trip(name):
    found = read(body(name))
    assert parse(json.dumps(found.model_dump()).encode()) == found


def test_a_newer_format_is_refused_before_anything_else_is_read():
    with pytest.raises(Problem, match=r"format 2.*up to 1.*Update"):
        read(dict(format=2, evaluation=["another", "shape"]))


@pytest.mark.parametrize("value", [None, 0, "1", True, 1.0])
def test_a_file_without_a_usable_format_is_refused(value):
    with pytest.raises(Problem, match="names no format"):
        read(body(format=value))


@pytest.mark.parametrize("data", [b"{", b"\xff", b"[" * 100_000, b'{"format": NaN}'])
def test_what_is_not_json_is_refused(data):
    with pytest.raises(Problem, match="not valid JSON"):
        parse(data)


def test_a_too_large_file_is_refused(monkeypatch):
    monkeypatch.setattr(evaluation_file, "LIMIT_BYTES", 10)
    with pytest.raises(Problem, match="too large"):
        read(body())


def test_unknown_fields_and_values_of_the_same_format_are_tolerated():
    found = body(later="field")
    found["findings"][0] |= dict(signal="new_signal", proposal="new_proposal")
    row = check_evaluation(read(found))["findings"][0]
    assert row["supported"] is False and row["measured"] is None
    assert (row["proposal"], row["proposal_known"]) == ("look_at", False)


def test_add_mask_is_look_at_for_a_reader_that_does_not_know_it():
    assert understood("add_mask") == "add_mask"
    assert understood("add_mask", PROPOSALS - {"add_mask"}) == "look_at"


@pytest.mark.parametrize("part", ["finding", "score", "twice", "path", "measured"])
def test_a_file_that_contradicts_itself_is_damaged(part):
    found = body()
    if part == "finding":
        found["findings"][0]["about"]["items"] = [99]
    elif part == "score":
        found["scores"][0]["checkpoint"] = "c9"
    elif part == "twice":
        found["findings"][1]["id"] = found["findings"][0]["id"]
    elif part == "path":
        found["findings"][0]["against"] = ["see /somewhere/private"]
    else:
        found["measured"][0]["unknown_items"] = {"d2": [1]}
    with pytest.raises(Problem, match="damaged") as e:
        read(found)
    assert "private" not in str(e.value)


@pytest.mark.parametrize(
    "text, private",
    [
        ("in /srv/photos", True),
        ("~/photos", True),
        (r"C:\photos", True),
        (r"\\server\share", True),
        ("file:///x", True),
        ("base.safetensors", True),
        ("0001.PNG was cropped", True),
        ("0 is average; caption and/or mask", False),
        ("plan 3/4 of it", False),
    ],
)
def test_paths_and_file_names_are_recognised(text, private):
    assert private_text(text) is private


# -- unknown is not good


def test_what_was_not_measured_is_listed_with_its_reason():
    found = body()
    found["measured"] = [m for m in found["measured"] if m["check"] != "masks"]
    found["measured"][0] |= dict(state="not_tied_to_run", why="Another run.")
    found["measured"].append(dict(check="later_check", state="measured", why=None))
    out = check_evaluation(read(found))
    missing = {m["check"]: m["state"] for m in out["not_measured"]}
    assert missing == dict(
        loss="not_tied_to_run",
        look="unknown",
        duplicates="unknown",
        trigger_tokens="unknown",
        masks="unknown",
    )
    assert out["unsupported_checks"] == ["later_check"]
    by_signal = {f["signal"]: f for f in out["findings"]}
    assert by_signal["loss_high_all_through"]["measured"] is False
    assert out["scores_from_previews"] == 1


def test_partial_coverage_reaches_the_report():
    """The example's loss check says nothing about item 3."""
    out = check_evaluation(read(body()))
    assert out["partly_measured"] == [dict(check="loss", unknown_items={"d1": [3]})]
    found = body()
    row = next(f for f in found["findings"] if f["signal"].startswith("loss"))
    row["about"]["items"] = [3]
    rows = {f["id"]: f for f in check_evaluation(read(found))["findings"]}
    assert rows[row["id"]]["measured"] is False
    found["measured"][0]["unknown_items"] = {"d1": [1, 2, 3]}
    out = check_evaluation(read(found))
    assert "loss" in {m["check"] for m in out["not_measured"]}
    assert out["partly_measured"] == []


@pytest.mark.parametrize(
    "roles", [["media", "media"], ["caption"], ["media", "mask", "mask"]]
)
def test_an_item_has_one_picture_and_one_of_each_other_file(roles):
    found = body()
    files = [dict(role=r, sha256=str(n) * 64) for n, r in enumerate(roles)]
    found["datasets"][0]["items"][0]["files"] = files
    with pytest.raises(Problem, match="damaged"):
        read(found)


def test_captions_of_an_unnamed_kind_leave_the_dataset_unchecked(tmp_path):
    found = body()
    found["datasets"][0]["caption_extension"] = None
    out = check_evaluation(read(found), {"d1": folder_of(tmp_path)})
    assert out["files_not_checked"] == ["d1"]


def test_every_review_signal_belongs_to_a_check():
    assert set(WEIGHTS) <= set(CHECK_OF)


def test_every_explanation_of_a_signal_may_stand_in_the_file():
    for signal in WEIGHTS:
        text = explain(f"review:{signal}")["meaning"]
        assert not private_text(text) and len(text) <= 500, signal


# -- stale evidence


def test_findings_about_changed_files_are_stale(tmp_path):
    folder, found = folder_of(tmp_path), read(body())
    out = check_evaluation(found, {"d1": folder})
    assert out["files"]["d1"] == dict(matched=[1, 2, 3], changed=[], not_matched=[])
    assert out["stale"] == 0 and out["files_not_checked"] == []
    (folder / "2.txt").write_text("another caption", encoding="utf-8")
    (folder / "3.png").write_text("another picture", encoding="utf-8")
    (folder / "1.png").rename(folder / "renamed.png")
    (folder / "1.txt").rename(folder / "renamed.txt")
    (folder / "1-masklabel.png").rename(folder / "renamed-masklabel.png")
    out = check_evaluation(found, {"d1": folder})
    assert out["files"]["d1"] == dict(matched=[1], changed=[2], not_matched=[3])
    assert [f["state"] for f in out["findings"]] == ["stale", "current", "stale"]


def test_without_the_folder_nothing_is_called_current():
    out = check_evaluation(read(body()))
    assert {f["state"] for f in out["findings"]} == {"not_checked"}
    assert out["files_not_checked"] == ["d1"]


def test_one_file_never_matches_two_identical_items():
    found = body()
    items = found["datasets"][0]["items"]
    items[1]["files"] = items[0]["files"]
    dataset = read(found).datasets[0]
    key = tuple(f["sha256"] for f in items[0]["files"])
    assert match_items(dataset, [key]) == {
        1: "matched",
        2: "not_matched",
        3: "not_matched",
    }


# -- the check command


def test_check_reads_the_file_without_settings_or_fizgig(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("FIZGIG_CONFIG", str(tmp_path / "missing.env"))
    args = ["evaluation", "check", str(EXAMPLES / FILES[0])]
    cli.main([*args, "--dataset", str(folder_of(tmp_path))])
    out = capsys.readouterr().out
    assert json.loads(out)["files"]["d1"]["matched"] == [1, 2, 3]
    assert str(tmp_path) not in out


@pytest.mark.parametrize("cause", ["missing", "link", "folders", "newer"])
def test_check_explains_what_it_cannot_read(tmp_path, cause):
    path, extra = tmp_path / "evaluation.json", []
    if cause == "link":
        path.symlink_to(EXAMPLES / FILES[0])
    elif cause == "folders":
        path.write_text(json.dumps(body()), encoding="utf-8")
        extra = ["--dataset", str(tmp_path), "--dataset", str(tmp_path)]
    elif cause == "newer":
        path.write_text('{"format": 7}', encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli.main(["evaluation", "check", str(path), *extra])
    assert isinstance(stop.value.code, str) and str(tmp_path) not in stop.value.code


# -- the examples and the document


@pytest.mark.parametrize("name", ["evaluation_ai_toolkit", "evaluation_review"])
def test_the_saved_example_output_is_what_the_script_makes(name):
    example = runpy.run_path(str(EXAMPLES / f"{name}.py"))["example"]
    assert example() == json.loads((EXAMPLES / f"{name}.json").read_text("utf-8"))


def test_the_ai_toolkit_run_keeps_unknown_apart_and_private_things_out(tmp_path):
    space = runpy.run_path(str(EXAMPLES / "evaluation_ai_toolkit.py"))
    found = space["evaluate"](space["made_up_run"](tmp_path.resolve()))
    states = {m.check: m.state for m in found.measured}
    assert states.pop("captions") == states.pop("names") == "measured"
    assert set(states.values()) == {"unknown"}
    assert {c.check: c.available for c in found.can_measure}["loss"] is None
    assert [f.signal for f in found.findings] == ["caption_missing", "caption_empty"]
    assert [(c.epoch, c.step) for c in found.checkpoints] == [(None, 500), (None, 1000)]
    assert found.run.trainer.name == "AI Toolkit" and found.run.seed is None
    text = found.model_dump_json()
    for secret in (str(tmp_path), "zxq", "made-up-person", "base", ".png", "photos"):
        assert secret not in text
    out = check_evaluation(found, {"d1": tmp_path / "photos"})
    assert out["stale"] == 0


def test_the_review_example_changes_nothing_and_can_be_undone():
    space = runpy.run_path(str(EXAMPLES / "evaluation_review.py"))
    before = dict(space["FROZEN"])
    out = space["example"]()
    by = {s["step"]: s for s in out["steps"]}
    assert by["undone"]["next_freeze"] == by["three accepted"]["next_freeze"] != []
    assert by["mask declined"]["next_freeze"] == []
    # A high loss alone and a finding about a changed caption never become work.
    assert {w["proposal"] for w in by["undone"]["next_freeze"]} == {"add_mask"}
    assert space["FROZEN"] == before
    assert hashlib.sha256(b"picture 1").hexdigest() == before[11][0]


def test_the_review_example_keeps_two_items_with_one_picture_apart():
    space = runpy.run_path(str(EXAMPLES / "evaluation_review.py"))
    frozen = space["FROZEN"]
    twin = (frozen[13][0], space["sha"]("another caption"), None)
    evaluation = parse(space["FILE"].read_bytes())
    for order in (frozen | {15: twin}, {15: twin} | frozen):
        rows = {r["signal"]: r for r in space["Review"](evaluation, order).rows()}
        assert (rows["no_mask"]["items"], rows["no_mask"]["state"]) == ([13], "current")


def test_every_field_check_signal_and_proposal_is_documented():
    text = (ROOT / "docs" / "evaluation-file.md").read_text("utf-8")
    parts = [
        x
        for x in vars(evaluation_file).values()
        if isinstance(x, type) and issubclass(x, BaseModel) and x is not BaseModel
    ]
    names = {n for x in parts for n in x.model_fields}
    names |= set(evaluation_file.CHECKS) | set(CHECK_OF) | PROPOSALS
    assert sorted(n for n in names if f"`{n}`" not in text) == []
