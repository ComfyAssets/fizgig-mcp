"""score_two_subjects with a mocked face helper. Synthetic folders and numbers only."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import test_royale
from platform_marks import child_environment

from fizgig_mcp import face_scoring
from fizgig_mcp.client import Problem
from fizgig_mcp.face_scoring import HELPER, ImageSet, Subject, timeout_for

tour = test_royale.tour

PROMPTS = "photo of aaa1, a man, and bbb2, a woman\nphoto of a man and a woman"
TRIGGERS = dict(FAMILY_DOP_TRIGGER="aaa1", FAMILY_DOP_TRIGGER2="bbb2")
KREA = dict(FAMILY_TURBO_STRENGTH="0.7", SAMPLE_STEPS="10", SAMPLE_CFG_SCALE="1.0")


class Helper:
    """Stands in for subprocess.run: records the request, answers like faces_helper.py."""

    def __init__(self):
        self.requests = []
        self.faces = {}  # key -> faces; default two clean faces
        self.reply = None  # replace the whole reply
        self.code = 0
        self.stdout = None
        self.raise_ = None

    def __call__(self, cmd, **kw):
        self.cmd, self.kw = cmd, kw
        if self.raise_:
            raise self.raise_
        request = json.loads(kw["input"])
        self.requests.append(request)
        if self.stdout is not None:
            return subprocess.CompletedProcess(cmd, self.code, self.stdout, "")
        reply = self.reply or dict(
            ok=True,
            embedder="adaface",
            thresholds=dict(match=0.42, borderline=0.36),
            subjects=[
                dict(
                    references=len(s["references"]),
                    reference_faces=len(s["references"]),
                    own_median=0.8,
                )
                for s in request["subjects"]
            ],
            cross_similarity=0.05,
            images={
                i["key"]: dict(faces=self.faces.get(i["key"], [[0.7, 0.1], [0.1, 0.6]]))
                for i in request["images"]
            },
        )
        return subprocess.CompletedProcess(cmd, self.code, json.dumps(reply), "noise")


@pytest.fixture
def scoring(tour, tmp_path, monkeypatch):
    f, w, run = tour
    renders = tmp_path / "renders"
    for name in ("a", "b", "couples", "plain"):
        (renders / name).mkdir(parents=True)
    for name in ("a", "b"):
        for i in range(3):
            (renders / name / f"{i}.png").write_bytes(b"x")
        (renders / name / "0-masklabel.png").write_bytes(b"x")
    for i in range(4):
        (renders / "couples" / f"c{i}.png").write_bytes(b"x")
    (renders / "couples" / "notes.txt").write_text("x", encoding="utf-8")
    (renders / "plain" / "p0.png").write_bytes(b"x")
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
    return w, run, renders, helper, f


def subjects(renders):
    return [
        Subject(name="A", references=str(renders / "a")),
        Subject(name="B", references=str(renders / "b")),
    ]


def sets(renders, **kw):
    return [
        ImageSet(id="couple", folder=str(renders / "couples"), role="both", **kw),
        ImageSet(id="solo", folder=str(renders / "plain"), role="none"),
    ]


def with_values(w, monkeypatch, values):
    real = w.api

    def request(route, *args, **kwargs):
        out = real(route, *args, **kwargs)
        if route == "runs":
            for r in out["runs"]:
                r["values"] = {**r.get("values", {}), **values}
        return out

    monkeypatch.setattr(w, "api", request)


def test_scores_sets_without_paths_or_names(scoring):
    w, run, renders, helper, _ = scoring
    helper.faces = {}
    out = w.score_two_subjects(subjects(renders), sets(renders))
    request = helper.requests[0]
    assert request["pad"] == 0.15 and request["min_face"] == 40
    assert [len(s["references"]) for s in request["subjects"]] == [3, 3]
    assert len(request["images"]) == 5
    assert helper.cmd[1] == "-I" and helper.cmd[2] == str(HELPER)
    assert helper.kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert "FIZGIG_PASSWORD" not in helper.kw["env"]
    couple, solo = out["sets"]
    assert couple["id"] == "couple" and couple["both"]["images"] == 4
    assert couple["both"]["A"]["mean"] == 0.7 and couple["both"]["B"]["mean"] == 0.6
    assert solo["none"]["A"]["max"] == 0.7 and solo["none"]["flags"]["bleed"] == 1
    assert out["subjects"][0]["own_median"] == 0.8
    assert out["cross_similarity"] == 0.05
    assert out["flagged_total"] == 1 and out["flagged"][0]["image"].startswith(
        "solo:img-"
    )
    text = json.dumps(out)
    for leak in (str(renders), "c0.png", "p0", "masklabel"):
        assert leak not in text


def test_swap_and_blend_are_flagged(scoring):
    w, run, renders, helper, _ = scoring
    out = w.score_two_subjects(subjects(renders), sets(renders)[:1], per_image=True)
    keys = [r["image"] for r in out["per_image"]]
    helper.faces = {
        keys[0]: [[0.30, 0.70], [0.45, 0.75]],
        keys[1]: [[0.6, 0.5], [0.1, 0.7]],
    }
    out = w.score_two_subjects(subjects(renders), sets(renders)[:1])
    flags = out["sets"][0]["both"]["flags"]
    assert flags["swap"] == 1 and flags["blend"] == 2


def test_pattern_filters_names(scoring):
    w, run, renders, helper, _ = scoring
    w.score_two_subjects(subjects(renders), sets(renders, pattern="c[01].png")[:1])
    assert len(helper.requests[0]["images"]) == 2


@pytest.mark.parametrize("where", ["outside", "dotdot", "relative", "link", "missing"])
def test_folders_outside_the_roots_are_refused(scoring, tmp_path, where):
    w, run, renders, helper, _ = scoring
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "x.png").write_bytes(b"x")
    link = renders / "link"
    link.symlink_to(outside, target_is_directory=True)
    folder = dict(
        outside=str(outside),
        dotdot=str(renders / "a" / ".." / ".." / "elsewhere"),
        relative="renders/a",
        link=str(link),
        missing=str(renders / "nope"),
    )[where]
    bad = [Subject(name="A", references=folder), subjects(renders)[1]]
    with pytest.raises(Problem):
        w.score_two_subjects(bad, sets(renders))
    with pytest.raises(Problem):
        w.score_two_subjects(
            subjects(renders), [ImageSet(id="x", folder=folder, role="both")]
        )
    assert not helper.requests


def test_symlinked_pictures_are_skipped(scoring, tmp_path):
    w, run, renders, helper, _ = scoring
    target = tmp_path / "secret.png"
    target.write_bytes(b"x")
    (renders / "couples" / "zz.png").symlink_to(target)
    w.score_two_subjects(subjects(renders), sets(renders)[:1])
    assert len(helper.requests[0]["images"]) == 4


def test_library_and_dataset_roots_are_accepted(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    monkeypatch.setenv("FIZGIG_RENDERS", "[]")
    with pytest.raises(Problem, match="outside"):
        w.score_two_subjects(subjects(renders), sets(renders))
    monkeypatch.setenv("FIZGIG_DATASETS", json.dumps([str(renders)]))
    assert w.score_two_subjects(subjects(renders), sets(renders))["scored"] == 5


def test_image_cap(scoring):
    w, run, renders, helper, _ = scoring
    with pytest.raises(Problem, match="max_images"):
        w.score_two_subjects(subjects(renders), sets(renders), max_images=4)
    assert not helper.requests


def test_reference_cap(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    monkeypatch.setattr(face_scoring, "MAX_REFERENCES", 2)
    with pytest.raises(Problem, match="more than 2"):
        w.score_two_subjects(subjects(renders), sets(renders))


def test_input_checks(scoring):
    w, run, renders, helper, _ = scoring
    with pytest.raises(Problem, match="image sets, a run"):
        w.score_two_subjects(subjects(renders))
    with pytest.raises(Problem, match="need a run"):
        w.score_two_subjects(subjects(renders), sets(renders), epochs=[1])
    same = [subjects(renders)[0], subjects(renders)[0]]
    with pytest.raises(Problem, match="different names"):
        w.score_two_subjects(same, sets(renders))
    reserved = [
        Subject(name="images", references=str(renders / "a")),
        subjects(renders)[1],
    ]
    with pytest.raises(Problem, match="cannot be images"):
        w.score_two_subjects(reserved, sets(renders))
    twice = [sets(renders)[0], sets(renders)[0]]
    with pytest.raises(Problem, match="own id"):
        w.score_two_subjects(subjects(renders), twice)
    empty = [
        ImageSet(id="x", folder=str(renders / "couples"), pattern="*.jpg", role="both")
    ]
    with pytest.raises(Problem, match="No pictures matched"):
        w.score_two_subjects(subjects(renders), empty)


def test_python_unset(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    monkeypatch.delenv("FIZGIG_PYTHON")
    with pytest.raises(Problem, match="set FIZGIG_PYTHON"):
        w.score_two_subjects(subjects(renders), sets(renders))


def test_python_not_executable(scoring, tmp_path, monkeypatch):
    w, run, renders, helper, _ = scoring
    plain = tmp_path / "plain-file"
    plain.write_text("", encoding="utf-8")
    monkeypatch.setenv("FIZGIG_PYTHON", str(plain))
    with pytest.raises(Problem, match="not an executable"):
        w.score_two_subjects(subjects(renders), sets(renders))


def test_source_must_hold_face_utils(scoring, tmp_path, monkeypatch):
    w, run, renders, helper, _ = scoring
    monkeypatch.setenv("FIZGIG_SOURCE", str(tmp_path / "nowhere"))
    with pytest.raises(Problem, match="FIZGIG_SOURCE"):
        w.score_two_subjects(subjects(renders), sets(renders))
    monkeypatch.setenv("FIZGIG_SOURCE", str(tmp_path / "src"))
    w.score_two_subjects(subjects(renders), sets(renders))
    assert helper.requests[0]["source"] == str(tmp_path / "src")


def test_timeout(scoring):
    w, run, renders, helper, _ = scoring
    helper.raise_ = subprocess.TimeoutExpired("python", 1)
    with pytest.raises(Problem, match="longer than"):
        w.score_two_subjects(subjects(renders), sets(renders))


def test_timeout_scales_and_is_capped():
    assert timeout_for(10) < timeout_for(100) <= face_scoring.TIMEOUT_MAX
    assert timeout_for(10**6) == face_scoring.TIMEOUT_MAX


def test_start_failure(scoring):
    w, run, renders, helper, _ = scoring
    helper.raise_ = OSError("no such file")
    with pytest.raises(Problem, match="could not be started"):
        w.score_two_subjects(subjects(renders), sets(renders))


@pytest.mark.parametrize(
    ("code", "stdout", "message"),
    [
        (2, '{"ok": false, "error": "fizgig_import"}', "could not load"),
        (2, '{"ok": false, "error": "no_reference_faces"}', "No face was found"),
        (2, '{"ok": false, "error": "/secret/path"}', r"failed \(exit 2\)"),
        (1, "Traceback /home/x/secret.py", "without a readable reply"),
        (0, "[1, 2]", "without a readable reply"),
        (0, '{"ok": true}', "malformed"),
        (
            0,
            json.dumps(
                dict(
                    ok=True,
                    thresholds=dict(match=0.42, borderline=0.36),
                    subjects=[dict(references=1, reference_faces=1, own_median=None)],
                    cross_similarity=0.1,
                    images={},
                )
            ),
            "malformed",
        ),
    ],
)
def test_helper_failures(scoring, code, stdout, message):
    w, run, renders, helper, _ = scoring
    helper.code, helper.stdout = code, stdout
    with pytest.raises(Problem, match=message) as e:
        w.score_two_subjects(subjects(renders), sets(renders))
    assert "/secret" not in str(e.value) and "/home" not in str(e.value)


def test_bad_face_numbers_are_malformed(scoring):
    w, run, renders, helper, _ = scoring
    out = w.score_two_subjects(subjects(renders), sets(renders)[1:], per_image=True)
    helper.faces = {out["per_image"][0]["image"]: [[5.0, 0.1]]}
    with pytest.raises(Problem, match="malformed"):
        w.score_two_subjects(subjects(renders), sets(renders)[1:])


def test_unreadable_images_are_counted(scoring):
    w, run, renders, helper, _ = scoring
    out = w.score_two_subjects(subjects(renders), sets(renders)[1:], per_image=True)
    key = out["per_image"][0]["image"]
    good = helper.requests[-1]
    reply = json.loads(helper(["x"], input=json.dumps(good)).stdout)
    reply["images"][key] = dict(error="unreadable")
    helper.reply = reply
    out = w.score_two_subjects(subjects(renders), sets(renders)[1:])
    assert out["unreadable"] == 1 and out["scored"] == 0


def test_run_previews_by_epoch_with_turbo_block(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    with_values(w, monkeypatch, dict(SAMPLE_PROMPT=PROMPTS, **TRIGGERS, **KREA))
    helper.faces = {"e2-p1-s124": [[0.8, 0.1]]}
    out = w.score_two_subjects(subjects(renders), run=run)
    previews = out["previews"]
    assert previews["prompts"] == [
        dict(index=0, role="both"),
        dict(index=1, role="none"),
    ]
    assert [e["epoch"] for e in previews["epochs"]] == [1, 2, 3, 4]
    e2 = previews["epochs"][1]
    assert e2["both"]["images"] == 1 and e2["none"]["flags"]["bleed"] == 1
    q = previews["preview_quality"]
    assert q["turbo"] is True and q["turbo_strength"] == 0.7 and not q["conclusive"]
    assert "Turbo" in out["interpretation"]
    assert out["sets"] == []
    assert "subject_e" not in json.dumps(out)


def test_run_previews_epoch_filter_and_roles(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    with_values(w, monkeypatch, dict(SAMPLE_PROMPT=PROMPTS, **TRIGGERS))
    out = w.score_two_subjects(subjects(renders), run=run, epochs=[3])
    assert [e["epoch"] for e in out["previews"]["epochs"]] == [3]
    assert len(helper.requests[-1]["images"]) == 2
    out = w.score_two_subjects(
        subjects(renders), run=run, preview_roles=["skip", "none"]
    )
    assert len(helper.requests[-1]["images"]) == 4
    assert all(e["both"] is None for e in out["previews"]["epochs"])
    assert out["previews"]["preview_quality"]["turbo"] is None


def test_run_previews_need_roles_without_two_triggers(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    with_values(w, monkeypatch, dict(SAMPLE_PROMPT=PROMPTS))
    with pytest.raises(Problem, match="preview_roles"):
        w.score_two_subjects(subjects(renders), run=run)
    with pytest.raises(Problem, match="one role for each"):
        w.score_two_subjects(subjects(renders), run=run, preview_roles=["both"])


def test_single_trigger_prompts_are_skipped(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    with_values(
        w, monkeypatch, dict(SAMPLE_PROMPT="photo of aaa1\nphoto of bbb2", **TRIGGERS)
    )
    with pytest.raises(Problem, match="No pictures matched"):
        w.score_two_subjects(subjects(renders), run=run)


def test_tool_is_registered_read_only(scoring):
    from fizgig_mcp.server import TOOLS, WRITES

    assert "score_two_subjects" in TOOLS and "score_two_subjects" not in WRITES


def test_tool_arguments_validate_as_json(scoring):
    w, run, renders, helper, _ = scoring
    from pydantic import ValidationError

    from fizgig_mcp.server import build

    build(w)  # schema builds
    import inspect

    from pydantic import ConfigDict, create_model

    fields = {
        p.name: (
            p.annotation,
            ... if p.default == inspect.Parameter.empty else p.default,
        )
        for p in inspect.signature(w.score_two_subjects).parameters.values()
    }
    model = create_model(
        "score", __config__=ConfigDict(extra="forbid", strict=True), **fields
    )
    good = dict(
        subjects=[
            dict(name="A", references=str(renders / "a")),
            dict(name="B", references=str(renders / "b")),
        ],
        images=[dict(id="c", folder=str(renders / "couples"), role="both")],
    )
    args = model.model_validate(good)
    # The server calls the tool with model_dump(): nested models arrive as dicts.
    out = w.score_two_subjects(**args.model_dump())
    assert out["sets"][0]["id"] == "c" and out["subjects"][1]["name"] == "B"
    for bad in (
        dict(good, subjects=good["subjects"][:1]),
        dict(good, images=[dict(id="c", folder="x", role="both", pattern="../*")]),
        dict(good, images=[dict(id="bad id", folder="x", role="both")]),
        dict(good, max_images=401),
        dict(good, extra=1),
    ):
        with pytest.raises(ValidationError):
            model.model_validate(bad)


def test_helper_imports_nothing_from_the_package():
    tree = ast.parse(HELPER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not (node.module or "").startswith("fizgig_mcp")
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("fizgig_mcp") for a in node.names)


def run_real_helper(request, cwd):
    return subprocess.run(
        [sys.executable, "-I", str(HELPER)],
        input=request,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        cwd=cwd,
        env=child_environment(),
        check=False,
    )


def test_real_helper_rejects_a_bad_request(tmp_path):
    done = run_real_helper("not json", tmp_path)
    assert done.returncode == 2
    assert json.loads(done.stdout) == dict(ok=False, error="bad_request")


def test_real_helper_reports_a_missing_fizgig(tmp_path):
    request = json.dumps(dict(source=str(tmp_path), subjects=[{}, {}], images=[]))
    done = run_real_helper(request, tmp_path)
    assert done.returncode == 2
    assert json.loads(done.stdout) == dict(ok=False, error="fizgig_import")


def test_reference_photo_files_do_not_open_their_folder(scoring, monkeypatch):
    w, run, renders, helper, _ = scoring
    monkeypatch.setenv("FIZGIG_RENDERS", "[]")
    photo = renders / "ref.png"  # its parent holds every test folder
    photo.write_bytes(b"x")
    monkeypatch.setattr(w, "photos", [photo])
    with pytest.raises(Problem, match="outside"):
        w.score_two_subjects(subjects(renders), sets(renders))
    monkeypatch.setattr(w, "photos", [renders])
    assert w.score_two_subjects(subjects(renders), sets(renders))["scored"] == 5


def test_resumed_run_keeps_one_preview_per_cell(scoring, monkeypatch):
    w, run, renders, helper, f = scoring
    with_values(w, monkeypatch, dict(SAMPLE_PROMPT=PROMPTS, **TRIGGERS))
    sample = next(Path(f.root).rglob("sample"))
    (sample / "subject_e000002_01_20261206090000_124.png").touch()
    w.score_two_subjects(subjects(renders), run=run, epochs=[2])
    sent = helper.requests[-1]["images"]
    assert len(sent) == 2 and len({i["key"] for i in sent}) == 2
    assert any("20261206090000" in i["path"] for i in sent)
