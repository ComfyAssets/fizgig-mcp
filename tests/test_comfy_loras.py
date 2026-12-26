"""plan_comfy_loras: verified copies into ComfyUI's LoRA folder and LoRA Manager triggers."""

import hashlib
import json

import pytest
from comfy_fake import finish, make_lab

import fizgig_mcp.comfy_loras as comfy_loras
from fizgig_mcp.client import Problem

SUB = "Family/subjecta-v1"
WORDS = ["subjecta"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda _: None)
    f, comfy, w, loras = make_lab(tmp_path, monkeypatch)
    (f.root / "subject-000001.safetensors").write_bytes(b"epoch one")
    (f.root / "subject-000002.safetensors").write_bytes(b"epoch two")
    return f, comfy, w, loras


def checkpoints(w):
    run = w.list_runs()["runs"][0]["run"]
    return [x["checkpoint"] for x in w.list_checkpoints(run=run)["items"]]


def plan(w, **changes):
    args = dict(checkpoints=checkpoints(w), subfolder=SUB)
    return w.plan_comfy_loras(**{**args, **changes})


def left_over(loras):
    return [p.name for p in loras.rglob("*") if p.name.endswith(".tmp")]


def test_plan_counts_and_writes_nothing(lab):
    f, comfy, w, loras = lab
    p = plan(w, trigger_words=WORDS)
    assert (p["files"], p["to_copy"], p["already_there"]) == (2, 2, 0)
    assert p["bytes"] == 18 and p["trigger_words"] == WORDS and p["enabled"]
    text = json.dumps(p)
    assert str(loras) not in text and str(f.root) not in text
    assert not (loras / "Family").exists() and not comfy.calls and not f.posts


def test_copies_are_verified_and_reported_as_counts(lab):
    f, comfy, w, loras = lab
    p = plan(w)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and r["completed"] == r["total"] == 2
    assert (r["copied"], r["already_there"]) == (2, 0)
    for n, body in ((1, b"epoch one"), (2, b"epoch two")):
        assert (loras / SUB / f"subject-00000{n}.safetensors").read_bytes() == body
    text = json.dumps(r)
    assert str(loras) not in text and str(f.root) not in text
    assert not left_over(loras) and not comfy.calls
    assert w.run_experiment(p["plan_id"]) == r
    assert w.list_experiments(operation="comfy_loras")["experiments"][0][
        "progress"
    ] == dict(unit="files", completed=2, planned=2)


def test_a_copied_checkpoint_can_be_rendered_by_handle(lab):
    _, comfy, w, _ = lab
    finish(w, plan(w)["plan_id"])
    args = dict(profile="moss-full", prompts=[dict(text="subjecta")], seeds=[3])
    ck = checkpoints(w)[1]
    r = finish(w, w.plan_full_quality_test(loras=[ck], **args)["plan_id"])
    assert r["state"] == "complete"
    sent = comfy.prompts[0]["prompt"]["4"]["inputs"]["lora_name"]
    assert sent == f"{SUB}/subject-000002.safetensors"
    assert r["plan"]["loras"][0]["epoch"] == 2


def test_a_changed_copy_is_not_rendered_by_handle(lab):
    _, _, w, loras = lab
    finish(w, plan(w)["plan_id"])
    (loras / SUB / "subject-000001.safetensors").write_bytes(b"other")
    with pytest.raises(Problem, match="no longer matches"):
        w.plan_full_quality_test(
            "moss-full", checkpoints(w)[:1], [dict(text="subjecta")], [3]
        )


def test_a_copy_shadowed_by_an_earlier_root_is_not_rendered(lab, monkeypatch, tmp_path):
    # ComfyUI loads the first folder that has the name, so another file there would win.
    _, _, w, loras = lab
    first = tmp_path / "first"
    monkeypatch.setenv("FIZGIG_COMFY_LORAS", json.dumps([str(first), str(loras)]))
    (first / SUB).mkdir(parents=True)
    finish(w, plan(w, root=1)["plan_id"])
    (first / SUB / "subject-000002.safetensors").write_bytes(b"other")
    with pytest.raises(Problem, match="more than one"):
        w.plan_full_quality_test(
            "moss-full", checkpoints(w)[1:], [dict(text="subjecta")], [3]
        )


def test_an_identical_file_is_kept_and_a_different_one_refused(lab):
    _, _, w, loras = lab
    target = loras / SUB / "subject-000001.safetensors"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"epoch one")
    before = target.stat()
    p = plan(w)
    assert (p["to_copy"], p["already_there"]) == (1, 1)
    r = finish(w, p["plan_id"])
    assert (r["copied"], r["already_there"], r["completed"]) == (1, 1, 2)
    assert target.stat().st_ino == before.st_ino
    target.write_bytes(b"different")
    with pytest.raises(Problem, match="different file"):
        plan(w)
    assert target.read_bytes() == b"different"


def test_a_collision_after_the_checks_is_never_overwritten(lab, monkeypatch):
    _, _, w, loras = lab
    p = plan(w)
    real = comfy_loras.os.link

    def raced(src, dst, **kw):
        dst.write_bytes(b"someone else's")
        return real(src, dst, **kw)

    monkeypatch.setattr(comfy_loras.os, "link", raced)
    r = finish(w, p["plan_id"])
    assert r["state"] == "failed" and r["copied"] == 0
    target = loras / SUB / "subject-000001.safetensors"
    assert target.read_bytes() == b"someone else's" and not left_over(loras)


def test_a_bad_copy_is_removed_and_earlier_ones_kept(lab, monkeypatch):
    _, _, w, loras = lab
    p = plan(w)
    real, calls = comfy_loras.shutil.copyfile, []

    def second_fails(src, dst):
        calls.append(src)
        real(src, dst)
        if len(calls) == 2:
            dst.write_bytes(b"corrupt")

    monkeypatch.setattr(comfy_loras.shutil, "copyfile", second_fails)
    r = finish(w, p["plan_id"])
    assert r["state"] == "partial" and r["copied"] == 1
    assert [x.name for x in (loras / SUB).iterdir()] == ["subject-000001.safetensors"]


def test_a_full_disk_is_refused_before_writing(lab, monkeypatch):
    _, _, w, loras = lab
    monkeypatch.setattr(comfy_loras, "free_bytes", lambda _: 5)
    with pytest.raises(Problem, match="space"):
        plan(w)


@pytest.mark.parametrize(
    "sub",
    ["../out", "/abs", "a/../b", ".hidden", "a//b", "a\\b", "", "a/", "a/b/c/d/e"],
)
def test_subfolders_stay_inside_the_root(lab, sub):
    with pytest.raises(Problem, match="subfolder"):
        plan(lab[2], subfolder=sub)


def test_a_linked_subfolder_is_refused(lab, tmp_path):
    _, _, w, loras = lab
    (tmp_path / "elsewhere").mkdir()
    (loras / "Family").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(Problem, match="link"):
        plan(w)


def test_a_folder_linked_after_the_preview_is_refused(lab, tmp_path):
    _, _, w, loras = lab
    p = plan(w)
    (tmp_path / "elsewhere").mkdir()
    (loras / "Family").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(Problem, match="link"):
        w.run_experiment(p["plan_id"])
    assert not list((tmp_path / "elsewhere").iterdir())


@pytest.mark.parametrize("value", ["[]", None])
def test_the_allow_list_is_required(lab, monkeypatch, value):
    _, _, w, _ = lab
    if value is None:
        monkeypatch.delenv("FIZGIG_COMFY_LORAS")
    else:
        monkeypatch.setenv("FIZGIG_COMFY_LORAS", value)
    with pytest.raises(Problem, match="FIZGIG_COMFY_LORAS"):
        plan(w)


def test_a_root_must_exist_and_be_chosen_by_position(lab, monkeypatch, tmp_path):
    _, _, w, loras = lab
    with pytest.raises(Problem, match="root"):
        plan(w, root=1)
    monkeypatch.setenv("FIZGIG_COMFY_LORAS", json.dumps([str(tmp_path / "gone")]))
    with pytest.raises(Problem, match="folder"):
        plan(w)


def test_copying_needs_the_comfy_grant(lab):
    _, _, w, loras = lab
    w.enabled = {"settings"}
    with pytest.raises(Problem, match="FIZGIG_ENABLE"):
        w.run_experiment(plan(w)["plan_id"])
    assert not (loras / "Family").exists()


def test_copying_works_while_fizgig_trains(lab):
    f, _, w, _ = lab
    f.run_state.update(running=True, state="running")
    assert finish(w, plan(w)["plan_id"])["state"] == "complete"


def test_a_checkpoint_changed_after_the_preview_is_refused(lab):
    f, _, w, loras = lab
    p = plan(w)
    (f.root / "subject-000001.safetensors").write_bytes(b"retrained")
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(p["plan_id"])
    assert not (loras / "Family").exists()


# -- LoRA Manager


def path_of(loras, n):
    return (loras / SUB / f"subject-00000{n}.safetensors").as_posix()


def test_triggers_are_set_after_a_scan_and_read_back(lab):
    _, comfy, w, loras = lab
    r = finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    assert r["state"] == "complete" and r["triggers_set"] == 2
    assert comfy.scans == [SUB]
    assert comfy.saves == [
        dict(file_path=path_of(loras, n), civitai=dict(trainedWords=WORDS))
        for n in (1, 2)
    ]
    order = [p for _, p in comfy.calls]
    assert order.index("/api/lm/loras/scan") < order.index("/api/lm/loras/metadata")


def test_the_record_lists_the_words_read_back(lab):
    _, comfy, w, loras = lab
    finish(w, plan(w)["plan_id"])
    comfy.words = {path_of(loras, 1): ["mine", "other"]}
    r = finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    assert r["trigger_words_read"] == [
        dict(name="subject-000001.safetensors", trigger_words=["mine", "other"]),
        dict(name="subject-000002.safetensors", trigger_words=WORDS),
    ]


def test_words_that_were_not_stored_are_not_listed_as_set(lab):
    _, comfy, w, _ = lab
    comfy.fault = "save_silent"
    r = finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    assert r["trigger_words_read"] == [
        dict(name="subject-000001.safetensors", trigger_words=[])
    ]


def test_trigger_words_can_be_read_by_name_or_handle(lab):
    f, comfy, w, loras = lab
    finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    comfy.calls.clear()
    name = f"{SUB}/subject-000001.safetensors"
    r = w.list_render_profiles(loras=[name, checkpoints(w)[1]])
    assert r["loras"] == [
        dict(name="subject-000001.safetensors", trigger_words=WORDS),
        dict(name="subject-000002.safetensors", trigger_words=WORDS),
    ]
    assert not [m for m, _ in comfy.calls if m != "GET"]
    assert str(loras) not in json.dumps(r) and str(f.root) not in json.dumps(r)
    assert "loras" not in w.list_render_profiles()


@pytest.mark.parametrize("fault", ["down", "no_manager"])
def test_unreadable_trigger_words_are_null_with_a_reason(lab, fault):
    _, comfy, w, _ = lab
    comfy.fault = fault
    [row] = w.list_render_profiles(loras=["set/subjecta-000001.safetensors"])["loras"]
    assert row["trigger_words"] is None and row["detail"]


@pytest.mark.parametrize(
    "name", ["../x.safetensors", "/x.safetensors", "gone.safetensors"]
)
def test_trigger_words_are_read_only_for_allowed_loras(lab, name):
    _, comfy, w, _ = lab
    with pytest.raises(Problem, match="LoRA"):
        w.list_render_profiles(loras=[name])
    assert not [p for _, p in comfy.calls if "/lm/" in p]


def test_other_trigger_words_are_kept(lab):
    _, comfy, w, loras = lab
    finish(w, plan(w)["plan_id"])
    comfy.words = {path_of(loras, 1): ["mine"], path_of(loras, 2): WORDS}
    r = finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    assert r["state"] == "partial" and not comfy.saves
    assert (r["triggers_set"], r["triggers_kept"]) == (1, 1)
    assert comfy.words[path_of(loras, 1)] == ["mine"]


@pytest.mark.parametrize(
    ("fault", "sent"),
    [("no_manager", 0), ("save_error", 1), ("save_lost", 1), ("save_silent", 1)],
)
def test_a_lora_manager_failure_keeps_the_verified_copies(lab, fault, sent):
    _, comfy, w, loras = lab
    comfy.fault = fault
    p = plan(w, trigger_words=WORDS)
    r = finish(w, p["plan_id"])
    assert r["state"] == "partial" and r["copied"] == 2 and r["triggers_set"] == 0
    assert len(comfy.saves) == sent and "trigger" in r["detail"].lower()
    assert str(loras) not in json.dumps(r) and "/x/y" not in json.dumps(r)
    for n, body in ((1, b"epoch one"), (2, b"epoch two")):
        data = open(path_of(loras, n), "rb").read()
        assert hashlib.sha256(data).digest() == hashlib.sha256(body).digest()
    assert w.run_experiment(p["plan_id"]) == r and len(comfy.saves) == sent


def test_comfyui_down_keeps_the_copies(lab):
    _, comfy, w, _ = lab
    comfy.fault = "down"
    r = finish(w, plan(w, trigger_words=WORDS)["plan_id"])
    assert r["state"] == "partial" and r["copied"] == 2
