"""The commit of ComfyUI's checkout in full-quality plans and records."""

import json
import subprocess

import pytest
from comfy_fake import finish, make_lab

from fizgig_mcp import comfy_commit

ARGS = dict(
    profile="moss-full",
    loras=["set/subjecta-000001.safetensors"],
    prompts=[dict(text="photo of subjecta")],
    seeds=[11],
)


def git(folder, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", "-C", str(folder), *identity, "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    return done.stdout.strip()


def commit(folder):
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "x")
    return git(folder, "rev-parse", "HEAD")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr("fizgig_mcp.jobs.time.sleep", lambda _: None)
    return make_lab(tmp_path, monkeypatch)


@pytest.fixture
def checkout(lab):
    """The fake ComfyUI folder around the LoRA root, as a git checkout."""
    folder = lab[3].parent
    (folder / "comfyui_version.py").write_text(
        '__version__ = "0.49.0"\n', encoding="utf-8"
    )
    (folder / "output").mkdir()
    (folder / "output" / "placeholder").write_text("", encoding="utf-8")
    git(folder, "init", "-q")
    return folder, commit(folder)


def shown(plan):
    return plan["comfyui_commit"], plan["comfyui_dirty"]


def test_plan_and_record_show_the_commit(lab, checkout):
    w, (folder, head) = lab[2], checkout
    p = w.plan_full_quality_test(**ARGS)
    assert shown(p) == (head[:12], False)
    assert str(folder) not in json.dumps(p)
    assert shown(finish(w, p["plan_id"])["plan"]) == (head[:12], False)


def test_changed_code_is_dirty_and_changed_output_is_not(lab, checkout):
    w, (folder, head) = lab[2], checkout
    (folder / "output" / "placeholder").unlink()
    assert shown(w.plan_full_quality_test(**ARGS)) == (head[:12], False)
    (folder / "comfyui_version.py").write_text(
        '__version__ = "0.49.0"  # edited\n', encoding="utf-8"
    )
    assert shown(w.plan_full_quality_test(**ARGS)) == (head[:12], True)


def test_a_new_commit_does_not_void_the_plan(lab, checkout):
    w, (folder, _) = lab[2], checkout
    p = w.plan_full_quality_test(**ARGS)
    (folder / "node.py").write_text("", encoding="utf-8")
    head = commit(folder)
    r = finish(w, p["plan_id"])
    assert r["state"] == "complete" and shown(r["plan"]) == (head[:12], False)


def test_no_checkout_is_unknown(lab):
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == ("unknown", None)


def test_another_repository_around_the_loras_is_unknown(lab):
    folder = lab[3].parent
    git(folder, "init", "-q")
    commit(folder)
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == ("unknown", None)


def test_a_checkout_of_another_version_is_unknown(lab, checkout):
    folder, _ = checkout
    (folder / "comfyui_version.py").write_text(
        '__version__ = "0.50.0"\n', encoding="utf-8"
    )
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == ("unknown", None)


def test_a_copy_inside_another_repository_is_unknown(lab, tmp_path):
    (lab[3].parent / "comfyui_version.py").write_text(
        '__version__ = "0.49.0"\n', encoding="utf-8"
    )
    git(tmp_path, "init", "-q")
    commit(tmp_path)
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == ("unknown", None)


def test_git_cannot_read_the_servers_stdin(lab, checkout, monkeypatch):
    run, stdins = subprocess.run, []

    def spy(*args, **kwargs):
        stdins.append(kwargs.get("stdin"))
        return run(*args, **kwargs)

    monkeypatch.setattr(comfy_commit.subprocess, "run", spy)
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == (checkout[1][:12], False)
    assert stdins and set(stdins) == {subprocess.DEVNULL}


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.TimeoutExpired("git", 1)]
)
def test_git_missing_or_slow_never_fails_the_plan(lab, checkout, monkeypatch, error):
    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(comfy_commit.subprocess, "run", broken)
    assert shown(lab[2].plan_full_quality_test(**ARGS)) == ("unknown", None)
