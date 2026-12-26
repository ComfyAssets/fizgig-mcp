"""What the wheel and sdist hold. Built offline with the locked hatchling."""

import io
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_package  # noqa: E402


def build(source, out, *targets):
    done = subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-d", str(out), *targets],
        cwd=source,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert done.returncode == 0, done.stderr


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    """(wheel, sdist) built from this checkout, in a folder with a space in its name."""
    out = tmp_path_factory.mktemp("built packages")
    build(ROOT, out)
    return next(out.glob("*.whl")), next(out.glob("*.tar.gz"))


def test_the_wheel_and_sdist_pass_the_audit(artifacts):
    for archive in artifacts:
        assert audit_package.audit(archive) == []


def test_the_wheel_holds_every_runtime_resource(artifacts):
    names = audit_package.contents(artifacts[0]).keys()
    for page in ("dashboard", "feedback", "caption_review"):
        for suffix in ("html", "css", "js"):
            assert f"fizgig_mcp/{page}.{suffix}" in names
    for name in ("feedback_example.json", "profiles.example.json", "review.js"):
        assert f"fizgig_mcp/{name}" in names


def test_a_wheel_rebuilt_from_the_sdist_is_the_same(artifacts, tmp_path):
    wheel, sdist = artifacts
    with tarfile.open(sdist) as t:
        t.extractall(tmp_path / "source", filter="data")
    build(next((tmp_path / "source").iterdir()), tmp_path / "again", "-t", "wheel")
    again = next((tmp_path / "again").glob("*.whl"))
    assert audit_package.contents(again) == audit_package.contents(wheel)


def test_the_wheel_runs_without_the_checkout(artifacts, tmp_path):
    """Imported from the unpacked wheel in an unrelated folder; pip-style installs are
    checked by hand (see docs/install.md), because they need the network."""
    with zipfile.ZipFile(artifacts[0]) as z:
        z.extractall(tmp_path / "site")
    program = (
        f"import sys; sys.path[:] = [{str(tmp_path / 'site')!r}] + "
        f"[p for p in sys.path if not p.startswith({str(ROOT / 'src')!r})]\n"
        "import fizgig_mcp, fizgig_mcp.server, fizgig_mcp.cli; print(fizgig_mcp.__file__)\n"
        "from fizgig_mcp import review_web\n"
        "[review_web.assets(n) for n in ('dashboard', 'feedback', 'caption_review')]\n"
        "fizgig_mcp.cli.main(['--version'])"
    )
    done = subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert str(tmp_path / "site") in done.stdout and "fizgig-mcp " in done.stdout


@pytest.mark.parametrize(
    "name, text, problem",
    [
        ("PLAN.md", "x", "unexpected file: PLAN.md"),
        ("src/fizgig_mcp/extra.py", "x", "not in git: extra.py"),
        ("docs/install.md", "see PLAN.md", "private file: docs/install.md:1"),
        ("docs/install.md", "\n/home/someone/x", "home path: docs/install.md:2"),
        ("docs/install.md", "https://a:b@example.test", "secret: docs/install.md:1"),
        ("docs/install.md", "Ask Zorblax.", "denied word: docs/install.md:1"),
    ],
)
def test_the_audit_finds_what_must_not_ship(artifacts, tmp_path, name, text, problem):
    files = {**audit_package.contents(artifacts[1]), name: text.encode()}
    bad = tmp_path / "fizgig_mcp-0.tar.gz"
    with tarfile.open(bad, "w:gz") as t:
        for member, data in files.items():
            info = tarfile.TarInfo("fizgig_mcp-0/" + member)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    assert audit_package.audit(bad, ["zorblax"]) == [problem]


def test_the_audit_finds_an_untracked_file_that_was_built_in(tmp_path, monkeypatch):
    """A local JSON file inside the package folder is packaged like any other."""
    copy = tmp_path / "checkout"
    for name in ("src/fizgig_mcp", "docs", "LICENSES"):
        shutil.copytree(
            ROOT / name, copy / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in (
        "pyproject.toml",
        ".env.example",
        ".gitignore",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
    ):
        shutil.copy(ROOT / name, copy / name)
    for args in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", "-C", str(copy), *args], check=True)
    (copy / "src/fizgig_mcp/profiles.json").write_text("{}", encoding="utf-8")
    build(copy, tmp_path / "out")
    monkeypatch.setattr(audit_package, "ROOT", copy)
    monkeypatch.setattr(audit_package, "PACKAGE", copy / "src/fizgig_mcp")
    for archive in (tmp_path / "out").iterdir():
        assert audit_package.audit(archive) == ["not in git: profiles.json"]


def test_the_audit_finds_a_missing_resource(artifacts, tmp_path):
    bad = tmp_path / "fizgig_mcp-0-py3-none-any.whl"
    with zipfile.ZipFile(bad, "w") as z:
        for name, data in audit_package.contents(artifacts[0]).items():
            if not name.endswith("dashboard.js"):
                z.writestr(name, data)
    assert audit_package.audit(bad) == ["missing: fizgig_mcp/dashboard.js"]
