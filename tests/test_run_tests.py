"""scripts/run_tests.py: which files it runs. A lost test file must not look like a pass."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_tests  # noqa: E402


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    for name in ("tests/test_a.py", "tests/more/test_b.py", "tests/helper.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for args in (["init", "-q"], ["add", "."]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)
    monkeypatch.setattr(run_tests, "ROOT", tmp_path)
    return tmp_path / "tests"


def test_nested_and_new_files_are_found(checkout):
    (checkout / "test_new.py").touch()
    names = [f.name for f in run_tests.discover()]
    assert sorted(names) == ["test_a.py", "test_b.py", "test_new.py"]


def test_a_missing_tracked_file_stops_the_run(checkout):
    (checkout / "more" / "test_b.py").unlink()
    with pytest.raises(SystemExit, match="tests/more/test_b.py"):
        run_tests.discover()


def test_an_empty_folder_stops_the_run(checkout):
    subprocess.run(["git", "-C", str(checkout), "rm", "-rqf", "."], check=True)
    with pytest.raises(SystemExit, match="No test files"):
        run_tests.discover()
