"""Version parity and the registry draft. Offline: nothing here is published or fetched."""

import json
import re
import tomllib
from pathlib import Path

import jsonschema  # a dependency of the MCP SDK
import pytest

ROOT = Path(__file__).resolve().parents[1]
# https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json, unchanged
SCHEMA = ROOT / "tests" / "schemas" / "mcp-server-2025-12-11.schema.json"
HEADING = r"^## \[(\d+\.\d+\.\d+)\] - (\d{4}-\d{2}-\d{2})$"


def text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def project() -> dict:
    return tomllib.loads(text("pyproject.toml"))["project"]


@pytest.fixture(scope="module")
def entry() -> dict:
    return json.loads(text("server.json"))


def test_the_registry_draft_fits_the_official_schema(entry):
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert entry["$schema"] == schema["$id"]
    validator = jsonschema.Draft7Validator(schema)
    validator.check_schema(schema)
    assert [e.message for e in validator.iter_errors(entry)] == []
    assert list(validator.iter_errors({**entry, "description": "x" * 101}))


def test_one_version_everywhere(project, entry):
    [package] = entry["packages"]
    released = re.findall(HEADING, text("CHANGELOG.md"), re.M)
    assert entry["version"] == package["version"] == project["version"]
    assert released[0][0] == project["version"]


def test_the_changelog_is_in_order(project):
    released = re.findall(HEADING, text("CHANGELOG.md"), re.M)
    versions = [tuple(map(int, v.split("."))) for v, _ in released]
    dates = [day for _, day in released]
    assert versions == sorted(set(versions), reverse=True)
    assert dates == sorted(dates, reverse=True)
    assert text("CHANGELOG.md").index("## [Unreleased]") < text("CHANGELOG.md").index(
        f"## [{project['version']}]"
    )


def test_the_draft_names_this_package_and_proves_its_ownership(project, entry):
    [package] = entry["packages"]
    # The registry compares the namespace with GitHub's own capitals.
    assert entry["name"] == "io.github.ComfyAssets/" + project["name"]
    assert entry["repository"]["url"] == project["urls"]["Repository"]
    assert (package["registryType"], package["identifier"]) == ("pypi", project["name"])
    # PyPI shows this file, and the registry looks for the line there.
    assert f"<!-- mcp-name: {entry['name']} -->" in text(project["readme"])


def test_the_draft_marks_the_password_as_secret(entry):
    [package] = entry["packages"]
    variables = {v["name"]: v for v in package["environmentVariables"]}
    assert variables["FIZGIG_PASSWORD"]["isSecret"] is True
    assert "default" not in variables["FIZGIG_ENABLE"]
    for name in variables:
        assert name in text(".env.example") + text("docs/install.md"), name


def test_nothing_can_be_published_by_accident(project):
    """Remove the classifier and this test at the first approved PyPI release."""
    assert "Private :: Do Not Upload" in project["classifiers"]
    assert project["license"] == "MIT"
    assert text("LICENSE").startswith("MIT License")
