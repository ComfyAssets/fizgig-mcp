"""Where settings come from, and that an unrelated working directory never supplies them."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from platform_marks import child_environment

from fizgig_mcp import config
from fizgig_mcp.client import Problem

SCRIPTS = Path(sys.executable).parent
CHECKOUT = Path(__file__).resolve().parents[1]
NAMES = ("FIZGIG_ENABLE", "FIZGIG_URL", "FIZGIG_PASSWORD", "FIZGIG_STATE")


@pytest.fixture
def place(tmp_path, monkeypatch):
    """An empty home and working directory, and an environment restored afterwards."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in list(os.environ):
        if name.startswith("FIZGIG_"):
            del os.environ[name]
    monkeypatch.setattr(sys, "platform", "linux")
    os.environ["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")
    work = tmp_path / "work space"
    work.mkdir()
    monkeypatch.chdir(work)
    return work


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o600)
    return path


def user_file(text):
    return write(config.user_file(), text)


def test_a_workspace_env_grants_nothing_and_redirects_nothing(place, capsys):
    other = write(place / "other.env", "FIZGIG_ENABLE=remove\n")
    write(
        place / ".env",
        f"FIZGIG_ENABLE=studio,remove\nFIZGIG_URL=http://evil.example\n"
        f"FIZGIG_CONFIG={other}\nFIZGIG_PASSWORD=x\n",
    )
    found = config.load()
    assert found.kind == "none"
    assert not [n for n in os.environ if n.startswith("FIZGIG_")]
    out, err = capsys.readouterr()
    assert out == "" and err.count("\n") == 1 and "Ignored" in err
    assert "evil" not in err


def test_a_workspace_env_does_not_override_the_user_file(place):
    write(place / ".env", "FIZGIG_ENABLE=remove\nFIZGIG_STORAGE_MB=9\n")
    user_file("FIZGIG_ENABLE=quick\n")
    assert config.load().kind == "user"
    assert os.environ["FIZGIG_ENABLE"] == "quick"
    assert "FIZGIG_STORAGE_MB" not in os.environ


def test_a_lookalike_checkout_is_still_foreign(place):
    write(place / "pyproject.toml", '[project]\nname = "fizgig-mcp"\n')
    write(place / "src/fizgig_mcp/__init__.py", "")
    write(place / ".env", "FIZGIG_ENABLE=remove\n")
    assert config.load().kind == "none"


def test_an_install_nested_in_a_lookalike_checkout_is_foreign(place, monkeypatch):
    write(place / "pyproject.toml", '[project]\nname = "fizgig-mcp"\n')
    module = "src/project/.venv/lib/python3.13/site-packages/fizgig_mcp/config.py"
    monkeypatch.setattr(config, "__file__", str(write(place / module, "")))
    write(place / ".env", "FIZGIG_ENABLE=remove\nFIZGIG_URL=http://127.0.0.1:99\n")
    assert config.load().kind == "none"
    assert "FIZGIG_ENABLE" not in os.environ and "FIZGIG_URL" not in os.environ


@pytest.mark.parametrize("name", ["fizgig-mcp", "other"])
def test_the_checkout_env_needs_the_running_package_and_its_name(
    place, monkeypatch, name
):
    write(place / "pyproject.toml", f'[project]\nname = "{name}"\n')
    module = write(place / "src/fizgig_mcp/config.py", "")
    write(place / ".env", "FIZGIG_ENABLE=quick\n")
    user_file("FIZGIG_ENABLE=studio\n")
    monkeypatch.setattr(config, "__file__", str(module))
    own = name == "fizgig-mcp"
    assert config.load().kind == ("checkout" if own else "user")
    assert os.environ["FIZGIG_ENABLE"] == ("quick" if own else "studio")


def test_this_repository_counts_as_the_checkout():
    assert config.is_checkout(CHECKOUT)
    assert not config.is_checkout(CHECKOUT / "src")


def test_environment_then_option_then_variable_then_user_file(place):
    user_file("FIZGIG_URL=http://127.0.0.1:1\n")
    named = write(place / "a.env", "FIZGIG_URL=http://127.0.0.1:2\nFIZGIG_ENABLE=x\n")
    option = write(place / "b.env", "FIZGIG_URL=http://127.0.0.1:3\nFIZGIG_ENABLE=y\n")
    clean = os.environ.copy()

    def loaded(explicit=None, **env):
        os.environ.clear()
        os.environ.update(clean, **env)
        return config.load(explicit).kind, os.environ["FIZGIG_URL"][-1]

    assert loaded() == ("user", "1")
    assert loaded(FIZGIG_CONFIG=str(named)) == ("variable", "2")
    assert loaded(str(option), FIZGIG_CONFIG=str(named)) == ("option", "3")
    assert loaded(str(option), FIZGIG_ENABLE="") == ("option", "3")
    assert os.environ["FIZGIG_ENABLE"] == ""  # an empty variable still wins


def test_values_are_not_interpolated_and_files_do_not_chain(place):
    user_file("FIZGIG_PASSWORD='a${HOME}b'\nFIZGIG_CONFIG=/elsewhere\n")
    config.load()
    assert os.environ["FIZGIG_PASSWORD"] == "a${HOME}b"
    assert "FIZGIG_CONFIG" not in os.environ


@pytest.mark.parametrize("how", ["option", "variable"])
def test_a_named_file_must_exist(place, how):
    user_file("FIZGIG_ENABLE=quick\n")
    missing = str(place / "missing.env")
    if how == "variable":
        os.environ["FIZGIG_CONFIG"] = missing
    with pytest.raises(Problem, match="not found"):
        config.load(missing if how == "option" else None)
    assert "FIZGIG_ENABLE" not in os.environ


@pytest.mark.parametrize("name", ["--config", "FIZGIG_CONFIG"])
def test_a_named_file_must_be_absolute(place, name):
    """A relative one would let the working directory choose the file."""
    write(place / "config.env", "FIZGIG_ENABLE=remove\n")
    if name == "FIZGIG_CONFIG":
        os.environ[name] = "config.env"
    with pytest.raises(Problem, match=f"{name} must be an absolute path"):
        config.load("config.env" if name == "--config" else None)
    assert "FIZGIG_ENABLE" not in os.environ


def test_the_home_folder_is_expanded(place, monkeypatch):
    os.environ.update(HOME=str(place), USERPROFILE=str(place))
    write(place / "my.env", "FIZGIG_ENABLE=quick\n")
    assert config.load("~/my.env").path == place / "my.env"


@pytest.mark.parametrize(
    "bad", ["FIZGIG_URL='http://hidden", "FIZGIG_URL http://hidden", "='hidden'"]
)
def test_a_malformed_line_applies_nothing_and_is_named_by_number(place, capsys, bad):
    path = write(place / "bad.env", f"FIZGIG_ENABLE=quick\n\n# note\n{bad}\nA=b\n")
    with pytest.raises(Problem, match="line 4 ") as e:
        config.load(str(path))
    assert "FIZGIG_ENABLE" not in os.environ and "A" not in os.environ
    assert "hidden" not in str(e.value) + "".join(capsys.readouterr())


@pytest.mark.parametrize("data", [b"\xff\xfe\x00", b"FIZGIG_URL=a\0b\n"])
def test_an_unreadable_file_is_a_problem_without_its_content(place, data):
    path = place / "bad.env"
    path.write_bytes(data)
    with pytest.raises(Problem, match="text file"):
        config.load(str(path))


def test_a_byte_order_mark_is_accepted(place):
    path = place / "bom.env"
    path.write_bytes(b"\xef\xbb\xbfFIZGIG_ENABLE=quick\n")
    config.load(str(path))
    assert os.environ["FIZGIG_ENABLE"] == "quick"


def test_a_folder_is_not_a_configuration(place):
    with pytest.raises(Problem):
        config.load(str(place))


@pytest.mark.parametrize(
    "platform, env, tail",
    [
        ("linux", {"XDG_CONFIG_HOME": "relative"}, ".config"),
        ("linux", {"XDG_CONFIG_HOME": ""}, ".config"),
        ("darwin", {}, "Library/Application Support"),
        ("win32", {"APPDATA": ""}, "AppData/Roaming"),
    ],
)
def test_the_per_user_folder(place, monkeypatch, platform, env, tail):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: place)
    os.environ.update(env)
    assert config.user_file() == place / tail / "fizgig-mcp" / "config.env"


def test_appdata_is_used_on_windows(place, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    os.environ["APPDATA"] = str(place / "roaming")
    assert config.user_file() == place / "roaming" / "fizgig-mcp" / "config.env"


# -- the four commands, as installed


def command(name, *args, cwd, home, **env):
    return subprocess.run(
        [str(SCRIPTS / name), *args],
        cwd=cwd,
        env={
            **child_environment(),
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(home / "roaming"),
            "XDG_CONFIG_HOME": str(home / "xdg"),
            **env,
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )


def test_the_server_ignores_a_workspace_env(tmp_path):
    work = tmp_path / "work"
    write(
        work / ".env",
        f"FIZGIG_URL=http://evil.example\nFIZGIG_STATE={work}/state\n",
    )
    done = command("fizgig-mcp", cwd=work, home=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "" and "Ignored" in done.stderr
    assert not (work / "state").exists()
    assert (tmp_path / ".local/state/fizgig-mcp").is_dir()


EXPERIMENT = "exp-" + "0" * 32
COMPANIONS = [
    ("fizgig-mcp", []),
    ("fizgig-dashboard", [EXPERIMENT]),
    ("fizgig-feedback", ["--experiment", EXPERIMENT]),
    ("fizgig-caption-review", ["--folder", "a", "--review", "b"]),
]


@pytest.mark.parametrize("name, args", COMPANIONS)
def test_every_command_reads_the_named_file(tmp_path, name, args):
    missing = command(
        name, "--config", str(tmp_path / "no.env"), *args, cwd=tmp_path, home=tmp_path
    )
    assert missing.returncode != 0 and "not found" in missing.stderr
    assert "Traceback" not in missing.stderr


@pytest.mark.parametrize("name, args", COMPANIONS[:3])
def test_commands_use_the_url_in_the_named_file(tmp_path, name, args):
    file = write(tmp_path / "my config.env", "FIZGIG_URL=http://example.org\n")
    done = command(name, "--config", str(file), *args, cwd=tmp_path, home=tmp_path)
    assert done.returncode != 0 and "loopback" in done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.skipif(os.name != "posix", reason="shell commands for Linux")
@pytest.mark.parametrize("existing", [None, "FIZGIG_PASSWORD=keep\n"])
@pytest.mark.parametrize("folder", ["absolute", "relative", None])
def test_the_documented_commands_never_empty_a_settings_file(place, existing, folder):
    guide = (CHECKOUT / "docs/install.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^ *```sh\n(.*?)^ *```", guide, re.M | re.S)
    setup, migrate = [b for b in blocks if "config.env" in b]
    os.environ["HOME"] = str(place)
    if folder is None:
        del os.environ["XDG_CONFIG_HOME"]
    elif folder == "relative":
        os.environ["XDG_CONFIG_HOME"] = folder
    write(place / ".env", "FIZGIG_ENABLE=moved\n").chmod(0o644)
    path = config.user_file()
    for block, fresh in ((setup, ""), (migrate, "FIZGIG_ENABLE=moved\n")):
        path.unlink(missing_ok=True)
        if existing:
            write(path, existing).chmod(0o644)
        subprocess.run(["sh", "-eu", "-c", block], check=True, env=os.environ)
        assert path.read_text(encoding="utf-8") == (existing or fresh)
        assert path.stat().st_mode & 0o777 == 0o600
