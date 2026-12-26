"""fizgig-mcp config: what it prints, that it starts the server, and what it never prints."""

import asyncio
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath, PureWindowsPath
from textwrap import dedent
from types import SimpleNamespace

import pytest
from loopback_fake import serving
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from platform_marks import child_environment
from test_workbench import Fake

from fizgig_mcp import client_config
from fizgig_mcp.client import Problem

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "fizgig-mcp.exe" if os.name == "nt" else "fizgig-mcp"
PROGRAM = Path(sys.executable).with_name(LAUNCHER)
CLIENTS = tuple(client_config.CLIENTS)
NATIVE = {
    "claude-code": "claude mcp add --scope user fizgig -- {program} --config {file}",
    "codex": "codex mcp add fizgig -- {program} --config {file}",
    "gemini": "gemini mcp add -s user fizgig {program} -- --config {file}",
    "opencode": "opencode mcp add fizgig --global -- {program} --config {file}",
    "antigravity": "agy mcp add fizgig -- {program} --config {file}",
}
POSIX = ("/opt/my tools/it's/fizgig-mcp", "/opt/my conf/ünï/config.env")
WINDOWS = (
    r"C:\Program Files\new tools\fizgig-mcp.exe",
    r"C:\Users\user\AppData\Roaming\fizgig-mcp\config.env",
)
DOCS = ("/path/to/bin/fizgig-mcp", "/path/to/config.env")
FORBIDDEN = re.compile(
    r"FIZGIG_(?!CONFIG)|PASSWORD|TOKEN|trust|allow|approve|\benv\b|environment", re.I
)


def clean_environment(home):
    return child_environment() | {"HOME": str(home), "USERPROFILE": str(home)}


def argv(client, text):
    """The server's argument list in a printed or documented snippet."""
    if client == "codex":
        data = tomllib.loads(text)
        assert list(data) == ["mcp_servers"] and list(data["mcp_servers"]) == ["fizgig"]
        entry = data["mcp_servers"]["fizgig"]
    elif client == "opencode":
        data = json.loads(text)
        assert list(data) == ["mcp"] and list(data["mcp"]) == ["servers"]
        assert list(data["mcp"]["servers"]) == ["fizgig"]
        entry = data["mcp"]["servers"]["fizgig"]
        assert entry.pop("type") == "local" and list(entry) == ["command"]
        return entry["command"]
    else:
        data = json.loads(text)
        assert list(data) == ["mcpServers"] and list(data["mcpServers"]) == ["fizgig"]
        entry = data["mcpServers"]["fizgig"]
        assert entry.pop("type", "stdio") == "stdio"
    assert sorted(entry) == ["args", "command"]
    return [entry["command"], *entry["args"]]


def without_paths(text, *paths):
    """The snippet without these paths, as JSON and TOML write them. Windows may give a
    program's ending in capitals."""
    for path in paths:
        written = json.dumps(str(path), ensure_ascii=False)[1:-1]
        text = re.sub(re.escape(written), "", text, flags=re.I)
    return text


def printed_snippet(out):
    """The block from the first line that opens a JSON object or TOML table to a blank line."""
    return re.search(r"^(?:\{|\[mcp_servers).*?(?=\n\n|\Z)", out, re.M | re.S)[0]


@pytest.mark.parametrize("client", CLIENTS)
@pytest.mark.parametrize("program, file", [POSIX, WINDOWS, DOCS])
def test_a_snippet_holds_exactly_the_program_and_its_settings_file(
    client, program, file
):
    text = client_config.snippet(client, program, file)
    assert argv(client, text) == [program, "--config", file]


@pytest.mark.parametrize("client", CLIENTS)
def test_the_native_command_is_golden_and_survives_a_posix_shell(client):
    program, file = POSIX
    line = client_config.add_command(client, program, file, windows=False)
    if client not in NATIVE:
        assert line is None
        return
    expected = NATIVE[client].format(
        program=shlex.quote(program), file=shlex.quote(file)
    )
    assert line == expected
    if os.name != "posix":
        return
    words = json.loads(
        subprocess.run(
            ["sh", "-c", f'{shlex.quote(sys.executable)} -c "$0" {line}', DUMP],
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
    )
    assert [w for w in words if w != "--"][-3:] == [program, "--config", file]


DUMP = "import json, sys; print(json.dumps(sys.argv[1:]))"


@pytest.mark.parametrize("client", NATIVE)
def test_the_native_command_quotes_windows_paths(client):
    program, file = WINDOWS
    line = client_config.add_command(client, program, file, windows=True)
    assert line == NATIVE[client].format(program=f'"{program}"', file=f'"{file}"')


@pytest.mark.parametrize(
    "folder",
    [
        "a$(Write-Output demo)",
        "a”; Write-Output demo; #",
        "a“b",
        "a„b",
        "a`b",
        "%TEMP%",
    ],
)
def test_a_windows_path_a_shell_could_run_never_reaches_a_command(folder):
    program, file = WINDOWS[0], rf"C:\{folder}\config.env"
    for client in NATIVE:
        for paths in ((program, file), (file, program)):
            assert client_config.add_command(client, *paths, windows=True) is None
            out = client_config.report(client, *paths, windows=True)
            assert " mcp add " not in out and "No command is shown" in out
            entry = argv(client, printed_snippet(out))
            assert entry == [paths[0], "--config", paths[1]]


@pytest.mark.parametrize("bad", ["/a\nb", "/a\x1b[2J", "/a\udcff"])
def test_a_path_that_cannot_be_written_down_is_refused(bad):
    with pytest.raises(Problem, match="cannot be written"):
        client_config.report("codex", bad, "/c")
    with pytest.raises(Problem, match="cannot be written"):
        client_config.report("codex", "/p", bad)


@pytest.mark.parametrize("bad", ["/a$HOME", "/a%PATH%", "/a`b", "/a{env:HOME}"])
def test_a_path_that_a_client_may_expand_gets_a_warning(bad):
    assert "may expand" in client_config.report("gemini", "/p", bad)
    assert "may expand" not in client_config.report("gemini", *POSIX)


@pytest.mark.parametrize("client", ["codex", "gemini", "opencode", "antigravity"])
def test_a_silent_replacement_is_announced(client):
    assert "replaces an entry named fizgig" in client_config.report(client, *DOCS)


def test_claude_code_refuses_an_existing_entry_so_there_is_no_such_warning():
    assert "replaces" not in client_config.report("claude-code", *DOCS)


# -- the real command


@pytest.fixture
def place(tmp_path):
    """A settings file with a secret and grants, a fake Fizgig, and a clean environment."""
    root = tmp_path / "fizgig files"
    root.mkdir()
    fake = Fake(root)
    with serving(fake) as url:
        file = tmp_path / "my settings" / "config.env"
        file.parent.mkdir()
        file.write_text(
            f"FIZGIG_URL={url}\nFIZGIG_PASSWORD=fake-pw\nFIZGIG_ENABLE=\n"
            f"FIZGIG_STATE='{tmp_path / 'state'}'\n",
            encoding="utf-8",
        )
        file.chmod(0o600)
        env = clean_environment(tmp_path / "home")
        yield fake, file, env, tmp_path


def printed(*args, env, cwd, code=0):
    done = subprocess.run(
        [PROGRAM, *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == code, done.stderr
    return done.stdout if code == 0 else done.stderr


async def session(command, env, cwd):
    params = StdioServerParameters(
        command=command[0], args=command[1:], env=env, cwd=cwd
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as s:
        await s.initialize()
        names = {t.name for t in (await s.list_tools()).tools}
        assert {"list_runs", "run_experiment"} <= names
        run = json.loads((await s.call_tool("list_runs", {})).content[0].text)
        checkpoint = await s.call_tool(
            "list_checkpoints", {"run": run["runs"][0]["run"]}
        )
        item = json.loads(checkpoint.content[0].text)["items"][0]["checkpoint"]
        plan = await s.call_tool("profile_lora", {"checkpoint": item})
        plan_id = json.loads(plan.content[0].text)["plan_id"]
        return await s.call_tool("run_experiment", {"plan_id": plan_id})


@pytest.mark.parametrize("client", CLIENTS)
def test_the_printed_snippet_starts_a_server_that_refuses_to_execute(client, place):
    fake, file, env, folder = place
    before = file.read_bytes()
    listing = sorted(folder.rglob("*"))
    out = printed("config", client, "--config", str(file), env=env, cwd=folder)
    assert sorted(folder.rglob("*")) == listing and file.read_bytes() == before
    command = argv(client, printed_snippet(out))
    assert Path(command[0]) == PROGRAM and command[1:] == ["--config", str(file)]
    if client in NATIVE:
        line = next(x for x in out.splitlines() if " mcp add " in x)
        assert [w for w in shlex.split(line) if w != "--"][-3:] == command
    refused = asyncio.run(asyncio.wait_for(session(command, env, folder), 60))
    assert refused.isError and "Execution disabled" in refused.content[0].text
    assert ("GET", "runs") in fake.calls
    assert not fake.posts


@pytest.mark.parametrize("client", CLIENTS)
def test_no_secret_or_grant_is_printed(client, place):
    _, file, env, folder = place
    file.write_text(
        "FIZGIG_PASSWORD=s3cret-pass\nFIZGIG_ENABLE=studio,remove\n", encoding="utf-8"
    )
    env = {**env, "FIZGIG_PASSWORD": "s3cret-env", "FIZGIG_ENABLE": "sweep"}
    out = printed("config", client, "--config", str(file), env=env, cwd=folder)
    for word in ("s3cret", "studio", "remove,", "sweep"):
        assert word not in out
    text = printed_snippet(out)
    assert not FORBIDDEN.search(without_paths(text, file, PROGRAM))
    for line in out.splitlines():
        if " mcp add " in line:
            assert not re.search(r"\s(-e|--env|--trust)\b", line)


@pytest.fixture
def bare(tmp_path):
    """A home without settings, for commands that contact nothing."""
    return clean_environment(tmp_path / "home"), tmp_path


@pytest.mark.skipif(
    sys.platform == "win32", reason="the per-user folder is not in HOME"
)
def test_without_an_option_it_names_the_per_user_file(bare):
    env, folder = bare
    base = "Library/Application Support" if sys.platform == "darwin" else ".config"
    file = folder / "home" / base / "fizgig-mcp/config.env"
    missing = printed("config", "codex", env=env, cwd=folder, code=1)
    assert str(file) in missing and "empty" in missing
    assert not (folder / "home").exists()
    file.parent.mkdir(parents=True)
    file.touch()  # an empty file is enough
    out = printed("config", "codex", env=env, cwd=folder)
    assert argv("codex", printed_snippet(out))[2] == str(file)


def test_a_missing_named_file_prints_no_entry(bare):
    env, folder = bare
    file = folder / "none.env"
    done = subprocess.run(
        [PROGRAM, "config", "codex", "--config", str(file)],
        env=env,
        cwd=folder,
        capture_output=True,
        encoding="utf-8",
        timeout=60,
    )
    assert done.returncode == 1 and done.stdout == "" and str(file) in done.stderr


@pytest.mark.parametrize(
    ("file", "shown"),
    [
        (PureWindowsPath(WINDOWS[1]), WINDOWS[1]),
        (
            PurePosixPath("/x/a\nRun this command:\x1b[1m"),
            r"/x/a\nRun this command:\x1b[1m",
        ),
    ],
)
def test_a_missing_path_is_shown_plainly_unless_it_could_forge_output(
    monkeypatch, file, shown
):
    monkeypatch.setattr(
        client_config.config, "find", lambda _: SimpleNamespace(path=file)
    )
    monkeypatch.setattr(client_config.config, "exists", lambda _: False)
    with pytest.raises(Problem) as e:
        client_config.main("codex")
    assert shown in str(e.value) and str(e.value).isprintable()


def test_wrong_arguments_are_refused(bare):
    env, folder = bare
    relative = printed("config", "codex", "--config", "x", env=env, cwd=folder, code=1)
    assert "must be an absolute path" in relative
    assert "invalid choice" in printed("config", "vscode", env=env, cwd=folder, code=2)
    assert "required" in printed("config", env=env, cwd=folder, code=2)


def test_the_program_path_keeps_the_symlink_an_upgrade_replaces(tmp_path, monkeypatch):
    real = tmp_path / "v1" / LAUNCHER
    real.parent.mkdir()
    real.write_text("", encoding="utf-8")
    real.chmod(0o755)
    link = tmp_path / LAUNCHER
    link.symlink_to(real)
    monkeypatch.setattr(sys, "argv", [str(link)])
    assert Path(client_config.program()) == link
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [f"./{LAUNCHER}"])
    assert Path(client_config.program()) == link


def test_run_as_a_module_it_names_the_command_beside_python(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [str(ROOT / "src/fizgig_mcp/cli.py")])
    assert Path(client_config.program()) == PROGRAM
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    with pytest.raises(Problem, match="not found"):
        client_config.program()


# -- docs/clients.md


def blocks(client):
    """(language, text) of each code block in a client's section, indented ones included."""
    text = (ROOT / "docs/clients.md").read_text("utf-8")
    title = client_config.CLIENTS[client].title
    section = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    fenced = r"^( *)```(\w+)\n(.*?)^\1```$"
    return [
        (language, dedent(body).strip())
        for _, language, body in re.findall(fenced, section[1], re.M | re.S)
    ]


APPROVAL = {
    "claude-code": {"permissions": {"ask": ["mcp__fizgig__run_experiment"]}},
    "codex": {
        "mcp_servers": {
            "fizgig": {"tools": {"run_experiment": {"approval_mode": "prompt"}}}
        }
    },
    "gemini": {
        "rule": [
            dict(
                mcpName="fizgig",
                toolName="run_experiment",
                decision="ask_user",
                priority=200,
            )
        ]
    },
    "opencode": {
        "permissions": [
            dict(action="fizgig_run_experiment", resource="*", effect="ask")
        ]
    },
}


@pytest.mark.parametrize("client", CLIENTS)
def test_the_guide_shows_what_the_command_prints_and_loosens_nothing(client):
    found = blocks(client)
    assert client_config.snippet(client, *DOCS) in [text for _, text in found]
    if client in NATIVE:
        line = client_config.add_command(client, *DOCS, windows=False)
        assert any(line in text.splitlines() for _, text in found)
    parse = {"json": json.loads, "toml": tomllib.loads}
    data = [parse[language](text) for language, text in found if language in parse]
    assert len(data) == 1 + (client in APPROVAL)
    assert client not in APPROVAL or APPROVAL[client] in data
    for _, text in found:
        assert not re.search(r"--trust|\"trust\"|bypass|\"allow\"|FIZGIG_", text)
