"""The server and its commands without the Unix-only names of os, as on native Windows.

Each check runs in tests/windows_child.py. No real Windows is involved unless the suite itself
runs there.
"""

import asyncio
import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from fizgig_mcp import comfy_commit, face_scoring, review_files, trigger_tokens
from fizgig_mcp.client import Problem
from fizgig_mcp.dataset_crops import crop_root
from fizgig_mcp.dataset_remove import check_removed_dir
from fizgig_mcp.review_web import Handler, make_server
from fizgig_mcp.server import TOOLS

CHILD = Path(__file__).with_name("windows_child.py")
REFUSED = "not available on this system"


def environment(tmp_path):
    kept = {
        k: v for k, v in os.environ.items() if not k.startswith(("FIZGIG_", "XDG_"))
    }
    return kept | dict(
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        FIZGIG_STATE=str(tmp_path / "state"),
        FIZGIG_URL="http://127.0.0.1:9",
    )


def run(tmp_path, code, *args):
    return subprocess.run(
        [sys.executable, str(CHILD), code, *map(str, args)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=environment(tmp_path),
        cwd=tmp_path,
        timeout=60,
        check=False,
    )


def reply(tmp_path, code, *args):
    done = run(tmp_path, code, *args)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def link(path, target):
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("This account may not create symbolic links.")


def test_every_module_imports(tmp_path):
    code = """
import importlib, json, pkgutil, fizgig_mcp
names = [m.name for m in pkgutil.iter_modules(fizgig_mcp.__path__)]
for name in names:
    importlib.import_module("fizgig_mcp." + name)
print(json.dumps(names))
"""
    assert {"server", "feedback", "dashboard", "caption_review_web"} <= set(
        reply(tmp_path, code)
    )


def test_stdio_server_starts_lists_tools_and_answers_a_read(tmp_path):
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(CHILD), "from fizgig_mcp.cli import main; main()"],
        env=environment(tmp_path),
        cwd=tmp_path,
    )

    async def session():
        async with (
            stdio_client(params) as streams,
            ClientSession(*streams) as client,
        ):
            started = await client.initialize()
            tools = await client.list_tools()
            read = await client.call_tool("list_experiments", {})
            return started, tools, read

    started, tools, read = asyncio.run(asyncio.wait_for(session(), 60))
    assert started.serverInfo.name == "fizgig-mcp"
    assert {t.name for t in tools.tools} == set(TOOLS)
    assert not read.isError and read.structuredContent["experiments"] == []


@pytest.mark.parametrize("module", ["dashboard", "feedback", "caption_review_web"])
def test_companion_commands_show_their_help(tmp_path, module):
    code = f"from fizgig_mcp.{module} import main; main()"
    done = run(tmp_path, code, "--help")
    assert done.returncode == 0 and "usage:" in done.stdout


def test_doctor_checks_the_installation(tmp_path):
    done = run(tmp_path, "from fizgig_mcp.cli import main; main()", "doctor", "--json")
    assert done.returncode == 4, done.stderr  # Fizgig is not reachable
    assert json.loads(done.stdout)["checks"]


READS = """
import json, sys
from pathlib import Path
from fizgig_mcp.caption_files import image_sha, read_bounded
from fizgig_mcp.review_files import ReviewError, read_private
from fizgig_mcp.training_log import read_log

def private(path):
    try:
        raw = read_private(path, 100)
    except ReviewError as e:
        return str(e)
    return raw and raw.decode("latin-1")

found = {}
for name in sys.argv[2:]:
    path = Path(sys.argv[1], name)
    status, raw = read_bounded(path)
    log = read_log(path)
    found[name] = [status, raw and raw.decode("latin-1"), private(path),
                   bool(image_sha(path)), log and log[0]]
print(json.dumps(found))
"""


def test_reads_are_exact_and_refuse_links_and_folders(tmp_path):
    raw = b"one\r\ntwo\x1athree"  # text mode would change or cut these bytes
    (tmp_path / "plain").write_bytes(raw)
    (tmp_path / "folder").mkdir()
    found = reply(tmp_path, READS, tmp_path, "plain", "folder", "gone")
    text = raw.decode()
    assert found["plain"] == ["ok", text, text, True, ["one", "two\x1athree"]]
    assert found["folder"][0] == "unreadable" and found["folder"][3:] == [False, None]
    assert found["gone"] == ["missing", None, None, False, None]
    link(tmp_path / "link", tmp_path / "plain")
    assert reply(tmp_path, READS, tmp_path, "link")["link"] == [
        "symlinked",
        None,
        "link must not be a symlink.",
        False,
        None,
    ]


def test_a_link_swapped_in_before_the_open_is_refused(tmp_path):
    (tmp_path / "plain").write_bytes(b"mine")
    (tmp_path / "other").write_bytes(b"not mine")
    link(tmp_path / "probe", tmp_path / "other")
    swap = """
import os, sys
from pathlib import Path
real, plain = os.open, Path(sys.argv[1], "plain")
def swapped(path, *args, **kwargs):
    if Path(path) == plain and not plain.is_symlink():
        plain.unlink()
        plain.symlink_to(plain.with_name("other"))
    return real(path, *args, **kwargs)
os.open = swapped
"""
    found = reply(tmp_path, swap + READS, tmp_path, "plain")
    assert found["plain"][:2] == ["symlinked", None]


def test_private_writes_are_refused_before_anything_is_written(tmp_path):
    code = """
import json, sys
from pathlib import Path
from fizgig_mcp.review_files import ReviewError, save_private
try:
    save_private(Path(sys.argv[1]), "answers.json", b"{}")
except ReviewError as e:
    print(json.dumps(str(e)))
"""
    folder = tmp_path / "private"
    folder.mkdir()
    assert REFUSED in reply(tmp_path, code, folder)
    assert not list(folder.iterdir())


def test_feedback_command_refuses_and_leaves_no_folder(tmp_path):
    code = "from fizgig_mcp.feedback import main; main()"
    folder = tmp_path / "packet"
    done = run(tmp_path, code, "--review", folder, "--init")
    assert done.returncode == 2 and REFUSED in " ".join(done.stderr.split())
    assert not folder.exists()
    folder.mkdir(mode=0o700)
    for args in (["--review", folder, "--status"], ["--experiment", "exp-" + "a" * 24]):
        done = run(tmp_path, code, *args)
        assert done.returncode == 2 and REFUSED in " ".join(done.stderr.split())


def test_caption_review_command_refuses(tmp_path):
    for name in ("dataset", "review"):
        (tmp_path / name).mkdir(mode=0o700)
    code = "from fizgig_mcp.caption_review_web import main; main()"
    done = run(
        tmp_path,
        code,
        "--folder",
        tmp_path / "dataset",
        "--review",
        tmp_path / "review",
    )
    assert done.returncode == 2 and REFUSED in " ".join(done.stderr.split())


def test_scoring_and_the_advisor_say_why_no_review_is_available(tmp_path):
    code = """
import json, os, sys
from pathlib import Path
from fizgig_mcp.packet import Item, ask
from fizgig_mcp.review_import import reviewed_audit
from fizgig_mcp.store import Store
store = Store("http://127.0.0.1:9")
item = Item("following", store.image(b"picture"), "a person in a park")
packet, answers = ask(store, "exp-" + "a" * 24, [item])
os.environ["FIZGIG_CAPTION_REVIEWS"] = json.dumps(dict(run=sys.argv[2]))
audit = reviewed_audit("run", sys.argv[1], None, {})
print(json.dumps([packet, answers, audit["review_import"],
                  (store.root / "packets").exists()]))
"""
    for name in ("dataset", "review"):
        (tmp_path / name).mkdir(mode=0o700)
    packet, answers, imported, written = reply(
        tmp_path, code, tmp_path / "dataset", tmp_path / "review"
    )
    assert packet["status"] == "unavailable" and REFUSED in packet["detail"]
    assert imported["status"] == "unavailable" and REFUSED in imported["detail"]
    assert answers == {} and not written


def test_a_windows_junction_counts_as_a_link_and_a_denied_look_stops(
    tmp_path, monkeypatch
):
    assert not review_files.is_link(tmp_path)
    assert not review_files.is_link(tmp_path / "gone")
    junction = SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=0xA0000003)
    monkeypatch.setattr(review_files.os, "lstat", lambda path: junction)
    assert review_files.is_link(tmp_path)
    for refuses in (check_removed_dir, crop_root):
        with pytest.raises(Problem, match="is a link"):
            refuses(tmp_path)

    def denied(path):
        raise PermissionError(path)

    monkeypatch.setattr(review_files.os, "lstat", denied)
    for looks in (review_files.is_link, check_removed_dir, crop_root):
        with pytest.raises(PermissionError):
            looks(tmp_path)


def test_helpers_get_the_windows_system_variables(monkeypatch):
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("FIZGIG_PASSWORD", "secret")
    env = face_scoring.helper_env()
    assert env["SYSTEMROOT"] == r"C:\Windows" and "FIZGIG_PASSWORD" not in env


@pytest.mark.parametrize("module", [face_scoring, trigger_tokens])
def test_helper_output_in_another_encoding_is_not_fatal(tmp_path, monkeypatch, module):
    helper = tmp_path / "helper.py"
    helper.write_text(
        "import sys\n"
        "sys.stderr.buffer.write(b'\\x81')\n"
        'print(\'{"ok": false, "error": "fizgig_import"}\')\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "HELPER", helper)
    monkeypatch.setattr(module, "helper_python", lambda *a: Path(sys.executable))
    monkeypatch.setattr(module, "fizgig_source", lambda python: tmp_path)
    args = ({}, 1) if module is face_scoring else ({},)
    with pytest.raises(module.Problem):
        module.run_helper(*args)


def test_git_output_in_another_encoding_is_not_fatal(tmp_path):
    alias = r"alias.odd=!printf '\201' >&2; echo fine"
    assert comfy_commit.git(tmp_path, "-c", alias, "odd") == "fine"


def test_a_second_server_cannot_take_a_port_in_use():
    """SO_REUSEADDR would allow it on Windows."""
    with make_server(None, "127.0.0.1", 0, 1, Handler) as first:
        with pytest.raises(OSError):
            make_server(None, "127.0.0.1", first.server_port, 1, Handler)
        reuse = first.socket.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR)
        assert bool(reuse) == (os.name == "posix")
