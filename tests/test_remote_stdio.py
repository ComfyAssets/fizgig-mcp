"""The documented remote setup (docs/remote-gpu.md): stdio over SSH, on synthetic parts.

fake_ssh.py plays ssh and sshd, the real fizgig-mcp process runs behind it, and the
synthetic Fizgig answers it on a loopback port. Dropping a link closes its pipes, which
is what the server sees when sshd ends a session. No SSH, no network, no GPU.
"""

import asyncio
import json
import os
import queue
import shlex
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import LATEST_PROTOCOL_VERSION
from test_workbench import Fake

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the fake GPU host needs a POSIX shell"
)

WAIT = 30  # seconds; bounds every wait
TESTS = Path(__file__).parent
DOC = TESTS.parent / "docs" / "remote-gpu.md"
ACTIVE = ("submitted", "running")


def documented_args() -> list[str]:
    """The ssh arguments of the client example, so the document itself is under test."""
    block = DOC.read_text(encoding="utf-8").split("```json\n")[1].split("```")[0]
    entry = json.loads(block)["mcpServers"]["fizgig-gpu"]
    assert entry["command"] == "ssh"
    return entry["args"]


class Host:
    """A GPU host: a home folder, the adapter's settings and a loopback Fizgig."""

    def __init__(self, root: Path):
        self.home = root / "home"
        self.home.mkdir()
        self.files = root / "files"
        self.files.mkdir()
        self.fake = Fake(self.files)
        self.token = "fake-token"
        self.gate = (
            None  # (route, reached, release): stops one request before its answer
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.state = self.home / "state"
        settings = {
            "FIZGIG_URL": f"http://127.0.0.1:{self.server.server_port}",
            "FIZGIG_PASSWORD": "fake-pw",
            "FIZGIG_STATE": str(self.state),
            "FIZGIG_ENABLE": "studio",
        }
        folder = ("Library", "Application Support")
        folder = folder if sys.platform == "darwin" else (".config",)
        self.config = self.home.joinpath(*folder, "fizgig-mcp", "config.env")
        self.config.parent.mkdir(parents=True)
        self.config.write_text(
            "".join(f"{k}={v}\n" for k, v in settings.items()), encoding="utf-8"
        )
        # The installed command, leading to the package under test.
        program = self.home / ".local" / "bin" / "fizgig-mcp"
        program.parent.mkdir(parents=True)
        real = shlex.quote(str(Path(sys.executable).parent / "fizgig-mcp"))
        program.write_text(f'#!/bin/sh\nexec {real} "$@"\n', encoding="utf-8")
        program.chmod(0o700)

    def handler(self):
        host = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                reply = host.reply(self.command, self.path, self.headers, body)
                try:
                    self.send_response(reply.status_code)
                    self.send_header("Content-Length", str(len(reply.content)))
                    if cookie := reply.headers.get("set-cookie"):
                        self.send_header("Set-Cookie", cookie)
                    self.end_headers()
                    self.wfile.write(reply.content)
                except OSError:
                    pass  # the adapter process is gone

            do_GET = do_POST = answer

            def log_message(self, *args):
                pass

        return Handler

    def reply(self, method, path, headers, body) -> httpx.Response:
        route = path.split("?")[0].removeprefix("/api/")
        if route != "/" and headers.get("X-Fizgig-Token") != self.token:
            return httpx.Response(403)
        if route == "login" and json.loads(body) != {"password": "fake-pw"}:
            return httpx.Response(401, json={"error": "Wrong password"})
        if route not in ("/", "login") and "auth=ok" not in headers.get("Cookie", ""):
            return httpx.Response(401, json={"error": "Log in first"})
        sent = {
            k: v for k, v in headers.items() if k.lower() in ("cookie", "content-type")
        }
        sent["X-Fizgig-Token"] = "fake-token"
        answer = self.fake(
            httpx.Request(method, "http://fake" + path, headers=sent, content=body)
        )
        if route == "/":
            return httpx.Response(
                200, text=answer.text.replace("fake-token", self.token)
            )
        gate = self.gate
        if gate and gate[0] == route:
            gate[1].set()
            assert gate[2].wait(WAIT)
        return answer

    def hold(self, route: str) -> tuple[threading.Event, threading.Event]:
        """Fizgig receives and applies the request, then waits before answering it."""
        reached, release = threading.Event(), threading.Event()
        self.gate = (route, reached, release)
        return reached, release

    def posts(self) -> list[str]:
        return [route for route, _ in self.fake.posts]

    def database(self) -> Path:
        [found] = self.state.glob("*/records.sqlite")
        return found

    def stored(self, experiment: str) -> dict | None:
        """The record as stored, read without opening a Store (that runs recovery)."""
        with closing(sqlite3.connect(self.database())) as db:
            row = db.execute(
                "SELECT body FROM records WHERE id=?", (experiment,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def close(self):
        if self.gate:
            self.gate[2].set()
        self.server.shutdown()
        self.server.server_close()


class Link:
    """One SSH session: raw JSON-RPC lines, so a test decides which replies arrive."""

    def __init__(self, host: Host, protocol: str = LATEST_PROTOCOL_VERSION):
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS / "fake_ssh.py"), *documented_args()],
            env={"FAKE_SSH_HOME": str(host.home)},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        )
        self.lines = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()
        self.count = 0
        hello = dict(
            protocolVersion=protocol,
            capabilities={},
            clientInfo=dict(name="test", version="0"),
        )
        self.server = self.result(self.send("initialize", hello))
        self.notify("notifications/initialized")

    def read(self):
        for line in self.proc.stdout:
            self.lines.put(json.loads(line))
        self.lines.put(None)

    def write(self, message: dict):
        self.proc.stdin.write(json.dumps(dict(jsonrpc="2.0", **message)) + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, **params):
        self.write(dict(method=method, params=params))

    def send(self, method: str, params: dict) -> int:
        self.count += 1
        self.write(dict(id=self.count, method=method, params=params))
        return self.count

    def result(self, number: int) -> dict:
        while True:
            message = self.lines.get(timeout=WAIT)
            assert message, "the remote server closed the link"
            if message.get("id") == number:
                return message.get("result") or message["error"]

    def start(self, tool: str, **arguments) -> int:
        return self.send("tools/call", dict(name=tool, arguments=arguments))

    def call(self, tool: str, **arguments) -> dict:
        reply = self.result(self.start(tool, **arguments))
        assert not reply.get("isError"), reply["content"]
        return reply["structuredContent"]

    def refusal(self, tool: str, **arguments) -> str:
        reply = self.result(self.start(tool, **arguments))
        assert reply.get("isError"), reply
        return reply["content"][0]["text"]

    def checkpoint(self) -> str:
        run = self.call("list_runs")["runs"][0]["run"]
        return self.call("list_checkpoints", run=run)["items"][0]["checkpoint"]

    def plan(self, checkpoint: str, seed: int = 2718) -> str:
        return self.call(
            "compare_blocks",
            checkpoint=checkpoint,
            prompts=["token jacket"],
            seeds=[seed],
            overrides={"a": 0.8},
            width=256,
            height=256,
        )["plan_id"]

    def settled(self, experiment: str) -> dict:
        return until(
            lambda: (
                (r := self.call("get_experiment", experiment_id=experiment))["state"]
                not in ACTIVE
                and r
            )
        )

    def drop(self):
        """End the session, as sshd does, and wait for the remote server to exit."""
        if not self.proc.stdin.closed:
            self.proc.stdin.close()
        self.proc.wait(timeout=WAIT)

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=WAIT)


def until(ready):
    end = time.monotonic() + WAIT
    while time.monotonic() < end:
        if value := ready():
            return value
        time.sleep(0.02)
    pytest.fail("timed out")


def experiment(plan: str) -> str:
    return plan.replace("plan-", "exp-", 1)


@pytest.fixture
def host(tmp_path):
    h = Host(tmp_path)
    yield h
    h.close()


@pytest.fixture
def connect(host):
    links = []

    def start(at: Host = host, **options) -> Link:
        links.append(Link(at, **options))
        return links[-1]

    yield start
    for link in links:
        link.kill()


def test_documented_command_serves_an_ordinary_mcp_client(host):
    async def session():
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(TESTS / "fake_ssh.py"), *documented_args()],
            env={
                "FAKE_SSH_HOME": str(host.home),
                # Neither may reach the remote side.
                "FIZGIG_PASSWORD": "client-side",
                "FIZGIG_ENABLE": "sweep",
            },
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            hello = await s.initialize()
            studio = await s.call_tool("inspect_studio", {})
            runs = await s.call_tool("list_runs", {})
            return hello, studio.structuredContent, runs.structuredContent

    hello, studio, runs = asyncio.run(asyncio.wait_for(session(), WAIT))
    assert hello.serverInfo.version == version("fizgig-mcp")
    assert studio["enabled"] == ["studio"]  # the GPU host's grants
    assert host.fake.logins == 1  # the fake accepts only the host's password
    # Paths and the password stay on the GPU host; the client works with handles.
    assert str(host.files) not in json.dumps([studio, runs])
    assert "fake-pw" not in json.dumps([studio, runs])
    assert host.database().is_relative_to(host.home)


def test_lost_reply_then_the_same_plan_submits_once(host, connect):
    link = connect()
    plan = link.plan(link.checkpoint())
    reached, release = host.hold("studio/load")
    link.start("run_experiment", plan_id=plan)  # accepted; the reply is never read
    assert reached.wait(WAIT)
    link.drop()
    release.set()

    again = connect()
    record = again.call("run_experiment", plan_id=plan)
    assert record["experiment_id"] == experiment(plan)
    assert record["state"] == "unknown" and "interrupted" in record["detail"]
    assert again.call("run_experiment", plan_id=plan) == record
    assert host.posts() == ["studio/load"]
    [listed] = again.call("list_experiments")["experiments"]
    assert listed["experiment_id"] == experiment(plan)


def test_retry_without_a_record_launches_once(host, connect):
    link = connect()
    plan = link.plan(link.checkpoint())
    reached, release = host.hold("prefs")  # run_experiment is still checking the plan
    link.start("run_experiment", plan_id=plan)
    assert reached.wait(WAIT)
    link.kill()
    release.set()
    assert host.stored(experiment(plan)) is None and not host.posts()

    again = connect()
    assert again.call("run_experiment", plan_id=plan)["state"] == "submitted"
    assert again.settled(experiment(plan))["state"] == "complete"
    assert host.posts() == ["studio/load", "studio/render"]


def test_cancelled_call_does_not_cancel_or_repeat_the_launch(host, connect):
    link = connect()
    plan = link.plan(link.checkpoint())
    reached, release = host.hold("prefs")
    number = link.start("run_experiment", plan_id=plan)
    assert reached.wait(WAIT)
    link.notify("notifications/cancelled", requestId=number)
    assert "cancel" in link.result(number)["message"].lower()
    release.set()
    until(lambda: host.stored(experiment(plan)))
    assert link.settled(experiment(plan))["state"] == "complete"
    assert link.call("run_experiment", plan_id=plan) == host.stored(experiment(plan))
    assert host.posts() == ["studio/load", "studio/render"]


def test_two_links_submit_one_plan_once(host, connect):
    first, second = connect(), connect()
    plan = first.plan(first.checkpoint())
    calls = [
        (link, link.start("run_experiment", plan_id=plan)) for link in (first, second)
    ]
    replies = [link.result(number)["structuredContent"] for link, number in calls]
    assert "submitted" in [r["state"] for r in replies]
    assert {r["state"] for r in replies} <= {*ACTIVE, "complete", "busy"}
    assert first.settled(experiment(plan))["state"] == "complete"
    assert host.posts() == ["studio/load", "studio/render"]


def test_reconnect_beside_a_live_session_follows_its_experiment(host, connect):
    """A half-open link: the client is gone, but sshd has not ended the session yet."""
    old = connect()
    ck = old.checkpoint()
    plan = old.plan(ck)
    reached, release = host.hold("studio/load")
    old.start("run_experiment", plan_id=plan)
    assert reached.wait(WAIT)

    new = connect()
    assert new.call("run_experiment", plan_id=plan)["state"] == "running"
    other = new.plan(ck, seed=3141)
    assert new.call("run_experiment", plan_id=other)["state"] == "busy"
    release.set()
    done = new.settled(experiment(plan))
    assert done["state"] == "complete" and done["completed"] == 1
    assert host.posts() == ["studio/load", "studio/render"]


def test_experiment_is_not_reported_running_after_its_session_ends(host, connect):
    """The usual order of a dropped link: the client is back before sshd ends the old
    session, so the new server starts while the old one still owns the experiment."""
    old = connect()
    plan = old.plan(old.checkpoint())
    reached, release = host.hold("studio/load")
    old.start("run_experiment", plan_id=plan)
    assert reached.wait(WAIT)
    new = connect()
    exp = experiment(plan)
    assert new.call("get_experiment", experiment_id=exp)["state"] == "running"
    old.drop()
    release.set()

    record = new.call("get_experiment", experiment_id=exp)
    assert record["state"] == "unknown" and "interrupted" in record["detail"]
    assert new.call("run_experiment", plan_id=plan) == record
    assert host.posts() == ["studio/load"]


def test_handles_after_a_reconnect(host, connect, tmp_path):
    link = connect()
    ck = link.checkpoint()
    fresh, expired, restarted = (link.plan(ck, seed=s) for s in (1, 2, 3))
    link.drop()

    # Handles and unexpired plans live on the GPU host, so they outlast the link.
    link = connect()
    assert link.call("inspect_lora", checkpoint=ck)["family"] == "test"
    link.call("run_experiment", plan_id=fresh)
    assert link.settled(experiment(fresh))["state"] == "complete"
    posts = host.posts()

    with closing(sqlite3.connect(host.database())) as db, db:
        db.execute(
            "UPDATE records SET body=json_set(body,'$.expires',1) WHERE id=?",
            (expired,),
        )
    assert "expired" in link.refusal("run_experiment", plan_id=expired)

    host.token = "after-a-restart"
    assert "changed" in link.refusal("run_experiment", plan_id=restarted)

    host.fake.path.write_bytes(b"another checkpoint")
    assert "changed" in link.refusal("inspect_lora", checkpoint=ck)

    # A second host, or one whose state was lost, knows none of them.
    (tmp_path / "second").mkdir()
    other = Host(tmp_path / "second")
    try:
        elsewhere = connect(other)
        for tool, handle in (
            ("run_experiment", dict(plan_id=fresh)),
            ("get_experiment", dict(experiment_id=experiment(fresh))),
            ("inspect_lora", dict(checkpoint=ck)),
        ):
            assert "Unknown handle" in elsewhere.refusal(tool, **handle)
        assert not other.posts()
    finally:
        other.close()
    assert host.posts() == posts


def test_protocol_version_mismatch_is_answered_with_a_supported_one(connect):
    link = connect(protocol="1999-01-01")
    assert link.server["protocolVersion"] == LATEST_PROTOCOL_VERSION
    assert link.server["serverInfo"]["version"] == version("fizgig-mcp")


def test_plan_from_another_adapter_version_is_refused(host, connect):
    """The adapter on the GPU host was replaced between the preview and the launch."""
    link = connect()
    ck = link.checkpoint()
    changed, renamed, unreadable = (link.plan(ck, seed=s) for s in (1, 2, 3))
    link.drop()
    edits = (
        # That version bound other inputs, knew another operation, or stored other fields.
        (changed, "json_set(body,'$.binding','other')", "changed"),
        (renamed, "json_set(body,'$.args.operation','later')", "disabled"),
        (unreadable, "json_remove(body,'$.args.checkpoint')", "Unexpected"),
    )
    with closing(sqlite3.connect(host.database())) as db, db:
        for plan, edit, _ in edits:
            db.execute(f"UPDATE records SET body={edit} WHERE id=?", (plan,))
    link = connect()
    for plan, _, message in edits:
        assert message in link.refusal("run_experiment", plan_id=plan)
        assert host.stored(experiment(plan)) is None
    assert not host.posts()


def test_other_fizgig_revision_is_reported_with_the_plan(host, connect):
    host.fake.commit = "0" * 40
    link = connect()
    reply = link.call(
        "compare_blocks",
        checkpoint=link.checkpoint(),
        prompts=["token jacket"],
        seeds=[1],
        overrides={"a": 0.8},
        width=256,
        height=256,
    )
    assert "HTTP contract may not match" in reply["upstream_warning"]


def test_remote_server_opens_no_port(host, connect):
    """Nothing new listens: the server process holds no listening socket."""
    link = connect()
    link.call("inspect_studio")
    if not Path("/proc/net/tcp").exists():
        pytest.skip("needs /proc")
    listening = {
        row.split()[9]
        for table in ("tcp", "tcp6")
        for row in Path(f"/proc/net/{table}")
        .read_text(encoding="utf-8")
        .splitlines()[1:]
        if row.split()[3] == "0A"
    }
    # exec all the way down: the ssh child is the server process itself.
    assert b"fake_ssh" not in Path(f"/proc/{link.proc.pid}/cmdline").read_bytes()
    folder = Path(f"/proc/{link.proc.pid}/fd")
    held = {os.readlink(fd) for fd in folder.iterdir()}
    sockets = {x.removeprefix("socket:[").rstrip("]") for x in held if "socket" in x}
    assert not sockets & listening
