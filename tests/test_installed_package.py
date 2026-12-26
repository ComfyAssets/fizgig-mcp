"""The packaged server behind the SDK's own stdio client, with a synthetic Fizgig on loopback.

By default it runs the wheel built from this checkout, unpacked outside of it. CI installs the
wheel into a clean environment and names that command in FIZGIG_MCP_COMMAND instead.
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import test_package
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import LATEST_PROTOCOL_VERSION
from platform_marks import child_environment
from test_remote_stdio import WAIT, Host

from fizgig_mcp.server import TOOLS

artifacts = test_package.artifacts
PASSWORD = "fake-pw"
CLOSED = "http://127.0.0.1:9"  # the discard port: nothing answers there


@pytest.fixture(scope="session")
def command(request, tmp_path_factory) -> list[str]:
    """How to start the packaged server; never the checkout's own source."""
    if installed := os.getenv("FIZGIG_MCP_COMMAND"):
        assert not Path(installed).is_relative_to(test_package.ROOT)
        return [installed]
    site = tmp_path_factory.mktemp("installed") / "site"
    with zipfile.ZipFile(request.getfixturevalue("artifacts")[0]) as wheel:
        wheel.extractall(site)
    program = (
        f"import sys; sys.path.insert(0, {str(site)!r}); import fizgig_mcp.cli as cli; "
        f"assert cli.__file__.startswith({str(site)!r}); cli.main()"
    )
    return [sys.executable, "-c", program]


@pytest.fixture
def host(tmp_path):
    h = Host(tmp_path)
    yield h
    h.close()


def environment(host, **changes) -> dict[str, str]:
    """The named settings file, no grants, and nothing of the user's own."""
    return child_environment() | {
        "HOME": str(host.home),
        "USERPROFILE": str(host.home),
        "FIZGIG_CONFIG": str(host.config),
        "FIZGIG_ENABLE": "",
        **changes,
    }


def session(command, host, work, **changes):
    """Run work(client, initialize result) in one session of the real SDK client."""
    params = StdioServerParameters(
        command=command[0],
        args=command[1:],
        env=environment(host, **changes),
        cwd=host.home,
    )

    async def run():
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            return await work(client, await client.initialize())

    return asyncio.run(asyncio.wait_for(run(), 2 * WAIT))


def refusal(reply) -> str:
    assert reply.isError and reply.structuredContent is None
    [content] = reply.content
    assert PASSWORD not in content.text and "Traceback" not in content.text
    return content.text


async def checkpoint(client) -> str:
    runs = (await client.call_tool("list_runs", {})).structuredContent["runs"]
    found = await client.call_tool("list_checkpoints", {"run": runs[0]["run"]})
    return found.structuredContent["items"][0]["checkpoint"]


def test_it_reports_its_version_and_every_tool(command, host):
    async def work(client, hello):
        return hello, (await client.list_tools()).tools

    hello, tools = session(command, host, work)
    shown = subprocess.run(
        [*command, "--version"],
        capture_output=True,
        encoding="utf-8",
        env=environment(host),
        cwd=host.home,
        timeout=WAIT,
        check=True,
    )
    assert hello.serverInfo.name == "fizgig-mcp"
    assert hello.serverInfo.version == shown.stdout.split()[1]
    assert [t.name for t in tools] == list(TOOLS)
    for tool in tools:
        assert tool.annotations == TOOLS[tool.name].annotations(), tool.name
        assert tool.description and tool.inputSchema["additionalProperties"] is False


def test_structured_results_repeat_the_text(command, host):
    async def work(client, _):
        return await client.call_tool("list_runs", {"limit": 1})

    reply = session(command, host, work)
    assert not reply.isError and len(reply.structuredContent["runs"]) == 1
    assert json.loads(reply.content[0].text) == reply.structuredContent
    assert str(host.files) not in reply.content[0].text


def test_an_image_result(command, host):
    host.fake.status.update(state="ready", family="test", shown=1, load_id=1)

    async def work(client, _):
        return await client.call_tool("get_comparison", {"previews": True})

    reply = session(command, host, work)
    assert not reply.isError, reply.content
    images = [c for c in reply.content if c.type == "image"]
    assert [i.mimeType for i in images] == ["image/png"] * 2


@pytest.mark.parametrize(
    "tool, arguments, message",
    [
        ("list_runs", {"limit": "many"}, "Invalid tool arguments"),
        ("list_runs", {"surprise": 1}, "Invalid tool arguments"),
        ("inspect_lora", {}, "Invalid tool arguments"),
        ("inspect_lora", {"checkpoint": "ckpt-" + "0" * 24}, "Unknown handle"),
        ("train_everything", {}, "Unknown tool"),
    ],
)
def test_invalid_calls_are_answered_and_the_session_goes_on(
    command, host, tool, arguments, message
):
    async def work(client, _):
        return (
            await client.call_tool(tool, arguments),
            await client.call_tool("list_experiments", {}),
        )

    refused, after = session(command, host, work)
    assert message in refusal(refused)
    assert not after.isError


def test_execution_is_disabled_without_a_grant(command, host):
    async def work(client, _):
        plan = await client.call_tool(
            "compare_blocks",
            dict(
                checkpoint=await checkpoint(client),
                prompts=["token jacket"],
                seeds=[2718],
                overrides={"a": 0.8},
                width=256,
                height=256,
            ),
        )
        plan_id = plan.structuredContent["plan_id"]
        return plan, await client.call_tool("run_experiment", {"plan_id": plan_id})

    plan, run = session(command, host, work)
    assert plan.structuredContent["enabled"] is False
    assert "Execution disabled" in refusal(run) and "FIZGIG_ENABLE" in refusal(run)
    assert host.posts() == []


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"FIZGIG_PASSWORD": ""}, "Set FIZGIG_PASSWORD"),
        ({"FIZGIG_PASSWORD": "wr0ng-pw"}, "Login failed. Check FIZGIG_PASSWORD"),
        ({"FIZGIG_URL": CLOSED}, f"at {CLOSED}. Check Fizgig and its port"),
    ],
)
def test_connection_problems_say_what_to_do(command, host, changes, message):
    async def work(client, _):
        return (
            await client.call_tool("list_runs", {}),
            await client.call_tool("list_experiments", {}),
        )

    refused, local = session(command, host, work, **changes)
    text = refusal(refused)
    assert message in text and "wr0ng-pw" not in text
    assert str(host.home) not in text
    assert not local.isError  # saved work stays readable without Fizgig


def test_stdout_carries_only_mcp_and_the_server_ends_with_its_input(command, host):
    process = subprocess.Popen(
        command,
        # Unbuffered: Python would otherwise drop a stray print() here and send it in real use.
        env=environment(host, PYTHONUNBUFFERED="1"),
        cwd=host.home,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )
    hello = dict(
        protocolVersion=LATEST_PROTOCOL_VERSION,
        capabilities={},
        clientInfo=dict(name="test", version="0"),
    )
    calls = [
        ("initialize", hello),
        ("tools/list", {}),
        ("tools/call", dict(name="list_runs", arguments={})),
        ("tools/call", dict(name="list_runs", arguments={"limit": "many"})),
        ("tools/call", dict(name="inspect_studio", arguments={})),
        ("tools/call", dict(name="train_everything", arguments={})),
    ]
    try:
        for number, (method, params) in enumerate(calls, 1):
            message = dict(jsonrpc="2.0", id=number, method=method, params=params)
            print(json.dumps(message), file=process.stdin, flush=True)
            reply = json.loads(process.stdout.readline())  # the very next line
            assert (reply["jsonrpc"], reply["id"]) == ("2.0", number)
            assert "result" in reply, reply
            if method == "initialize":
                done = dict(jsonrpc="2.0", method="notifications/initialized")
                print(json.dumps(done), file=process.stdin, flush=True)
        out, err = process.communicate(timeout=WAIT)  # closes stdin
    finally:
        process.kill()
    assert out == "" and process.returncode == 0
    assert PASSWORD not in err and "Traceback" not in err
    assert not re.search(re.escape(str(host.files)), err)
