"""Tool annotations: every tool is declared, and tool_guard.py checks what each one does."""

import asyncio
import sqlite3
from contextlib import closing

import httpx
import pytest
import test_workbench
from mcp.types import ListToolsRequest
from test_workbench import preview

from fizgig_mcp import server
from fizgig_mcp.comfy_client import ComfyClient

lab = test_workbench.lab

# The tools that may do more than read or preview. Adding one here is a decision, not a default.
WRITERS = {
    "run_experiment": (True, True),  # destructive, idempotent
    "score_experiment": (True, True),
    "get_epoch_results": (True, True),
    "rank_variants": (True, False),
    "continue_search": (True, False),  # each call can start the next training
    "cancel_search": (False, True),
}


async def listed(workbench):
    handler = server.build(workbench).request_handlers[ListToolsRequest]
    reply = await handler(ListToolsRequest(method="tools/list"))
    return {t.name: t.annotations for t in reply.root.tools}


@pytest.fixture
def hints(lab):
    return asyncio.run(listed(lab[1]))


def test_every_tool_is_listed_with_its_declared_hints(hints):
    assert list(hints) == list(server.TOOLS)
    for name, hint in hints.items():
        assert hint == server.TOOLS[name].annotations()
        assert hint.openWorldHint is False
        assert (hint.readOnlyHint, hint.destructiveHint) != (True, True)
        assert not name.startswith("plan_") or server.TOOLS[name] is server.PREVIEW


def test_only_the_known_tools_can_change_anything(hints):
    found = {
        name: (h.destructiveHint, h.idempotentHint)
        for name, h in hints.items()
        if h.readOnlyHint is not True
    }
    assert found == WRITERS


def test_the_guard_catches_a_wrong_declaration(lab, monkeypatch):
    _, w, ck = lab
    key = preview(w, ck)
    monkeypatch.setitem(server.TOOLS, "compare_blocks", server.READ)
    with pytest.raises(AssertionError, match="compare_blocks .* saved a plan record"):
        preview(w, ck)
    monkeypatch.setitem(server.TOOLS, "run_experiment", server.PREVIEW)
    with pytest.raises(AssertionError, match="run_experiment .* saved a exp record"):
        w.run_experiment(key)
    sent = []
    w.comfy = ComfyClient(httpx.MockTransport(lambda r: sent.append(r)))
    monkeypatch.setattr(w.comfy, "queue", w.comfy.free)
    monkeypatch.setenv("FIZGIG_COMFY_URL", "http://127.0.0.1:8188")
    monkeypatch.setitem(server.TOOLS, "compare_blocks", server.PREVIEW)
    with pytest.raises(AssertionError, match="compare_blocks .* ComfyUI to free"):
        preview(w, ck)
    assert not sent


def test_a_preview_leaves_only_its_plan_and_handles(lab):
    f, w, ck = lab
    preview(w, ck)
    kinds = {key.partition("-")[0] for key in keys(w)}
    assert kinds == {"run", "ckpt", "plan"}
    assert not f.posts and not list(w.store.root.glob("*.png"))


def keys(w):
    with closing(sqlite3.connect(w.store.database)) as db:
        return [row[0] for row in db.execute("SELECT id FROM records")]
