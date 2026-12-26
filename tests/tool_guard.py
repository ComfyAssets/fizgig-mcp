"""Holds every tool to its declaration in server.TOOLS while the whole suite runs.

conftest.py installs it. A tool declared READ or PREVIEW that saves another kind of record, a
review, a picture or a feedback packet, or that asks Fizgig or ComfyUI to change something, fails the test
that called it. Work done later by run_experiment's worker thread belongs to no tool call.
"""

import functools
import threading

from fizgig_mcp import client, packet, server
from fizgig_mcp.comfy_client import ComfyClient
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store

# Local bookkeeping. Handles are ids for things a reply names; they are derived from content.
HANDLES = frozenset({"run", "ckpt", "ref", "ds", "hyp"})
# A preview's own record, and what run_experiment compares before it starts.
PLANS = HANDLES | {"plan", "dsp", "cfp", "clp", "form", "setup"}
# ComfyClient's calls that change something; scan_loras does so with a GET.
COMFY_CHANGES = ("submit", "free", "save_words", "scan_loras")
ALLOWED = {server.READ: HANDLES, server.PREVIEW: PLANS}

calling = threading.local()


def refuse(what: str) -> None:
    tool = getattr(calling, "tool", None)
    if tool and server.TOOLS[tool] in ALLOWED:
        raise AssertionError(f"{tool} is declared read-only but {what}")


def guard_tool(name, method):
    @functools.wraps(method)
    def call(*args, **kwargs):
        outer = getattr(calling, "tool", None)
        calling.tool = outer or name  # the tool the client called answers for the rest
        try:
            return method(*args, **kwargs)
        finally:
            calling.tool = outer

    return call


def before(owner, name, check):
    """Run check with the call's arguments before owner.name."""
    real = getattr(owner, name)

    @functools.wraps(real)
    def call(*args, **kwargs):
        check(*args, **kwargs)
        return real(*args, **kwargs)

    setattr(owner, name, call)


def check_record(store, key, value):
    kind = key.partition("-")[0]
    tool = getattr(calling, "tool", None)
    if tool and kind not in ALLOWED.get(server.TOOLS[tool], {kind}):
        refuse(f"saved a {kind} record")


def check_request(route, payload):
    if not client.is_read(route, payload):
        refuse(f"sent {route}")


def install() -> None:
    for name in server.TOOLS:
        setattr(Workbench, name, guard_tool(name, getattr(Workbench, name)))
    before(Store, "put", check_record)
    before(Store, "save_reviews", lambda *a: refuse("saved reviews"))
    before(Store, "image", lambda *a: refuse("saved a picture"))
    before(packet, "create", lambda *a: refuse("wrote a feedback packet"))
    before(client, "check_post", check_request)
    for name in COMFY_CHANGES:
        before(
            ComfyClient, name, lambda *a, n=name, **k: refuse(f"asked ComfyUI to {n}")
        )
