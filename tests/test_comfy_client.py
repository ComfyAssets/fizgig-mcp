"""The ComfyUI client: loopback only, a fixed list of routes, one attempt per POST."""

import json

import httpx
import pytest

import fizgig_mcp.comfy_client as comfy_client
from fizgig_mcp.client import Problem, Uncertain
from fizgig_mcp.comfy_client import ComfyClient

KEY = "3f2b8c1e-0f5d-4a55-9d3c-0123456789ab"


def client(reply):
    calls = []

    def handler(req):
        calls.append(req)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return ComfyClient(httpx.MockTransport(handler)), calls


@pytest.mark.parametrize(
    "url",
    [
        "http://192.168.1.5:8188",
        "http://comfy.example:8188",
        "https://127.0.0.1:8188",
        "http://127.0.0.1:8188/path",
        "http://127.0.0.1:8188@evil.example",
        "http://127.0.0.1:99999",
    ],
)
def test_only_a_loopback_origin_is_accepted(monkeypatch, url):
    monkeypatch.setenv("FIZGIG_COMFY_URL", url)
    with pytest.raises(Problem, match="FIZGIG_COMFY_URL"):
        ComfyClient()


def test_the_default_url_is_comfyuis(monkeypatch):
    monkeypatch.delenv("FIZGIG_COMFY_URL", raising=False)
    assert ComfyClient().url == "http://127.0.0.1:8188"
    monkeypatch.setenv("FIZGIG_COMFY_URL", "")  # as .env.example leaves it
    assert ComfyClient().url == "http://127.0.0.1:8188"


def test_submit_sends_its_own_prompt_id_once():
    c, calls = client(httpx.Response(200, json=dict(prompt_id=KEY, number=1)))
    c.submit({"1": {}}, KEY)
    assert len(calls) == 1 and calls[0].url.path == "/prompt"
    assert json.loads(calls[0].content) == dict(prompt={"1": {}}, prompt_id=KEY)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("lost"),
        httpx.ConnectError("refused"),
        httpx.Response(500),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=dict(prompt_id="other")),
    ],
)
def test_an_unconfirmed_submit_is_uncertain_and_not_repeated(reply):
    c, calls = client(reply)
    with pytest.raises(Uncertain):
        c.submit({}, KEY)
    assert len(calls) == 1


def test_a_rejected_graph_names_the_error_type_only():
    c, _ = client(
        httpx.Response(400, json=dict(error=dict(type="invalid_prompt", message="/x")))
    )
    with pytest.raises(Problem, match="invalid_prompt") as e:
        c.submit({}, KEY)
    assert not isinstance(e.value, Uncertain) and "/x" not in str(e.value)


def test_a_reply_over_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(comfy_client, "RESPONSE_LIMIT", 100)
    c, _ = client(httpx.Response(200, content=b"x" * 101))
    with pytest.raises(Uncertain, match="exceeds"):
        c.image("a.png", "", "output")


def test_version_is_optional():
    c, _ = client(httpx.Response(200, json=dict(system=dict(comfyui_version="0.49.0"))))
    assert c.version() == "0.49.0"
    assert client(httpx.Response(404))[0].version() is None
    odd = httpx.Response(200, json=dict(system=dict(comfyui_version="/private")))
    assert client(odd)[0].version() is None


def test_queue_lists_running_and_pending_ids():
    rows = dict(queue_running=[[0, "a", {}]], queue_pending=[[1, "b", {}]])
    assert client(httpx.Response(200, json=rows))[0].queue() == ["a", "b"]


@pytest.mark.parametrize("bad", [{}, dict(queue_running=[], queue_pending=[1]), []])
def test_an_unreadable_queue_is_never_read_as_empty(bad):
    with pytest.raises(Uncertain):
        client(httpx.Response(200, json=bad))[0].queue()


def test_history_is_none_until_the_job_ends():
    assert client(httpx.Response(200, json={}))[0].history(KEY) is None
    job = dict(outputs={}, status={})
    assert client(httpx.Response(200, json={KEY: job}))[0].history(KEY) == job


def test_node_info_quotes_names_and_marks_missing_nodes():
    c, calls = client(httpx.Response(200, json={}))
    assert c.node_info(["A/../b c"]) == {"A/../b c": None}
    assert calls[0].url.raw_path == b"/object_info/A%2F..%2Fb%20c"


def test_free_unloads_models():
    c, calls = client(httpx.Response(200))
    c.free()
    assert json.loads(calls[0].content) == dict(unload_models=True, free_memory=True)


def test_words_need_a_success_reply():
    c, _ = client(httpx.Response(200, json=dict(success=False, error="/x")))
    with pytest.raises(Problem) as e:
        c.save_words("/loras/x.safetensors", ["subjecta"])
    assert "/x" not in str(e.value)
