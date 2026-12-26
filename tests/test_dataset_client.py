"""The HTTP client's dataset routes: the allowlist, the dry-run form and per-route success."""

import httpx
import pytest

from fizgig_mcp import grants
from fizgig_mcp.client import Client, Problem, Uncertain, check_post, is_read

# Routes §2 of the coverage design keeps out of scope: none may ever be sent.
OUT_OF_SCOPE = (
    "runs/continue",
    "runs/delete",
    "runs/purge",
    "queue/add",
    "queue/start",
    "queue/remove",
    "queue/captions",
    "startup",
    "run/now",
    "run/sample_override",
    "app/stop_run",
    "masks/stop",
    "masks/sam_fetch",
    "masks/sam_preview",
    "masks/edit/save",
    "captions/write_all",
    "captions/stop",
    "captions/translate",
    "captioners/download",
    "prefs",
    "prefs/password",
    "restart",
    "upload",
    "mkdir",
    "fetch",
    "pods/start",
    "helper/move",
    "metadata/save",
    "trigger",
    "preset/save",
)


@pytest.mark.parametrize("route", OUT_OF_SCOPE)
def test_out_of_scope_routes_are_refused(route):
    with pytest.raises(Problem, match="not permitted"):
        check_post(route, {"folder": "/x"})


@pytest.mark.parametrize("route", ["captions/replace", "captions/add"])
def test_dry_run_routes_need_a_boolean_apply(route):
    assert is_read(route, {"folder": "/x", "apply": False})
    assert not is_read(route, {"folder": "/x", "apply": True})
    for bad in ({"folder": "/x"}, {"apply": 0}, {"apply": "false"}, {"apply": None}):
        with pytest.raises(Problem, match="not permitted"):
            check_post(route, bad)


def test_prep_never_replaces_originals():
    check_post("prep/run", {"folder": "/x", "mode": "Resize Only", "replace": False})
    for body in (
        {"folder": "/x", "mode": "Resize Only", "replace": True},
        {"folder": "/x", "mode": "Resize Only"},
        {"folder": "/x", "mode": "Face Crop Only", "replace": False},
    ):
        with pytest.raises(Problem, match="not permitted"):
            check_post("prep/run", body)


AI = {
    "folder": "/x",
    "only": ["/x/a.png"],
    "overwrite": True,
    "add_line": False,
    "first_line": False,
}


@pytest.mark.parametrize(
    "change",
    [
        {"only": None},
        {"only": []},
        {"only": ["/y/a.png"]},
        {"only": ["/x/sub/a.png"]},
        {"only": ["/x/a.png", "/y/b.png"]},
        {"only": ["/x/a\n.png"]},
        {"only": ["/x/a.png "]},
        {"only": [3]},
        {"folder": ""},
        {"overwrite": False},
        {"add_line": True},
        {"first_line": True},
    ],
)
def test_ai_captions_always_names_pictures_of_the_folder(change):
    # Upstream captions the whole folder when no valid path is left in only.
    check_post("captions/ai", AI)
    with pytest.raises(Problem, match="not permitted"):
        check_post("captions/ai", {**AI, **change})
    with pytest.raises(Problem, match="not permitted"):
        check_post("captions/ai", {k: v for k, v in AI.items() if k not in change})


def test_unload_takes_no_arguments():
    check_post("captions/unload", {})
    with pytest.raises(Problem, match="not permitted"):
        check_post("captions/unload", {"folder": "/x"})


@pytest.mark.parametrize("name", ["", "../a.png", "sub/a.png", None, ".."])
def test_remove_and_restore_take_plain_names(name):
    check_post("captions/remove", {"folder": "/x", "name": "a.png"})
    check_post("captions/restore", {"folder": "/x", "moved": [["a.png", "a (2).png"]]})
    for route, body in (
        ("captions/remove", {"folder": "/x", "name": name}),
        ("captions/restore", {"folder": "/x", "moved": [["a.png", name]]}),
        ("captions/restore", {"folder": "/x", "moved": [[name, "a.png"]]}),
        ("captions/restore", {"folder": "/x", "moved": []}),
        ("captions/restore", {"folder": "/x"}),
    ):
        with pytest.raises(Problem, match="not permitted"):
            check_post(route, body)


def test_dupes_status_is_a_read():
    assert is_read("dupes/status", {"folder": "/x", "strictness": 4})
    assert not is_read("dupes/scan", {"folder": "/x"})


def test_dataset_grants_exist():
    assert {
        "masks",
        "prep",
        "screen",
        "captions",
        "remove",
        "recaption",
    } <= grants.NAMES


def client_with(reply, monkeypatch):
    monkeypatch.setenv("FIZGIG_URL", "http://127.0.0.1:9101")
    monkeypatch.delenv("FIZGIG_PASSWORD", raising=False)

    def answer(req):
        if req.url.path == "/":
            return httpx.Response(200, text='<meta content="t" name="fizgig-token">')
        return reply(req)

    return Client(httpx.MockTransport(answer))


@pytest.mark.parametrize(
    ("route", "body", "good", "bad"),
    [
        ("masks/make", {"folder": "/x"}, {"ok": True}, {"ok": False}),
        ("prep/run", {"replace": False, "mode": "Resize Only"}, {"ok": True}, {}),
        ("look/scan", {"folder": "/x"}, {"ok": True}, {"started": True}),
        ("captions/save", {"folder": "/x"}, {"ok": True, "queued": ""}, {}),
        ("dupes/scan", {"folder": "/x"}, {"stage": "scanning"}, {"stage": "idle"}),
        ("look/move", {"paths": []}, {"moved": 1, "errors": []}, {"moved": "1"}),
        ("dupes/move", {"paths": []}, {"moved": 0, "errors": []}, {"errors": []}),
        (
            "captions/remove",
            {"folder": "/x", "name": "a.png"},
            {"moved": [["a.png", "a.png"]]},
            {"moved": []},
        ),
        (
            "captions/remove",
            {"folder": "/x", "name": "a.png"},
            {"moved": [["a.png", "a.png"]]},
            {"moved": [["a.png", "../a.png"]]},
        ),
        (
            "captions/restore",
            {"folder": "/x", "moved": [["a.png", "a.png"]]},
            {"restored": []},
            {"restored": 1},
        ),
        ("captions/ai", AI, {"files": 1}, {"files": 0}),
        ("captions/ai", AI, {"files": 1}, {"ok": True}),
        ("captions/unload", {}, {"ok": True}, {}),
        ("captions/unload", {}, {"ok": False}, {"ok": 1}),
        (
            "captions/replace",
            {"apply": True},
            {"applied": True, "changes": []},
            {"applied": False, "changes": []},
        ),
        (
            "captions/add",
            {"apply": True},
            {"applied": True, "changes": []},
            {"ok": True},
        ),
    ],
)
def test_each_write_route_has_its_own_success(monkeypatch, route, body, good, bad):
    replies = iter([good, bad])
    c = client_with(lambda req: httpx.Response(200, json=next(replies)), monkeypatch)
    assert c.request(route, body) == good
    with pytest.raises(Uncertain):
        c.request(route, body)


def test_a_refusal_is_a_problem_not_uncertain(monkeypatch):
    c = client_with(
        lambda req: httpx.Response(400, json={"error": "A prep run is already going."}),
        monkeypatch,
    )
    with pytest.raises(Problem) as caught:
        c.request("masks/make", {"folder": "/x"})
    assert not isinstance(caught.value, Uncertain)


def test_dry_run_reply_needs_no_ok(monkeypatch):
    c = client_with(
        lambda req: httpx.Response(200, json={"changes": [], "applied": False}),
        monkeypatch,
    )
    assert c.request("captions/replace", {"apply": False})["applied"] is False
