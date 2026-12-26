"""Caption review page on synthetic folders only. Real server on an ephemeral loopback port."""

import http.client
import json
import os
import stat
import threading
from pathlib import Path

import pytest
from platform_marks import need_private_folders

from fizgig_mcp import caption_review_web as web
from fizgig_mcp.caption_audit import evidence_id
from fizgig_mcp.caption_review_state import (
    HUMAN_FILE,
    Conflict,
    Invalid,
    Malformed,
    Review,
    ReviewError,
)

TRIGGER = "zqx"
PNG = b"\x89PNG\r\n\x1a\n" + b"synthetic"


def photo(folder, stem, caption, ext=".png", data=None):
    image = folder / f"{stem}{ext}"
    image.write_bytes(data or PNG + stem.encode())
    if caption is not None:
        (folder / f"{stem}.txt").write_text(caption, encoding="utf-8")
    return image


def eid(folder, stem, ext=".png"):
    return evidence_id(folder / f"{stem}{ext}", folder / f"{stem}.txt")


def ai(key, verdict, attribute="clothing", caption=None, observed=()):
    return dict(
        evidence_id=key,
        source="ai",
        attribute=attribute,
        verdict=verdict,
        caption_phrase=caption,
        observed=list(observed),
    )


def tree(root):
    return {
        str(p.relative_to(root)): (
            p.read_bytes() if p.is_file() and not p.is_symlink() else None,
            p.lstat().st_mode,
            p.lstat().st_mtime_ns,
        )
        for p in sorted(root.rglob("*"))
    }


@pytest.fixture
def setup(tmp_path):
    folder = tmp_path / "data"
    review = tmp_path / "review"
    folder.mkdir()
    review.mkdir()
    photo(folder, "a", f"{TRIGGER}, red dress, long hair")
    photo(folder, "b", f"{TRIGGER}, blue jeans", ext=".jpg")
    photo(folder, "c", f"{TRIGGER}, <img src=x onerror=alert(1)> green coat")
    photo(folder, "unobserved", f"{TRIGGER}, nothing")
    a, b, c = eid(folder, "a"), eid(folder, "b", ".jpg"), eid(folder, "c")
    obs = [
        ai(a, "matches", caption="red dress"),
        ai(a, "matches", "hair", caption="long hair"),
        ai(b, "contradicts", caption="blue jeans", observed=["black jeans"]),
        ai(c, "omits", "hair", observed=["short hair"]),
        ai("cap-" + "0" * 24, "matches"),
    ]
    (review / "observations.json").write_text(json.dumps(obs), encoding="utf-8")
    return dict(folder=folder, review=review, ids=dict(a=a, b=b, c=c), root=tmp_path)


def load(s):
    need_private_folders()
    return Review(s["folder"], s["review"], TRIGGER)


# ---------------------------------------------------------------- state


def test_items_map_evidence_ids_and_mark_stale(setup):
    data = load(setup).data()
    ids = setup["ids"]
    assert [i["evidence_id"] for i in data["items"]] == [ids["a"], ids["b"], ids["c"]]
    assert data["stale"][0]["evidence_id"] == "cap-" + "0" * 24
    assert data["items"][0]["caption"] == f"{TRIGGER}, red dress, long hair"
    assert data["items"][1]["attributes"]["clothing"]["ai"]["verdict"] == "contradicts"
    assert data["revision"] == 0
    assert "path" not in json.dumps(data) and str(setup["folder"]) not in json.dumps(
        data
    )


def test_index_matches_caption_audit_evidence_ids(setup):
    review = load(setup)
    index = review.index()
    for stem, ext in (("a", ".png"), ("b", ".jpg"), ("unobserved", ".png")):
        assert eid(setup["folder"], stem, ext) in index


def test_confirm_copies_ai_verdict_as_human(setup):
    review = load(setup)
    b = setup["ids"]["b"]
    out = review.apply(
        dict(
            op="decide", revision=0, evidence_id=b, attribute="clothing", mode="confirm"
        )
    )
    assert out["revision"] == 1
    saved = json.loads((setup["review"] / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["observations"] == [
        dict(
            evidence_id=b,
            source="human",
            attribute="clothing",
            verdict="contradicts",
            caption_phrase="blue jeans",
            observed=["black jeans"],
        )
    ]


def test_change_with_note_and_phrase_validation(setup):
    review = load(setup)
    a = setup["ids"]["a"]
    with pytest.raises(Invalid):
        review.apply(
            dict(
                op="decide",
                revision=0,
                evidence_id=a,
                attribute="clothing",
                mode="change",
                verdict="contradicts",
                caption_phrase="purple dress",
                observed=["red skirt"],
            )
        )
    review.apply(
        dict(
            op="decide",
            revision=0,
            evidence_id=a,
            attribute="clothing",
            mode="change",
            verdict="contradicts",
            caption_phrase="red dress",
            observed=["red skirt"],
            note="it is a skirt",
        )
    )
    saved = json.loads((setup["review"] / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["observations"][0]["observed"] == ["red skirt"]
    assert saved["notes"] == [
        dict(evidence_id=a, attribute="clothing", note="it is a skirt")
    ]


def test_invalid_verdict_shape_rejected(setup):
    review = load(setup)
    with pytest.raises(Invalid):
        review.apply(
            dict(
                op="decide",
                revision=0,
                evidence_id=setup["ids"]["a"],
                attribute="clothing",
                mode="change",
                verdict="omits",
                caption_phrase="red dress",
                observed=[],
            )
        )
    assert not (setup["review"] / HUMAN_FILE).exists()


def test_stale_cannot_be_confirmed(setup):
    review = load(setup)
    with pytest.raises(Invalid):
        review.apply(
            dict(
                op="decide",
                revision=0,
                evidence_id="cap-" + "0" * 24,
                attribute="clothing",
                mode="confirm",
            )
        )


def test_edit_after_load_makes_observation_stale(setup):
    review = load(setup)
    (setup["folder"] / "a.txt").write_text(
        f"{TRIGGER}, red dress, short hair", encoding="utf-8"
    )
    data = review.data()
    assert setup["ids"]["a"] in [s["evidence_id"] for s in data["stale"]]
    with pytest.raises(Invalid):
        review.apply(
            dict(
                op="decide",
                revision=0,
                evidence_id=setup["ids"]["a"],
                attribute="hair",
                mode="confirm",
            )
        )


def test_revision_conflict(setup):
    one, two = load(setup), load(setup)
    c = setup["ids"]["c"]
    one.apply(
        dict(op="decide", revision=0, evidence_id=c, attribute="hair", mode="confirm")
    )
    with pytest.raises(Conflict):
        two.apply(dict(op="policy", revision=0, attribute="hair", value="bind"))
    assert two.data()["revision"] == 1


def test_unknown_fields_rejected(setup):
    with pytest.raises(Malformed):
        load(setup).apply(
            dict(op="policy", revision=0, attribute="hair", value="bind", path="/etc")
        )


def test_folder_policy_and_clear(setup):
    review = load(setup)
    review.apply(dict(op="policy", revision=0, attribute="hair", value="bind"))
    c = setup["ids"]["c"]
    review.apply(
        dict(op="decide", revision=1, evidence_id=c, attribute="hair", mode="confirm")
    )
    data = review.data()
    assert data["policy"] == dict(clothing="auto", hair="bind")
    hair = data["summary"]["policy"]["attributes"]["hair"]
    assert hair["policy_consistent_omissions"] == 1
    review.apply(dict(op="clear", revision=2, evidence_id=c, attribute="hair"))
    saved = json.loads((setup["review"] / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["observations"] == [] and saved["policy"]["hair"] == "bind"


def test_summary_recomputes_with_human(setup):
    review = load(setup)
    before = review.data()["summary"]
    assert before["conclusion"] == "inconclusive"
    assert before["repeatable"] == []
    folder = setup["folder"]
    photo(folder, "d", f"{TRIGGER}, blue jeans", data=PNG + b"d")
    obs = json.loads(
        (setup["review"] / "observations.json").read_text(encoding="utf-8")
    )
    obs.append(
        ai(
            eid(folder, "d"),
            "contradicts",
            caption="blue jeans",
            observed=["black jeans"],
        )
    )
    (setup["review"] / "observations.json").write_text(
        json.dumps(obs), encoding="utf-8"
    )
    review = load(setup)
    assert review.data()["summary"]["conclusion"] == "needs_human_confirmation"
    review.apply(
        dict(
            op="decide",
            revision=0,
            evidence_id=setup["ids"]["b"],
            attribute="clothing",
            mode="confirm",
        )
    )
    review.apply(
        dict(
            op="decide",
            revision=1,
            evidence_id=eid(folder, "d"),
            attribute="clothing",
            mode="confirm",
        )
    )
    summary = review.data()["summary"]
    assert summary["conclusion"] == "repeatable_issue"
    assert summary["repeatable"][0]["human_confirmed"] == 2
    assert set(summary) >= {"coverage", "blocked_by", "visual", "recommendation"}


def test_atomic_write_modes_and_nothing_else_written(setup):
    os.chmod(setup["review"], 0o755)
    before = tree(setup["folder"])
    review = load(setup)
    review.apply(dict(op="policy", revision=0, attribute="clothing", value="bind"))
    assert stat.S_IMODE(os.stat(setup["review"]).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(setup["review"] / HUMAN_FILE).st_mode) == 0o600
    assert sorted(p.name for p in setup["review"].iterdir()) == [
        HUMAN_FILE,
        "observations.json",
    ]
    assert sorted(p.name for p in setup["root"].iterdir()) == ["data", "review"]
    assert tree(setup["folder"]) == before


def test_failed_write_leaves_old_file(setup, monkeypatch):
    review = load(setup)
    review.apply(dict(op="policy", revision=0, attribute="clothing", value="bind"))
    old = (setup["review"] / HUMAN_FILE).read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        review.apply(dict(op="policy", revision=1, attribute="hair", value="bind"))
    assert (setup["review"] / HUMAN_FILE).read_bytes() == old
    assert sorted(p.name for p in setup["review"].iterdir()) == [
        HUMAN_FILE,
        "observations.json",
    ]


def test_rejects_non_ai_input_and_bad_human_file(setup):
    obs = json.loads(
        (setup["review"] / "observations.json").read_text(encoding="utf-8")
    )
    obs[0]["source"] = "human"
    (setup["review"] / "observations.json").write_text(
        json.dumps(obs), encoding="utf-8"
    )
    with pytest.raises(ReviewError):
        load(setup)
    obs[0]["source"] = "ai"
    (setup["review"] / "observations.json").write_text(
        json.dumps(obs), encoding="utf-8"
    )
    (setup["review"] / HUMAN_FILE).write_text(
        '{"revision": 0, "observations": [{"x": 1}]}', encoding="utf-8"
    )
    with pytest.raises(ReviewError):
        load(setup)


def test_image_allowlist_and_symlink(setup):
    review = load(setup)
    review.data()
    mime, body = review.image(setup["ids"]["b"])
    assert mime == "image/jpeg" and body.startswith(PNG)
    with pytest.raises(KeyError):
        review.image(eid(setup["folder"], "unobserved"))
    a = setup["folder"] / "a.png"
    target = setup["root"] / "secret.png"
    target.write_bytes(b"secret")
    a.unlink()
    a.symlink_to(target)
    with pytest.raises(KeyError):
        review.image(setup["ids"]["a"])


# ---------------------------------------------------------------- HTTP


@pytest.fixture
def server(setup):
    srv = web.make_server(load(setup), "127.0.0.1", 0, minutes=5)
    thread = threading.Thread(target=web.serve, args=(srv,), daemon=True)
    thread.start()
    yield srv, setup
    srv.deadline = 0
    thread.join(5)
    srv.server_close()


def request(srv, method, path, body=None, headers=None, raw=None):
    port = srv.server_port
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Host": f"127.0.0.1:{port}"}
    if body is not None or raw is not None:
        hdrs.update(
            {"Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"}
        )
    hdrs.update(headers or {})
    data = raw if raw is not None else (json.dumps(body).encode() if body else None)
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    out = resp.status, dict(resp.getheaders()), resp.read()
    conn.close()
    return out


def page_data(srv):
    status, _, body = request(srv, "GET", srv.prefix + "data")
    assert status == 200
    return json.loads(body)


def test_http_prefix_headers_and_404s(server):
    srv, s = server
    assert len(srv.prefix) > 25
    status, headers, body = request(srv, "GET", srv.prefix)
    assert status == 200 and b"<script" in body and b"innerHTML" not in body
    csp = headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert headers["Cache-Control"].startswith("no-store")
    assert headers["Referrer-Policy"] == "no-referrer"
    assert headers["X-Content-Type-Options"] == "nosniff"
    _, _, js = request(srv, "GET", srv.prefix + "app.js")
    assert b"innerHTML" not in js and b"textContent" in js
    for path in (
        "/",
        "/data",
        srv.prefix[:-2] + "/data",
        srv.prefix + "../data",
        srv.prefix + "image/../../etc/passwd",
        srv.prefix + "nope",
        "/" + "A" * 32 + "/",
    ):
        status, headers, _ = request(srv, "GET", path)
        assert status == 404, path
        assert headers["Cache-Control"].startswith("no-store")


def test_http_host_check(server):
    srv, _ = server
    status, _, _ = request(srv, "GET", srv.prefix, headers={"Host": "evil.example"})
    assert status == 404


def test_http_caption_xss_escaped(server):
    srv, s = server
    status, headers, body = request(srv, "GET", srv.prefix + "data")
    assert headers["Content-Type"].startswith("application/json")
    assert b"<img" not in body and b"\\u003cimg" in body
    data = json.loads(body)
    assert any("<img src=x" in i["caption"] for i in data["items"])


def test_http_image_serving(server):
    srv, s = server
    page_data(srv)
    status, headers, body = request(srv, "GET", srv.prefix + "image/" + s["ids"]["b"])
    assert status == 200 and headers["Content-Type"] == "image/jpeg"
    unobserved = eid(s["folder"], "unobserved")
    for key in (unobserved, "cap-" + "0" * 24, "cap-zz", "..%2f..%2fetc"):
        status, _, _ = request(srv, "GET", srv.prefix + "image/" + key)
        assert status == 404


def test_http_save_flow_csrf_origin_limits(server):
    srv, s = server
    data = page_data(srv)
    token = data["csrf"]
    body = dict(csrf=token, op="policy", revision=0, attribute="hair", value="bind")
    save = srv.prefix + "save"
    assert request(srv, "POST", save, dict(body, csrf="x" * 43))[0] == 403
    assert (
        request(srv, "POST", save, body, headers={"Origin": "http://evil.example"})[0]
        == 403
    )
    assert request(srv, "POST", save, body, headers={"Origin": ""})[0] == 403
    assert (
        request(srv, "POST", save, body, headers={"Content-Type": "text/plain"})[0]
        == 415
    )
    assert request(srv, "POST", save, raw=b"{" + b" " * 70000 + b"}")[0] == 413
    assert request(srv, "POST", save, raw=b"not json")[0] == 400
    assert request(srv, "POST", save, dict(body, extra=1))[0] == 400
    assert request(srv, "POST", "/" + "x" * 32 + "/save", body)[0] == 404
    assert request(srv, "POST", srv.prefix + "data", body)[0] == 404
    status, _, out = request(srv, "POST", save, body)
    assert status == 200 and json.loads(out)["revision"] == 1
    status, _, out = request(srv, "POST", save, body)
    assert status == 409
    bad = dict(
        csrf=token,
        op="decide",
        revision=1,
        evidence_id=s["ids"]["a"],
        attribute="clothing",
        mode="change",
        verdict="contradicts",
        caption_phrase="not in caption",
        observed=["skirt"],
    )
    status, _, out = request(srv, "POST", save, bad)
    assert status == 422 and "caption" in json.loads(out)["error"]
    assert request(srv, "GET", save)[0] == 404


def test_http_expiry(server):
    srv, _ = server
    srv.deadline = 0
    status, _, _ = request(srv, "GET", srv.prefix)
    assert status == 404


def test_http_dataset_unchanged(server):
    srv, s = server
    before = tree(s["folder"])
    data = page_data(srv)
    request(
        srv,
        "POST",
        srv.prefix + "save",
        dict(
            csrf=data["csrf"],
            op="decide",
            revision=0,
            evidence_id=s["ids"]["b"],
            attribute="clothing",
            mode="confirm",
        ),
    )
    for item in data["items"]:
        request(srv, "GET", srv.prefix + "image/" + item["evidence_id"])
    assert tree(s["folder"]) == before


def test_main_rejects_bad_minutes(setup, capsys):
    with pytest.raises(SystemExit):
        web.main(
            [
                "--folder",
                str(setup["folder"]),
                "--review",
                str(setup["review"]),
                "--minutes",
                "0",
            ]
        )


def test_serve_stops_after_expiry(setup):
    srv = web.make_server(load(setup), "127.0.0.1", 0, minutes=5)
    srv.deadline = 0
    thread = threading.Thread(target=web.serve, args=(srv,), daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    srv.server_close()


def test_relative_or_symlinked_folder_rejected(setup):
    link = setup["root"] / "link"
    link.symlink_to(setup["folder"])
    with pytest.raises(ReviewError):
        Review(link, setup["review"], TRIGGER)
    with pytest.raises(ReviewError):
        Review(Path("data"), setup["review"], TRIGGER)
