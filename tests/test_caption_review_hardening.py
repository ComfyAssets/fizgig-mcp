"""Caption review page hardening, on synthetic folders and loopback only."""

import hashlib
import json
import os
import socket
import threading
import time

import pytest
import test_caption_review_web as base
from platform_marks import private_folders
from pydantic import ValidationError
from test_caption_review_web import TRIGGER, ai, eid, load, page_data, photo, request

from fizgig_mcp import caption_review_state as state
from fizgig_mcp import caption_review_web as web
from fizgig_mcp.caption_review_state import (
    HUMAN_FILE,
    Conflict,
    Invalid,
    Malformed,
    Note,
    Review,
    ReviewError,
)

setup = base.setup
server = base.server


def decide(key, attribute="clothing", revision=0, **extra):
    return dict(
        op="decide",
        revision=revision,
        evidence_id=key,
        attribute=attribute,
        mode="change" if "verdict" in extra else "confirm",
        **extra,
    )


def write_ai(s, obs):
    (s["review"] / "observations.json").write_text(json.dumps(obs), encoding="utf-8")


def raw(srv, data, timeout=3.0, host="127.0.0.1"):
    """Send raw bytes; return everything read until close or timeout (None on timeout)."""
    with socket.create_connection((host, srv.server_port), timeout=timeout) as sock:
        if data:
            sock.sendall(data)
        chunks = []
        try:
            while chunk := sock.recv(65536):
                chunks.append(chunk)
        except TimeoutError:
            return None
        return b"".join(chunks)


# ---------------------------------------------------------------- state


def test_confirm_accepts_case_different_ai_phrase(setup):
    a = setup["ids"]["a"]
    write_ai(setup, [ai(a, "matches", caption="Red  Dress")])
    review = load(setup)
    assert review.apply(decide(a))["revision"] == 1
    with pytest.raises(Invalid, match="exactly"):
        review.apply(
            decide(a, revision=1, verdict="matches", caption_phrase="Red dress")
        )


def test_human_change_decides_summary_and_counts_disagreement(setup):
    folder = setup["folder"]
    photo(folder, "d", f"{TRIGGER}, red dress")
    a, d = setup["ids"]["a"], eid(folder, "d")
    write_ai(
        setup,
        [ai(a, "matches", caption="red dress"), ai(d, "matches", caption="red dress")],
    )
    review = load(setup)
    for n, key in enumerate((a, d)):
        review.apply(
            decide(
                key,
                revision=n,
                verdict="contradicts",
                caption_phrase="red dress",
                observed=["red skirt"],
            )
        )
    summary = review.data()["summary"]
    assert summary["visual"]["ai_disagreed"] == 2
    assert summary["visual"]["disputed"] == 0
    assert summary["conclusion"] == "repeatable_issue"
    assert summary["repeatable"][0]["human_confirmed"] == 2


def test_summary_survives_full_ai_file_plus_confirmations(setup):
    folder = setup["folder"]
    obs = []
    for n in range(100):
        photo(folder, f"p{n:03d}", f"{TRIGGER}, coat {n}")
        key = eid(folder, f"p{n:03d}")
        obs += [ai(key, "matches"), ai(key, "matches", "hair")]
    write_ai(setup, obs)
    review = load(setup)
    review.apply(decide(obs[0]["evidence_id"]))
    summary = review.data()["summary"]
    assert "error" not in summary and summary["coverage"]["clothing"]["reviewed"] == 100


@private_folders
def test_overlapping_folders_rejected(setup):
    inner = setup["folder"] / "review"
    inner.mkdir()
    (inner / "observations.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ReviewError, match="inside"):
        Review(setup["folder"], inner, TRIGGER)
    nested = setup["review"] / "data"
    nested.mkdir()
    with pytest.raises(ReviewError, match="inside"):
        Review(nested, setup["review"], TRIGGER)


def test_read_private_rejects_a_file_that_grew(tmp_path, monkeypatch):
    path = tmp_path / "grown.json"
    path.write_bytes(b"x" * 50)
    real = os.fstat

    def small(fd):
        st = real(fd)
        return os.stat_result((st.st_mode, *[0] * 5, 1, *st[7:]))

    monkeypatch.setattr(os, "fstat", small)
    with pytest.raises(ReviewError):
        state.read_private(path, 10)


def test_write_closes_descriptor_when_chmod_fails(setup, monkeypatch):
    review = load(setup)
    real, used = os.fchmod, []

    def refuse(fd, mode):
        used.append(fd)
        if mode == 0o600:
            raise PermissionError("no")
        return real(fd, mode)

    monkeypatch.setattr(os, "fchmod", refuse)
    with pytest.raises(OSError):
        review.apply(dict(op="policy", revision=0, attribute="hair", value="bind"))
    assert len(used) == 2  # the folder and the temporary file
    for fd in used:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert sorted(p.name for p in setup["review"].iterdir()) == ["observations.json"]


def test_blank_and_duplicate_notes(setup):
    with pytest.raises(ValidationError):
        Note(evidence_id=setup["ids"]["a"], attribute="clothing", note="   ")
    review = load(setup)
    review.apply(dict(decide(setup["ids"]["b"]), note="   "))
    saved = json.loads((setup["review"] / HUMAN_FILE).read_text(encoding="utf-8"))
    assert saved["notes"] == []
    note = dict(evidence_id=setup["ids"]["b"], attribute="clothing", note="x")
    saved["notes"] = [note, note]
    (setup["review"] / HUMAN_FILE).write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ReviewError):
        load(setup)


def test_field_limits_give_a_clear_message(setup):
    review = load(setup)
    a = setup["ids"]["a"]
    lines = [f"thing {n}" for n in range(9)]
    with pytest.raises(Invalid, match="8 lines") as info:
        review.apply(decide(a, verdict="omits", observed=lines))
    assert not isinstance(info.value, Malformed)
    with pytest.raises(Invalid, match="120") as info:
        review.apply(decide(a, verdict="omits", observed=["x" * 121]))
    assert not isinstance(info.value, Malformed)
    with pytest.raises(Malformed):
        review.apply(dict(decide(a), path="/etc"))


def test_confirm_rejects_verdict_fields(setup):
    with pytest.raises(Invalid, match="no verdict fields"):
        load(setup).apply(dict(decide(setup["ids"]["b"]), verdict="matches"))


def test_concurrent_saves_are_serialised(setup, monkeypatch):
    review = load(setup)
    real = state.write_atomic

    def slow(*a):
        time.sleep(0.2)
        return real(*a)

    monkeypatch.setattr(state, "write_atomic", slow)
    outcomes = []

    def save(attribute):
        try:
            review.apply(
                dict(op="policy", revision=0, attribute=attribute, value="bind")
            )
            outcomes.append("saved")
        except Conflict:
            outcomes.append("conflict")

    threads = [threading.Thread(target=save, args=(a,)) for a in ("hair", "clothing")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert sorted(outcomes) == ["conflict", "saved"]


def test_data_reuses_cached_image_hashes(setup, monkeypatch):
    review = load(setup)
    calls = []
    real = hashlib.file_digest
    monkeypatch.setattr(
        hashlib, "file_digest", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    first = review.data()
    assert len(calls) == 4
    second = review.data()
    assert len(calls) == 4 and first == second


# ---------------------------------------------------------------- HTTP


def test_idle_connection_times_out(server):
    srv, _ = server
    srv.client_timeout = 0.3
    start = time.monotonic()
    assert raw(srv, b"") == b""
    assert time.monotonic() - start < 2


def test_excess_connections_are_closed(server):
    srv, _ = server
    srv.slots = threading.BoundedSemaphore(1)
    with socket.create_connection(("127.0.0.1", srv.server_port)):
        time.sleep(0.6)
        start = time.monotonic()
        assert raw(srv, b"") == b""
        assert time.monotonic() - start < 2
    time.sleep(0.2)
    assert page_data(srv)["revision"] == 0


def test_oversized_body_is_refused_without_draining(server):
    srv, _ = server
    port = srv.server_port
    head = (
        f"POST {srv.prefix}save HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
        "Content-Length: 100000\r\n\r\n"
    ).encode()
    out = raw(srv, head)
    assert out is not None and out.startswith(b"HTTP/1.0 413")


def test_client_disconnects_are_quiet(server, capsys):
    srv, _ = server
    for error in (BrokenPipeError(), ConnectionResetError(), TimeoutError()):
        try:
            raise error
        except OSError:
            srv.handle_error(None, ("127.0.0.1", 1))
    assert capsys.readouterr().err == ""


SECURITY = ("Content-Security-Policy", "Cache-Control", "X-Frame-Options")


@pytest.mark.parametrize("expired", [False, True])
def test_other_methods_and_bad_requests_look_absent(server, expired):
    srv, s = server
    page_data(srv)
    if expired:
        # serve() stops at the deadline; keep answering to test the per-request expiry check.
        srv.deadline = 0
        time.sleep(0.7)
        stop = threading.Event()

        def loop():
            while not stop.is_set():
                srv.handle_request()

        looping = threading.Thread(target=loop, daemon=True)
        looping.start()
    paths = ["/", srv.prefix, srv.prefix + "data"]
    for method in ("HEAD", "OPTIONS", "PUT", "DELETE", "PATCH"):
        for path in paths:
            status, headers, _ = request(srv, method, path)
            assert status == 404, (method, path)
            assert all(k in headers for k in SECURITY), (method, path)
            assert "caption-review" not in headers.get("Server", "")
    out = raw(srv, b"GARBAGE / HTTP/1.1 extra\r\n\r\n")
    assert out.startswith(b"HTTP/1.1 404") or out.startswith(b"HTTP/1.0 404")
    assert b"Content-Security-Policy" in out and b"caption-review" not in out
    if expired:
        for path in ("data", "image/" + s["ids"]["b"], ""):
            assert request(srv, "GET", srv.prefix + path)[0] == 404
        body = dict(csrf="x", op="policy", revision=0, attribute="hair", value="bind")
        assert request(srv, "POST", srv.prefix + "save", body)[0] == 404
        stop.set()
        looping.join(5)


def test_save_request_checks(server):
    srv, _ = server
    token = page_data(srv)["csrf"]
    save = srv.prefix + "save"
    body = dict(csrf=token, op="policy", revision=0, attribute="hair", value="bind")
    port = srv.server_port
    plain = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", save, body=json.dumps(body), headers=plain)
    assert conn.getresponse().status == 403
    conn.close()
    head = (
        f"POST {save} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        f"Origin: http://127.0.0.1:{port}\r\nContent-Type: application/json\r\n\r\n"
    ).encode()
    assert raw(srv, head).startswith(b"HTTP/1.0 411")
    assert (
        request(srv, "POST", save, {k: v for k, v in body.items() if k != "csrf"})[0]
        == 403
    )
    assert request(srv, "POST", save, dict(body, csrf=1))[0] == 403
    nan = json.dumps(body).replace("0,", "NaN,", 1).encode()
    assert request(srv, "POST", save, raw=nan)[0] == 400
    status, _, _ = request(
        srv,
        "POST",
        save,
        body,
        headers={"Content-Type": "Application/JSON; charset=utf-8"},
    )
    assert status == 200


def test_image_bytes_and_symlink_over_http(server):
    srv, s = server
    page_data(srv)
    status, _, body = request(srv, "GET", srv.prefix + "image/" + s["ids"]["b"])
    assert status == 200 and body == (s["folder"] / "b.jpg").read_bytes()
    target = s["root"] / "secret.png"
    target.write_bytes(b"secret")
    (s["folder"] / "a.png").unlink()
    (s["folder"] / "a.png").symlink_to(target)
    status, _, body = request(srv, "GET", srv.prefix + "image/" + s["ids"]["a"])
    assert status == 404 and b"secret" not in body


def test_allowed_hosts_include_default_port_form():
    assert web.allowed_hosts("192.168.1.5", 80) == {"192.168.1.5", "192.168.1.5:80"}
    assert web.allowed_hosts("::1", 8767) == {"[::1]:8767"}
    assert web.allowed_hosts("10.0.0.2", 8767) == {"10.0.0.2:8767"}


@pytest.mark.parametrize("host", ["0.0.0.0", "::", ""])
def test_wildcard_host_rejected(setup, capsys, host):
    with pytest.raises(SystemExit):
        web.main(
            ["--folder", str(setup["folder"]), "--review", str(setup["review"])]
            + ["--host", host]
        )
    assert "explicit" in capsys.readouterr().err
    with pytest.raises(ValueError):
        web.make_server(load(setup), host, 0, 5)


def ipv6_available():
    try:
        with socket.socket(socket.AF_INET6) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.skipif(not ipv6_available(), reason="no IPv6 loopback")
def test_ipv6_loopback(setup):
    import http.client

    srv = web.make_server(load(setup), "::1", 0, 5)
    thread = threading.Thread(target=web.serve, args=(srv,), daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("::1", srv.server_port, timeout=5)
        conn.request("GET", srv.prefix + "data")
        resp = conn.getresponse()
        assert resp.status == 200 and json.loads(resp.read())["revision"] == 0
        conn.close()
    finally:
        srv.deadline = 0
        thread.join(5)
        srv.server_close()


@private_folders
def test_main_prints_url_only_to_stderr(setup, capsys, monkeypatch):
    monkeypatch.setattr(web, "serve", lambda srv: None)
    web.main(["--folder", str(setup["folder"]), "--review", str(setup["review"])])
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("http://127.0.0.1:")


def test_serve_lets_an_inflight_save_finish(setup):
    srv = web.make_server(load(setup), "127.0.0.1", 0, minutes=5)
    srv.review.lock.acquire()
    srv.deadline = 0
    thread = threading.Thread(target=web.serve, args=(srv,), daemon=True)
    thread.start()
    time.sleep(0.3)
    assert thread.is_alive()
    srv.review.lock.release()
    thread.join(5)
    assert not thread.is_alive()
    srv.server_close()


def test_page_code_never_parses_html(server):
    srv, _ = server
    _, _, js = request(srv, "GET", srv.prefix + "app.js")
    for sink in (
        b"innerHTML",
        b"outerHTML",
        b"insertAdjacentHTML",
        b"eval(",
        b"document.write",
    ):
        assert sink not in js
    _, _, html = request(srv, "GET", srv.prefix)
    assert b"<dialog" in html
