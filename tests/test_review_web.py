"""The shared review server: slow transfers and expiry, on loopback with synthetic data."""

import hashlib
import json
import re
import socket
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from fizgig_mcp import review_web

BODY = bytes(range(256)) * 4096 * 6  # 6 MiB


@contextmanager
def serving(srv):
    """Run a review server in a thread and stop it through its own deadline."""
    thread = threading.Thread(target=review_web.serve, args=(srv,), daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.deadline = 0
        thread.join(5)
        srv.server_close()


class Picture(review_web.Handler):
    image_route = re.compile(r"image/(x)")


@pytest.fixture
def review():
    saved = []

    def apply(body):
        saved.append(body)
        return dict(revision=1)

    return SimpleNamespace(
        lock=threading.Lock(),
        saved=saved,
        data=lambda: dict(revision=0),
        image=lambda key: ("image/png", BODY),
        apply=apply,
    )


@pytest.fixture
def server(review):
    srv = review_web.make_server(review, "127.0.0.1", 0, 5, Picture)
    with serving(srv):
        yield srv


def connect(srv, receive=64 * 1024):
    """A client with a small receive buffer, so the server's writes really wait for it."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive)
    s.settimeout(5)
    s.connect(("127.0.0.1", srv.server_port))
    return s


def get_image(srv, s):
    s.sendall(
        f"GET {srv.prefix}image/x HTTP/1.0\r\n"
        f"Host: 127.0.0.1:{srv.server_port}\r\n\r\n".encode()
    )


def drain(s, pause=0.0, size=64 * 1024):
    parts = []
    try:
        while part := s.recv(size):
            parts.append(part)
            time.sleep(pause)
    except ConnectionResetError:
        pass
    return b"".join(parts)


def test_slow_reader_gets_the_whole_image(server):
    """The client timeout limits a stalled write, not the length of the download."""
    # macOS may wait half a second before it uses a receive window that opened again.
    server.client_timeout = 1
    with connect(server) as s:
        start = time.monotonic()
        get_image(server, s)
        head, _, body = drain(s, pause=0.025).partition(b"\r\n\r\n")
    assert time.monotonic() - start > 2 * server.client_timeout
    assert head.startswith(b"HTTP/1.0 200")
    assert len(body) == len(BODY)
    assert hashlib.sha256(body).digest() == hashlib.sha256(BODY).digest()


def test_stalled_reader_is_dropped_without_a_second_response(server):
    server.client_timeout = 0.3
    with connect(server) as s:
        get_image(server, s)
        time.sleep(1)
        out = drain(s)
    assert len(out) < len(BODY)
    assert out.count(b"HTTP/1.0 ") == 1


def test_a_transfer_has_an_overall_limit(server):
    server.transfer_timeout = 0.3
    with connect(server) as s:
        start = time.monotonic()
        get_image(server, s)
        out = drain(s, pause=0.015)
    assert len(out) < len(BODY)
    assert time.monotonic() - start < 5
    assert out.count(b"HTTP/1.0 ") == 1


@pytest.mark.parametrize("part", ["headers", "body"])
def test_a_slow_request_has_an_overall_limit(server, part):
    server.client_timeout = (
        0.5  # each byte arrives sooner, so only the overall limit helps
    )
    host = f"127.0.0.1:{server.server_port}"
    head = f"POST {server.prefix}save HTTP/1.1\r\nHost: {host}\r\n"
    if part == "body":
        head += (
            f"Origin: http://{host}\r\nContent-Type: application/json\r\n"
            "Content-Length: 1000\r\n\r\n"
        )
    else:
        head += "X-Slow: "
    with connect(server) as s:
        s.sendall(head.encode())
        s.settimeout(0.1)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            try:
                s.sendall(b" ")
                if s.recv(100) == b"":
                    return
            except TimeoutError:
                continue
            except OSError:
                return
        pytest.fail("A slow sender kept its connection past the limit.")


def test_expiry_is_rechecked_after_the_body_arrives(server, review):
    body = json.dumps(dict(csrf=server.csrf, op="x")).encode()
    host = f"127.0.0.1:{server.server_port}"
    head = (
        f"POST {server.prefix}save HTTP/1.0\r\nHost: {host}\r\n"
        f"Origin: http://{host}\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n"
    ).encode()
    with connect(server) as s:
        s.sendall(head + body[:5])
        time.sleep(0.3)  # the handler has passed the first check and waits for the rest
        server.deadline = 0
        s.sendall(body[5:])
        out = drain(s)
    assert out.startswith(b"HTTP/1.0 404")
    assert review.saved == []


def test_save_with_the_same_request_works_before_expiry(server, review):
    """Guards the test above: only the expiry makes that request fail."""
    body = json.dumps(dict(csrf=server.csrf, op="x")).encode()
    host = f"127.0.0.1:{server.server_port}"
    with connect(server) as s:
        s.sendall(
            (
                f"POST {server.prefix}save HTTP/1.0\r\nHost: {host}\r\n"
                f"Origin: http://{host}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode()
            + body
        )
        assert drain(s).startswith(b"HTTP/1.0 200")
    assert review.saved == [dict(op="x")]


def test_failed_response_after_a_save_is_not_reported_as_a_failed_save(review):
    # The save succeeded; a transport error while answering must not send a second response.
    sent = []

    def send(status, body):
        sent.append(status)
        raise OSError("connection gone")

    page = SimpleNamespace(
        server=SimpleNamespace(review=review),
        send=send,
        fail=lambda status, message: sent.append(status),
    )
    with pytest.raises(OSError):
        review_web.Handler.save(page, dict(op="x"))
    assert sent == [200] and len(review.saved) == 1
