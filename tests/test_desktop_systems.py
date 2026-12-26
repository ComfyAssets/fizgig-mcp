"""Faults that only a Windows or macOS user meets, reproduced here on any system.

The first real runs on both systems found them. Each test imitates the one system fact that
matters; it does not prove the behaviour of the real system.
"""

import json
import os
import socket
import sqlite3
import threading
import time
from functools import partial
from pathlib import PureWindowsPath
from types import SimpleNamespace

import fast_records
import pytest
from test_client_config import FORBIDDEN, without_paths
from test_review_web import Picture, connect, drain, get_image, serving

from fizgig_mcp import caption_files, face_scoring, review_files, review_web, store
from fizgig_mcp.store import Store

FULL_SYNC = 2  # PRAGMA synchronous


def windows_stat(st, by_path):
    """Python 3.12 and later on Windows: stat() of a path gives the creation time as st_ctime,
    fstat() of the open file gives the time of the last change."""
    created, changed = 1_000, 2_000
    return SimpleNamespace(
        st_mode=st.st_mode,
        st_dev=st.st_dev,
        st_ino=st.st_ino,
        st_size=st.st_size,
        st_mtime_ns=st.st_mtime_ns,
        st_ctime_ns=created if by_path else changed,
        st_birthtime_ns=created,
    )


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"synthetic picture")
    return path


@pytest.mark.parametrize("stamp", [store.identity, caption_files.stat_signature])
def test_a_path_and_its_open_file_have_one_identity_on_windows(
    picture, monkeypatch, stamp
):
    monkeypatch.setattr(review_files, "WINDOWS", True)
    with picture.open("rb") as f:
        opened = stamp(windows_stat(os.fstat(f.fileno()), by_path=False))
    st = picture.stat()
    assert stamp(windows_stat(st, by_path=True)) == opened
    picture.write_bytes(b"another picture")
    assert stamp(windows_stat(picture.stat(), by_path=True)) != opened


@pytest.mark.parametrize("stamp", [store.identity, caption_files.stat_signature])
def test_the_time_of_the_last_change_counts_elsewhere(picture, monkeypatch, stamp):
    monkeypatch.setattr(review_files, "WINDOWS", False)
    st = picture.stat()
    assert stamp(windows_stat(st, by_path=True)) != stamp(windows_stat(st, False))


def test_a_review_server_starts_without_a_name_lookup(monkeypatch):
    """The reverse lookup of the bound address may take seconds, and nothing uses the name."""

    def lookup(*_):
        raise AssertionError("looked up a host name")

    monkeypatch.setattr(socket, "getfqdn", lookup)
    srv = review_web.make_server(None, "127.0.0.1", 0, 5, review_web.Handler)
    try:
        assert srv.server_port == srv.server_address[1] != 0
    finally:
        srv.server_close()


def test_the_stall_timer_restarts_after_each_part_sent():
    """A chunk may take longer than the timeout, as long as parts of it are accepted."""
    body = bytes(range(256)) * 512  # two chunks
    review = SimpleNamespace(
        image=lambda key: ("image/png", body), lock=threading.Lock()
    )
    srv = review_web.make_server(review, "127.0.0.1", 0, 5, Picture)
    # Small buffers on both sides, so that the server really waits for the reader.
    srv.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024)
    srv.client_timeout = 1
    with serving(srv), connect(srv, receive=16 * 1024) as s:
        start = time.monotonic()
        get_image(srv, s)
        out = drain(s, pause=0.08, size=4 * 1024)
        elapsed = time.monotonic() - start
    assert out.partition(b"\r\n\r\n")[2] == body
    assert elapsed > 2 * srv.client_timeout  # so a chunk took longer than one timeout


@pytest.mark.parametrize(
    ("name", "windows", "expected"),
    [
        ("python.exe", True, True),
        ("PYTHON.EXE", True, True),
        ("python", True, False),
        ("notes.txt", True, False),
        ("python", False, True),
    ],
)
def test_only_an_exe_is_a_program_on_windows(tmp_path, name, windows, expected):
    path = tmp_path / name
    path.write_bytes(b"")
    path.chmod(0o755)  # Windows calls every file executable
    assert face_scoring.is_program(path, windows) is expected


def test_records_are_synced_to_the_disk_outside_the_tests(tmp_path, monkeypatch):
    """The tests turn syncing off (fast_records.py). The product must not: a launch that is
    forgotten after a power cut could be sent twice."""
    levels = []

    class Watched(sqlite3.Connection):
        def close(self):
            levels.append(self.execute("PRAGMA synchronous").fetchone()[0])
            super().close()

    connect = partial(fast_records.real_connect, factory=Watched)
    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path))
    Store("http://127.0.0.1:9101").put("exp-1", dict(state="submitted"))
    assert len(levels) >= 3 and set(levels) == {FULL_SYNC}


def test_the_paths_of_a_windows_entry_are_removed_before_the_word_check():
    program = PureWindowsPath(r"D:\a\.venv\Scripts\fizgig-mcp.exe")
    file = PureWindowsPath(r"C:\Users\user\my settings\config.env")
    entry = dict(command=str(program).replace(".exe", ".EXE"), args=[str(file)])
    assert FORBIDDEN.search(json.dumps(entry))
    assert not FORBIDDEN.search(without_paths(json.dumps(entry), program, file))
    entry["env"] = {}
    assert FORBIDDEN.search(without_paths(json.dumps(entry), program, file))
