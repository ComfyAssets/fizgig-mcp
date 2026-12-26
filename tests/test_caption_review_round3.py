"""Caption review page, third review round: stale hash reuse, proposals, hosts, notes."""

import hashlib
import os
from pathlib import Path

import pytest
import test_caption_review_web as base
from platform_marks import private_folders
from pydantic import ValidationError
from test_caption_review_hardening import decide, ipv6_available, raw
from test_caption_review_web import TRIGGER, ai, eid, load, photo

from fizgig_mcp import caption_review_web as web
from fizgig_mcp.caption_audit import audit_captions
from fizgig_mcp.caption_files import stat_signature
from fizgig_mcp.caption_review_state import Invalid, Malformed, Note, load_human

setup = base.setup
server = base.server


def cached(path):
    return (
        stat_signature(os.stat(path)),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


# ---------------------------------------------------------------- 1: hash reuse


def test_changed_image_is_rehashed_despite_cached_hash(setup):
    folder, a = setup["folder"], setup["ids"]["a"]
    obs = [ai(a, "matches", caption="red dress")]
    known = {"a.png": cached(folder / "a.png")}
    fresh = audit_captions(folder, TRIGGER, obs, detail=True, image_hashes=known)
    assert fresh["visual"]["stale_observations"] == 0
    (folder / "a.png").write_bytes(b"\x89PNG\r\n\x1a\nchanged")
    for hashes in (known, {"a.png": known["a.png"][1]}):
        result = audit_captions(folder, TRIGGER, obs, detail=True, image_hashes=hashes)
        assert result["visual"]["stale_observations"] == 1
        assert result["visual"]["reviewed"] == 0


def test_matching_signature_reuses_hash(setup, monkeypatch):
    folder = setup["folder"]
    known = {p.name: cached(p) for p in folder.iterdir() if p.suffix != ".txt"}
    expected = audit_captions(folder, TRIGGER, None, detail=True)
    calls = []
    real = hashlib.file_digest
    monkeypatch.setattr(
        hashlib, "file_digest", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    assert audit_captions(folder, TRIGGER, None, detail=True, image_hashes=known) == (
        expected
    )
    assert calls == []


def test_summary_rehashes_image_changed_after_index(setup):
    review = load(setup)
    before = review.data()["summary"]["visual"]["stale_observations"]
    (setup["folder"] / "a.png").write_bytes(b"\x89PNG\r\n\x1a\nchanged")
    after = review.summary(load_human(setup["review"]))
    # Both of a.png's observations no longer bind to the changed image.
    assert after["visual"]["stale_observations"] == before + 2


# ---------------------------------------------------------------- 2: proposals


def test_overruled_proposal_names_only_the_deciding_source(tmp_path):
    photo(tmp_path, "a", f"{TRIGGER}, blue suit")
    key = eid(tmp_path, "a")
    human = dict(
        ai(key, "contradicts", caption="blue suit", observed=["black suit"]),
        source="human",
    )
    obs = [ai(key, "matches", caption="blue suit"), human]
    result = audit_captions(tmp_path, TRIGGER, obs, detail=True, include_text=True)
    (found,) = result["proposals"]
    assert found["evidence"]["sources"] == ["human"]
    assert found["ai_disagreed"] is True
    assert found["evidence"]["observed"] == ["black suit"]
    agreed = [dict(human, source="ai"), human]
    (both,) = audit_captions(tmp_path, TRIGGER, agreed, detail=True)["proposals"]
    assert both["evidence"]["sources"] == ["ai", "human"]
    assert both["ai_disagreed"] is False


# ---------------------------------------------------------------- 3: hosts


@private_folders
@pytest.mark.parametrize(
    "host", ["::0", "0::0", "0000:0000:0000:0000:0000:0000:0000:0000", "[::]", "0"]
)
def test_non_canonical_wildcard_rejected(setup, capsys, monkeypatch, host):
    monkeypatch.setattr(web, "serve", lambda srv: None)
    with pytest.raises(SystemExit):
        web.main(
            ["--folder", str(setup["folder"]), "--review", str(setup["review"])]
            + ["--host", host, "--port", "0"]
        )
    assert "explicit" in capsys.readouterr().err
    with pytest.raises(ValueError):
        web.make_server(load(setup), host, 0, 5).server_close()


@pytest.mark.skipif(not ipv6_available(), reason="no IPv6 loopback")
@pytest.mark.parametrize("host", ["0:0:0:0:0:0:0:1", "::01", "[::1]", "[0::1]"])
def test_ipv6_host_is_canonical(setup, host):
    srv = web.make_server(load(setup), host, 0, 5)
    try:
        assert srv.allowed_hosts == {f"[::1]:{srv.server_port}"}
        assert srv.host == "::1"
    finally:
        srv.server_close()


@private_folders
@pytest.mark.skipif(not ipv6_available(), reason="no IPv6 loopback")
def test_main_prints_canonical_ipv6(setup, capsys, monkeypatch):
    monkeypatch.setattr(web, "serve", lambda srv: None)
    web.main(
        ["--folder", str(setup["folder"]), "--review", str(setup["review"])]
        + ["--host", "0:0:0:0:0:0:0:1", "--port", "0"]
    )
    assert capsys.readouterr().err.startswith("http://[::1]:")


# ---------------------------------------------------------------- 4: notes


@pytest.mark.parametrize("note", ["hello\nworld", "hello\tworld", "a\x00b", "\x1b[31m"])
def test_note_rejects_control_characters(setup, note):
    a = setup["ids"]["a"]
    with pytest.raises(ValidationError):
        Note(evidence_id=a, attribute="clothing", note=note)
    with pytest.raises(ValidationError):
        Note(evidence_id=a, attribute="clothing", note="   ")
    assert Note(evidence_id=a, attribute="clothing", note=" ok ").note == " ok "


# ---------------------------------------------------------------- 5: HTTP/0.9


@pytest.mark.parametrize("tail", [b"\r\n\r\n", b"\r\nHost: 127.0.0.1\r\n\r\n"])
def test_http09_gets_status_line_and_headers(server, tail):
    srv, _ = server
    for path in (b"/", srv.prefix.encode()):
        out = raw(srv, b"GET " + path + tail)
        assert out.startswith(b"HTTP/1.0 404"), out[:80]
        assert b"Content-Security-Policy:" in out
        assert b"<html" not in out


# ---------------------------------------------------------------- 8: field problems


def test_mistyped_field_is_malformed(setup):
    review = load(setup)
    a = setup["ids"]["a"]
    for extra in (dict(observed=123), dict(note=5), dict(caption_phrase=["x"])):
        with pytest.raises(Malformed):
            review.apply(decide(a, verdict="omits", **extra))


def test_two_fields_over_limit_report_the_first(setup):
    review = load(setup)
    a = setup["ids"]["a"]
    with pytest.raises(Invalid) as caught:
        review.apply(decide(a, verdict="omits", observed=["x"] * 9, note="n" * 201))
    assert not isinstance(caught.value, Malformed)
    assert "8 lines" in str(caught.value)


def test_reference_has_no_repeated_sentence():
    text = (Path(__file__).parents[1] / "docs/reference.md").read_text(encoding="utf-8")
    assert "the host. It loads nothing from outside the host." not in text
