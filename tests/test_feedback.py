"""Synthetic packets, no upstream connection or real review data."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from platform_marks import need_private_folders
from test_caption_review_web import PNG, page_data, request

from fizgig_mcp import feedback as api
from fizgig_mcp import review_web
from fizgig_mcp.review_files import Conflict, Invalid, ReviewError


@pytest.fixture
def packet(tmp_path):
    need_private_folders()
    folder = tmp_path / "new"
    api.main(["--init", "--review", str(folder)])
    return folder


def answer(key="scene", revision=0, selected=None, note=""):
    return dict(
        op="answer",
        id=key,
        revision=revision,
        answer=dict(selected=[0] if selected is None else selected, note=note),
    )


def test_private_progress_submit_and_resume(packet, capsys):
    r = api.Feedback(packet)
    assert not r.responses()
    r.apply(answer(note="private note"))
    assert not api.Feedback(packet).responses()
    assert (packet / api.RESULT).stat().st_mode & 0o777 == 0o600
    with pytest.raises(Invalid):
        r.apply(dict(op="submit", revision=1))
    with pytest.raises(Conflict):
        r.apply(answer())
    r.apply(answer("checks", 1, [0, 1]))
    r.apply(answer("notes", 2, [], "private text"))
    assert not r.responses()
    r.apply(answer("scene", 3, [1]))
    r.apply(dict(op="submit", revision=4))
    saved = api.Feedback(packet).responses()
    assert saved["scene"]["selected"] == ["B · Street scene"]
    assert saved["notes"]["note"] == "private text"
    with pytest.raises(Conflict):
        r.apply(answer(revision=5))
    capsys.readouterr()
    api.main(["--review", str(packet), "--status"])
    out, err = capsys.readouterr()
    assert not out and json.loads(err) == dict(
        answered=3, total=3, revision=5, submitted=True
    )


def test_concurrent_revision(packet):
    def save(i):
        try:
            api.Feedback(packet).apply(answer(selected=[i]))
            return True
        except Conflict:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(save, [0, 1])) == [False, True]


@pytest.mark.parametrize(
    "change",
    [
        answer(selected=[1, 0]),
        answer("checks", selected=[1, 1]),
        answer("notes", selected=[], note="  "),
        answer("notes"),
        answer("missing"),
        answer(selected=[3]),
        answer(selected=[True]),
        dict(answer(), extra=True),
    ],
)
def test_invalid_input(packet, change):
    with pytest.raises(Invalid):
        api.Feedback(packet).apply(change)
    assert not (packet / api.RESULT).exists()


def attach(folder, name):
    path = folder / api.MANIFEST
    body = json.loads(path.read_bytes())
    body["questions"][0]["artifacts"][0]["image"] = name
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.mark.parametrize(
    "name",
    ["../test.png", "/tmp/photo.png", "test.svg", "https://invalid/x.jpg", "link.png"],
)
def test_no_unlisted_or_unsafe_images(packet, name):
    (packet / "link.png").symlink_to(packet / api.MANIFEST)
    attach(packet, name)
    with pytest.raises(ReviewError):
        api.Feedback(packet)


def test_stale_image_and_manifest(packet):
    photo = packet / "private.png"
    photo.write_bytes(PNG)
    attach(packet, photo.name)
    r = api.Feedback(packet)
    r.apply(answer())
    key = r.data()["questions"][0]["artifacts"][0]["image_id"]
    assert photo.name not in json.dumps(r.data())
    assert r.image(key) == ("image/png", PNG)
    photo.write_bytes(b"changed")
    with pytest.raises(KeyError):
        r.image(key)
    with pytest.raises(ReviewError):
        r.apply(answer(revision=1))
    with pytest.raises(ReviewError):
        api.Feedback(packet)
    photo.write_bytes(PNG)
    with (packet / api.MANIFEST).open("a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(ReviewError):
        r.responses()
    with pytest.raises(ReviewError):
        api.Feedback(packet)


JPEG = b"\xff\xd8\xff\xe0synthetic"
WEBP = b"RIFF\x10\x00\x00\x00WEBPVP8 synthetic"
GIF = b"GIF89a synthetic"
HEIC = b"\x00\x00\x00\x18ftypheic synthetic"


@pytest.mark.parametrize(
    "name,body", [("a.png", PNG), ("a.jpg", JPEG), ("a.jpeg", JPEG), ("a.webp", WEBP)]
)
def test_images_matching_their_extension_are_accepted(packet, name, body):
    (packet / name).write_bytes(body)
    attach(packet, name)
    (key,) = [k for k, _ in api.Feedback(packet).images.values()]
    assert api.Feedback(packet).image(key)[1] == body


@pytest.mark.parametrize(
    "name,body",
    [
        ("a.png", b"plain text"),
        ("a.png", JPEG),
        ("a.png", GIF),
        ("a.jpg", HEIC),
        ("a.jpeg", PNG),
        ("a.webp", b"RIFF\x10\x00\x00\x00WAVEfmt "),
        ("a.webp", GIF),
    ],
)
def test_undecodable_image_is_refused_before_sharing(packet, name, body, capsys):
    (packet / name).write_bytes(body)
    attach(packet, name)
    with pytest.raises(ReviewError, match="does not match its extension"):
        api.Feedback(packet)
    with pytest.raises(SystemExit):
        api.main(["--review", str(packet), "--status"])
    assert "does not match its extension" in capsys.readouterr().err


def test_folder_privacy_is_rechecked_while_serving(packet):
    photo = packet / "private.png"
    photo.write_bytes(PNG)
    attach(packet, photo.name)
    r = api.Feedback(packet)
    key = r.data()["questions"][0]["artifacts"][0]["image_id"]
    packet.chmod(0o750)
    for act in (r.data, lambda: r.image(key), lambda: r.apply(answer())):
        with pytest.raises(ReviewError, match="no longer private"):
            act()
    assert not (packet / api.RESULT).exists()


def test_init_never_replaces_or_reads_public_folder(packet):
    with pytest.raises(SystemExit):
        api.main(["--init", "--review", str(packet)])
    packet.chmod(0o755)
    with pytest.raises(ReviewError):
        api.Feedback(packet)


def test_transport(packet):
    r = api.Feedback(packet)
    srv = review_web.make_server(r, "127.0.0.1", 0, 5, api.FeedbackHandler)
    thread = threading.Thread(target=review_web.serve, args=(srv,), daemon=True)
    thread.start()
    try:
        for path in ["", "review.js", "review.css", "app.js", "app.css"]:
            code, h, body = request(srv, "GET", srv.prefix + path)
            assert code == 200 and "unsafe-inline" not in h["Content-Security-Policy"]
            assert b"innerHTML" not in body
        for path in [
            "feedback.json",
            "answers.json",
            "image/" + "0" * 64,
            "../review.js",
        ]:
            assert request(srv, "GET", srv.prefix + path)[0] == 404
        data = page_data(srv)
        assert "evidence" not in data
        path = srv.prefix + "save"
        change = dict(answer(), csrf=data["csrf"])
        assert request(srv, "POST", path, answer())[0] == 403
        assert (
            request(srv, "POST", path, change, headers={"Origin": "https://invalid"})[0]
            == 403
        )
        assert request(srv, "POST", path, change)[0] == 200
        assert request(srv, "POST", path, change)[0] == 409
        assert (
            request(srv, "GET", srv.prefix + "data", headers={"Host": "invalid"})[0]
            == 404
        )
    finally:
        srv.deadline = 0
        thread.join(3)
        srv.server_close()
