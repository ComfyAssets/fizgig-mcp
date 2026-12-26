"""check_trigger_tokens: the tokenizer helper mocked, and the helper itself on a stub fizgig."""

import ast
import json
import subprocess
import sys

import pytest
from dataset_fake import make_lab

from fizgig_mcp import trigger_tokens
from fizgig_mcp.client import Problem
from fizgig_mcp.trigger_tokens import HELPER, assess


def row(trigger, pieces, joined=None, whole=None, start=None, single=()):
    return dict(
        trigger=trigger,
        pieces=pieces,
        start_pieces=start or pieces,
        joined_pieces=joined,
        class_word_whole=whole,
        single_token_forms=list(single),
    )


class Helper:
    def __init__(self):
        self.requests, self.rows, self.code, self.stdout = [], {}, 0, None
        self.raise_ = None

    def __call__(self, cmd, **kw):
        self.cmd, self.kw = cmd, kw
        if self.raise_:
            raise self.raise_
        request = json.loads(kw["input"])
        self.requests.append(request)
        reply = dict(
            ok=True,
            words=[
                self.rows.get(t, row(t, [t[:2], t[2:]])) for t in request["triggers"]
            ],
            others=[dict(trigger=o, pieces=[o]) for o in request["others"]],
        )
        out = json.dumps(reply) if self.stdout is None else self.stdout
        return subprocess.CompletedProcess(cmd, self.code, out, "noise")


@pytest.fixture
def tok(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch)
    python = tmp_path / "venv" / "bin" / "python.exe"  # as Windows needs
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    (tmp_path / "src" / "fizgig").mkdir(parents=True)
    (tmp_path / "src" / "fizgig" / "face_utils.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("FIZGIG_PYTHON", str(python))
    monkeypatch.delenv("FIZGIG_SOURCE", raising=False)
    helper = Helper()
    monkeypatch.setattr(trigger_tokens.subprocess, "run", helper)
    return f, w, helper


def test_reports_pieces_count_and_collisions(tok):
    f, w, helper = tok
    helper.rows = {
        "zwxem": row("zwxem", ["z", "wx", "em"], ["z", "wx", "em", "woman"], True),
        "river": row("river", ["river"], ["river", "woman"], True, single=["exact"]),
    }
    r = w.check_trigger_tokens(["river", "zwxem"], family="krea2", class_word="woman")
    assert r["family"] == "krea2"
    river, zwxem = r["candidates"]
    assert river["tokens"] == ["river"] and river["token_count"] == 1
    assert "existing_token" in river["problems"] and river["verdict"] == "avoid"
    assert zwxem["token_count"] == 3 and zwxem["problems"] == []
    assert zwxem["verdict"] == "good" and zwxem["class_word_whole"] is True
    assert r["ranking"] == ["zwxem", "river"]


def test_helper_runs_isolated_and_offline_without_secrets(tok, monkeypatch):
    f, w, helper = tok
    monkeypatch.setenv("HF_HOME", "/hf")
    w.check_trigger_tokens(["zwxem"], family="krea2")
    env = helper.kw["env"]
    assert helper.cmd[1:] == ["-I", str(HELPER)]
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HF_HUB_OFFLINE"] == "1"
    assert env["HF_HOME"] == "/hf" and "FIZGIG_PASSWORD" not in env
    assert helper.kw["timeout"] == trigger_tokens.TIMEOUT
    assert not f.posts


def test_family_defaults_to_the_current_model(tok):
    f, w, helper = tok
    assert w.check_trigger_tokens(["zwxem"])["family"] == "test"
    assert helper.requests[0]["family"] == "test"


def test_other_subjects_share_pieces_or_first_letter(tok):
    f, w, helper = tok
    helper.rows = {"rivex": row("rivex", ["riv", "ex"])}
    r = w.check_trigger_tokens(["rivex"], family="krea2", others=["riv"])
    [c] = r["candidates"]
    assert c["shared_pieces"] == ["riv"]
    assert {"shares_piece", "same_first_letter"} <= set(c["problems"])
    assert c["verdict"] == "avoid"


@pytest.mark.parametrize(
    ("rowdata", "problem", "verdict"),
    [
        (row("dlor", ["d", "lor"], ["dlorw", "oman"], False), "breaks_class", "avoid"),
        (row("Rose", ["R", "ose"], single=["lower"]), "existing_token_case", "caution"),
        (row("woman", ["woman"], single=["exact"]), "class_word", "avoid"),
        (row("qzvkxjwp", list("qzvkxjwp")), "many_tokens", "caution"),
        (row("zwapple", ["zw", "apple"]), "known_word_inside", "caution"),
    ],
)
def test_assess_problems(rowdata, problem, verdict):
    out = assess(rowdata, [])
    assert problem in out["problems"] and out["verdict"] == verdict


def test_numbers_and_short_pieces_are_not_words():
    assert assess(row("mab9sa", ["mab", "9", "sa"]), [])["verdict"] == "good"


@pytest.mark.parametrize(
    ("code", "stdout", "match"),
    [
        (2, '{"ok": false, "error": "family_unsupported"}', "no trigger tokenizer"),
        (2, '{"ok": false, "error": "tokenizer_missing"}', "not on this computer"),
        (2, '{"ok": false, "error": "fizgig_import"}', "could not load"),
        (2, '{"ok": false, "error": "/secret/x"}', "failed"),
        (1, "Traceback /home/secret", "without a readable reply"),
        (0, "[1]", "without a readable reply"),
        (0, '{"ok": true}', "malformed"),
        (0, '{"ok": true, "words": [], "others": []}', "malformed"),
    ],
)
def test_helper_failures_are_safe(tok, code, stdout, match):
    _, w, helper = tok
    helper.code, helper.stdout = code, stdout
    with pytest.raises(Problem, match=match) as e:
        w.check_trigger_tokens(["zwxem"], family="krea2")
    assert "secret" not in str(e.value)


def test_timeout_and_start_failure(tok):
    _, w, helper = tok
    helper.raise_ = subprocess.TimeoutExpired("python", 1)
    with pytest.raises(Problem, match="longer than"):
        w.check_trigger_tokens(["zwxem"], family="krea2")
    helper.raise_ = OSError("no")
    with pytest.raises(Problem, match="could not be started"):
        w.check_trigger_tokens(["zwxem"], family="krea2")


def test_needs_fizgig_python(tok, monkeypatch):
    _, w, helper = tok
    monkeypatch.delenv("FIZGIG_PYTHON")
    with pytest.raises(Problem, match="Tokenizer checks are off: set FIZGIG_PYTHON"):
        w.check_trigger_tokens(["zwxem"], family="krea2")
    assert not helper.requests


def test_duplicate_candidates_are_refused(tok):
    _, w, helper = tok
    with pytest.raises(Problem, match="once"):
        w.check_trigger_tokens(["zwxem", "zwxem"], family="krea2")


# -- the helper process, on a stub fizgig package (no transformers, no models)

STUB = """
class Tok:
    vocab = ["woman", "apple", "z", "wx", "em", "a", "p"]
    def __call__(self, text, add_special_tokens=False):
        ids, rest = [], text.lower()
        while rest:
            for i, v in enumerate(self.vocab):
                if rest.startswith((" " + v, v)):
                    ids.append(i)
                    rest = rest[len(v) + rest.startswith(" "):]
                    break
            else:
                raise ValueError("/secret/path " + rest)
        return {"input_ids": ids}
    def decode(self, ids):
        return self.vocab[ids[0]]

_SPECS = {"krea2": 1, "minimax": 1, "gone": 1}

def supported(family):
    return family in _SPECS

def _tokenizer(family):
    print("noise on stdout")
    if family == "gone":
        raise OSError("/secret/path not cached")
    return Tok()

def _pieces(tok, text):
    return [tok.decode([i]) for i in tok(text)["input_ids"]]

def _splits_clean(pieces, trigger, cls):
    return pieces[-1] == cls and "".join(pieces[:-1]) == trigger
"""


@pytest.fixture
def stub(tmp_path):
    families = tmp_path / "stub" / "fizgig" / "families"
    families.mkdir(parents=True)
    (families.parent / "__init__.py").write_text("", encoding="utf-8")
    (families / "__init__.py").write_text("", encoding="utf-8")
    (families / "trigger_check.py").write_text(STUB, encoding="utf-8")

    def run(**request):
        body = dict(
            source=str(tmp_path / "stub"),
            family="krea2",
            triggers=["zwxem"],
            others=[],
            class_word="woman",
        )
        done = subprocess.run(
            [sys.executable, "-I", str(HELPER)],
            input=json.dumps(body | request),
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )
        return done.returncode, json.loads(done.stdout)

    return run


def test_helper_splits_words(stub):
    code, r = stub(triggers=["zwxem", "apple"], others=["wx"])
    assert code == 0 and r["ok"]
    assert r["words"][0] == row(
        "zwxem", ["z", "wx", "em"], ["z", "wx", "em", "woman"], True
    )
    assert r["words"][1]["single_token_forms"] == ["exact", "title"]
    assert r["others"] == [dict(trigger="wx", pieces=["wx"])]


def test_helper_without_a_class_word(stub):
    _, r = stub(class_word=None)
    assert r["words"][0]["joined_pieces"] is None
    assert r["words"][0]["class_word_whole"] is None


def test_helper_maps_minimax_image_to_its_shared_tokenizer(stub):
    assert stub(family="minimax_image")[1]["ok"]


@pytest.mark.parametrize(
    ("request_", "error"),
    [
        (dict(family="vimoo"), "family_unsupported"),
        (dict(family="gone"), "tokenizer_missing"),
        (dict(source="/nowhere"), "fizgig_import"),
        (dict(triggers="zwxem"), "bad_request"),
    ],
)
def test_helper_error_codes(stub, request_, error):
    code, r = stub(**request_)
    assert code == 2 and r == dict(ok=False, error=error)


def test_helper_imports_nothing_from_the_mcp():
    tree = ast.parse(HELPER.read_text(encoding="utf-8"))
    names = {
        n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
    }
    assert not any("fizgig_mcp" in n for n in names)
