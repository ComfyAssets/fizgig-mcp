"""Regression tests for pre-v1 code review bug fixes, security guards and performance work."""

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from comfy_fake import edit_profiles
from comfy_fake import make_lab as make_comfy_lab
from dataset_fake import make_lab as make_dataset_lab
from platform_marks import need_private_folders
from test_evaluation_file import body as evaluation_body

from fizgig_mcp import (
    caption_files,
    comfy_profiles,
    dashboard,
    dataset_captions,
    dataset_prep,
    dataset_screen,
    datasets,
    evaluation_build,
    evaluation_file,
    evidence,
    face_scoring,
    matched_evidence,
    preview_quality,
    recipe,
    review_web,
    run_training,
    search_facts,
    settings_form,
    stopping_advice,
    training_compare,
    training_log,
    training_status,
    trigger_score,
)
from fizgig_mcp.client import Client, Problem
from fizgig_mcp.store import Store

# -- Core, client, store, web


def test_store_rejects_path_traversal_image_name(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path))
    store = Store("http://127.0.0.1:8081")
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"sensitive")
    with pytest.raises(Problem, match="Snapshot missing or corrupt"):
        store.read_image("../secret")
    assert not store.unchanged("../secret")
    assert store.intact(secret, "../secret") is None


def test_store_get_many_reads_batch_and_rejects_bad_kind(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path))
    store = Store("http://127.0.0.1:8081")
    a = store.handle("pair", {"x": 1})
    b = store.handle("pair", {"x": 2})
    assert store.get_many("pair", [a, b, a]) == {a: {"x": 1}, b: {"x": 2}}
    with pytest.raises(Problem, match="Wrong handle type"):
        store.get_many("pair", ["exp-" + "0" * 24])


def test_client_login_is_serialized_across_threads(monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "pw")
    logins = 0
    lock = threading.Lock()
    authed = False

    def handle(request):
        nonlocal logins, authed
        if request.url.path == "/":
            return httpx.Response(
                200,
                text='<meta name="fizgig-token" content="tok123">',
            )
        if request.url.path == "/api/login":
            time.sleep(0.03)
            with lock:
                logins += 1
                authed = True
            return httpx.Response(200, json={"ok": True})
        assert authed, "request sent before authenticate() finished"
        return httpx.Response(200, json={"runs": []})

    client = Client(httpx.MockTransport(handle))
    try:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: client.request("runs"), range(4)))
        assert len(results) == 4
        assert logins == 1
    finally:
        client.close()


def test_a_failed_login_again_leaves_no_session(monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "pw")
    restarted = False

    def handle(request):
        if request.url.path == "/":
            token = "new" if restarted else "old"
            return httpx.Response(
                200, text=f'<meta name="fizgig-token" content="{token}">'
            )
        if request.url.path == "/api/login" and restarted:
            raise httpx.ReadTimeout("no answer")
        if request.url.path == "/api/login":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(401 if restarted else 200, json={"runs": []})

    client = Client(httpx.MockTransport(handle))
    try:
        client.request("runs")
        assert client.session
        restarted = True
        with pytest.raises(Problem):
            client.request("runs")
        assert client.session is None  # the old one would still match an old preview
    finally:
        client.close()


def test_review_web_write_body_breaks_on_zero_send():
    class FakeConn:
        def send(self, chunk):
            return 0

    handler = object.__new__(review_web.Handler)
    handler.connection = FakeConn()
    handler.server = type("S", (), {"transfer_timeout": 10})()
    with pytest.raises(BrokenPipeError):
        handler.write_body(b"hello")


def test_review_web_bind_host_lowercases_hostnames():
    assert review_web.bind_host("MyHost.Local") == "myhost.local"
    assert review_web.bind_host("[::1]") == "::1"


def test_dashboard_rejects_invalid_port(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["fizgig-dashboard", "exp-" + "a" * 24, "--port", "99999"]
    )
    with pytest.raises(SystemExit) as exc:
        dashboard.main()
    assert exc.value.code == 2


def test_comfy_list_profiles_all_malformed_reports_unreachable(tmp_path, monkeypatch):
    _, comfy, w, _ = make_comfy_lab(tmp_path, monkeypatch)
    edit_profiles(
        tmp_path,
        lambda p: [p[k]["slots"].pop("seed") for k in list(p)],
    )
    comfy.fault = "down"
    r = w.list_render_profiles()
    assert r["comfyui"] == dict(reachable=False, version=None)


def test_comfy_profiles_cyclic_detects_cycles_and_dags():
    dag = {
        "1": {"inputs": {}},
        "2": {"inputs": {"a": ["1", 0]}},
        "3": {"inputs": {"a": ["2", 0], "b": ["1", 0]}},
    }
    cycle = {
        "1": {"inputs": {"a": ["2", 0]}},
        "2": {"inputs": {"a": ["1", 0]}},
    }
    assert not comfy_profiles.cyclic(dag)
    assert comfy_profiles.cyclic(cycle)


# -- Dataset & Caption security + bugs


def test_datasets_same_path_false_on_empty():
    assert datasets.same_path("", "") is False
    assert datasets.same_path(None, None) is False
    assert datasets.same_path("", os.getcwd()) is False


def test_datasets_file_sha_refuses_symlinks(tmp_path):
    need_private_folders()
    real = tmp_path / "real.png"
    real.write_bytes(b"hello")
    link = tmp_path / "link.png"
    link.symlink_to(real)
    assert datasets.file_sha(real) is not None
    assert datasets.file_sha(link) is None


def test_caption_files_refuses_symlink(tmp_path):
    need_private_folders()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    folder = tmp_path / "ds"
    folder.mkdir()
    (folder / "evil.txt").symlink_to(outside)
    with pytest.raises(Problem, match="link"):
        dataset_captions.caption_files(folder, ".txt")


def test_look_baselines_refuses_traversal_and_symlinks(tmp_path, monkeypatch):
    need_private_folders()
    f, w = make_dataset_lab(tmp_path, monkeypatch)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"x")
    (f.folder / "sym.png").symlink_to(outside)
    (f.folder / dataset_screen.SCORES).write_text(
        json.dumps({"baselines": ["../outside.png", "sym.png", str(outside)]}),
        encoding="utf-8",
    )
    snap = datasets.snapshot(f.folder)
    with pytest.raises(Problem, match="No saved baselines"):
        w.look_baselines(None, f.folder, snap)


def test_dataset_prep_refuses_mask_and_originals_symlinks(tmp_path):
    need_private_folders()
    outside = tmp_path / "outside"
    outside.mkdir()
    folder = tmp_path / "ds"
    folder.mkdir()
    (folder / "a-masklabel.png").symlink_to(outside / "m.png")
    with pytest.raises(Problem, match="link"):
        dataset_prep.refuse_mask_links(folder)
    (folder / "originals").symlink_to(outside)
    with pytest.raises(Problem, match="link"):
        dataset_prep.refuse_prep_links(folder)


def test_look_digest_handles_none_scores():
    rows = [
        {"path": "/a/x.png", "score": None},
        {"path": "/a/x.png", "score": 0.5},
    ]
    assert isinstance(dataset_screen.look_digest(rows), str)


def test_caption_files_mentions_and_trigger_helper():
    assert caption_files.mentions("wearing a red dress outdoors", "clothing")
    assert not caption_files.mentions("sitting on a wooden bench", "clothing")
    pat = caption_files.trigger_pattern("ohwx")
    assert caption_files.trigger_missing_state("ohwx portrait", "ohwx", pat, False) == (
        False,
        False,
    )
    assert caption_files.trigger_missing_state(
        "myohwx portrait", "ohwx", pat, False
    ) == (
        True,
        True,
    )
    assert caption_files.trigger_missing_state("a portrait", "ohwx", pat, False) == (
        True,
        False,
    )


# -- Training, Lifecycle, Settings & Search


def test_settings_form_handles_nan():
    schema = settings_form.FormSchema({"sections": []})
    assert settings_form.shown(schema, "LR", float("nan")) == "unset"
    assert settings_form.shown(schema, "LR", float("inf")) == "unset"
    assert settings_form.same(float("nan"), float("nan")) is True


def test_search_facts_beats_and_evidence_problems_handle_none_sd():
    assert search_facts.beats({"m": (0.1, None)}, {"m": (0.2, None)}) == [0]
    found = {
        "training_differences": {},
        "dataset": {"status": "same"},
        "test_differences": {},
        "render": {"same": True},
        "scoring": {"same": True},
        "unmatched": [],
        "metrics": [
            {
                "metric": "likeness_alone",
                "pairs": 1,
                "missing": {"current": 0, "reference": 0},
                "difference": {"mean": 0.1, "standard_deviation": None},
            }
        ],
    }
    problems = search_facts.evidence_problems(found, [], [{"metric": "likeness_alone"}])
    assert any("not measured on every picture" in p for p in problems)


def test_run_training_other_settings_handles_dict_resolution():
    meta = {
        recipe.RECORD: json.dumps(
            {
                "training_spec": {"rank": 16},
                "resolution": {"w": 1024, "h": 1024},
                "fizgig_version": "10.0.0",
                "fizgig_commit": "abc1234",
                "fizgig_files_changed": False,
            }
        )
    }
    out = run_training.other_settings(meta)
    assert out["resolution"] is None


def test_training_log_logger_precedes_bar_and_checks_user_data(monkeypatch):
    r = training_log.Reader()
    r.line("WARNING:foo:progress 50%| stalled")
    assert r.result()["events"]["warnings"]["count"] == 1
    monkeypatch.setenv("FIZGIG_USER_DATA", "/some/other/place")
    ev = training_log.log_events({"started_at": 100, "lora": "x"}, [])
    assert ev["logs_read"] == 0 and "FIZGIG_USER_DATA" in ev["note"]


def test_training_status_untied_logs_rejects_empty_dir_and_handles_overflow():
    out = training_status.untied_logs({"output_dir": "", "started_at": 100}, [])
    assert out["step"] is not None and out["picture"] is not None
    assert training_status.slope([1e308, -1e308]) is None
    trend = stopping_advice.loss_trend(
        [(i, 1e308 if i < 5 else -1e308) for i in range(10)], 5
    )
    assert trend == {"direction": None, "change": None, "noise": None}


def test_training_compare_valid_measurement_rejects_bool_and_nan():
    assert not training_compare.valid_measurement(
        {"baseline": 0.5, "tweaked": 0.6, "delta": True}
    )
    assert not training_compare.valid_measurement(
        {"baseline": 0.5, "tweaked": 0.6, "delta": float("nan")}
    )


# -- Scoring, Evaluation & Evidence


def test_trigger_score_judge_rejects_nan_even_with_zero_margin():
    assert (
        trigger_score.judge([float("nan"), 80.0], 70.0, above=True, margin=0)
        == "unavailable"
    )
    assert trigger_score.judge([70.0, 80.0], 70.0, above=True, margin=0) == "pass"


def test_evidence_pair_issue_rejects_nonfinite_baseline_and_tweaked(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path))
    store = Store("http://127.0.0.1:8081")
    h = "a" * 64
    owner = "exp-" + "0" * 24
    plan = {
        "operation": "sweep",
        "checkpoint": "ckpt-" + "0" * 24,
        "variants": {"A": {"b": 0.5}},
        "cases": [],
        "block_ids": [],
    }
    case = {"variant": "A", "seed": 1, "prompt": "p"}
    metrics = {"like": {"baseline": float("inf"), "tweaked": 0.5, "delta": None}}
    pair = {
        "experiment_id": owner,
        "case": case,
        "settings": {
            "operation": "sweep",
            "checkpoint": "ckpt-" + "0" * 24,
            "overrides": {"b": 0.5},
        },
        "metrics": metrics,
        "sha256": [h, h],
    }
    handle = store.handle("pair", pair)
    row = {"pair": handle, "metrics": metrics, **case}
    issue, _ = evidence.pair_issue(store, owner, plan, case, row)
    assert issue == "invalid_metrics"


def test_preview_quality_distilled_checkpoint_with_blank_strength():
    q = preview_quality.preview_quality(
        {"family": "flux3", "values": {"SAMPLE_STEPS": "8"}}
    )
    assert q["turbo"] is True and q["conclusive"] is False


def test_evaluation_build_distinct_ids_for_overlapping_duplicate_groups():
    numbers = {"img-1": "i1", "img-2": "i2", "img-3": "i3"}
    base = {
        "signal": "near_duplicate",
        "meaning": "Close pictures.",
        "strength": {},
        "evidence": {"count": 2, "unit": "matching pictures"},
        "against": [],
        "counterexamples": None,
        "proposal": {"action": "look_at", "plan": None},
    }
    f1 = evaluation_build.convert(
        {
            **base,
            "about": {"scope": "picture", "images": ["img-1"], "others": ["img-2"]},
        },
        "ds1",
        numbers,
    )
    f2 = evaluation_build.convert(
        {
            **base,
            "about": {"scope": "picture", "images": ["img-1"], "others": ["img-3"]},
        },
        "ds1",
        numbers,
    )
    assert f1["id"] != f2["id"]


def test_evaluation_file_rejects_duplicate_measured_check():
    doc = evaluation_body()
    doc["measured"].append(dict(doc["measured"][0]))
    with pytest.raises(ValueError, match="used twice"):
        evaluation_file.Evaluation.model_validate(doc)


def test_matched_evidence_pair_cells_flags_duplicate_keys():
    c1 = {
        "key": ("p", 1),
        "prompt": "P1",
        "label": "a",
        "seed": 1,
        "role": "both",
        "state": "ok",
    }
    c2 = {
        "key": ("p", 1),
        "prompt": "P2",
        "label": "b",
        "seed": 1,
        "role": "both",
        "state": "ok",
    }
    r1 = {
        "key": ("p", 1),
        "prompt": "P1",
        "label": "a",
        "seed": 1,
        "role": "both",
        "state": "ok",
    }
    matched, unmatched = matched_evidence.pair_cells([c1, c2], [r1])
    assert matched == []
    assert len(unmatched) == 3
    assert all("duplicate prompt and seed" in u["reason"] for u in unmatched)
    matched, unmatched = matched_evidence.pair_cells([r1], [c1, c2])
    assert matched == [] and len(unmatched) == 3


def test_face_scoring_parse_reply_rejects_nan_and_bool():
    bad_nan = json.dumps(
        {
            "ok": True,
            "thresholds": {"match": 0.42, "swap": 0.03, "blend": 0.35},
            "subjects": [
                {"references": 3, "reference_faces": 3, "own_median": math.nan},
                {"references": 3, "reference_faces": 3, "own_median": 0.7},
            ],
            "cross_similarity": 0.2,
            "images": {},
        }
    )
    with pytest.raises(Problem):
        face_scoring.parse_reply(0, bad_nan, 1)
    bad_bool = json.dumps(
        {
            "ok": True,
            "thresholds": {"match": 0.42, "swap": 0.03, "blend": 0.35},
            "subjects": [
                {"references": True, "reference_faces": 3, "own_median": 0.7},
                {"references": 3, "reference_faces": 3, "own_median": 0.7},
            ],
            "cross_similarity": 0.2,
            "images": {},
        }
    )
    with pytest.raises(Problem):
        face_scoring.parse_reply(0, bad_bool, 1)
