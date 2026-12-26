"""Synthetic HTTP contracts based on shootthesound/Fizgig 80b90f5."""

import asyncio
import io
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from PIL import Image
from waiting import settled

from fizgig_mcp.catalog import sha
from fizgig_mcp.client import Client, Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader, Store

DATASET_TOOLS = (
    "get_training_status",
    "get_training_signals",
    "inspect_dataset",
    "plan_masks",
    "plan_image_prep",
    "plan_dataset_screen",
    "plan_caption_edit",
    "plan_picture_removal",
    "plan_picture_restore",
    "plan_recaption",
    "plan_caption_restore",
    "get_mask_info",
    "check_trigger_tokens",
)


class Fake:
    def __init__(self, root):
        self.root = root
        self.path = root / "subject-000001.safetensors"
        self.path.write_bytes(b"synthetic")
        self.report = root / "subject-000001_test_profile.html"
        self.posts = []
        self.setups = {}
        self.gallery = []
        self.scored = []
        self.status = dict(
            state="idle",
            family="",
            primary="",
            donor="",
            load_id=0,
            primary_seq=0,
            shown=0,
            frankenstein="",
            worker_busy=False,
            pending=False,
            rendering=False,
            nolora_busy=False,
            page_waiting=False,
            frank_saving=None,
            baseline_skipped=False,
            tweaked_skipped=False,
            same=False,
            error="",
            primary_blocks=["a", "b"],
        )
        self.profile = {"state": "idle"}
        # Fizgig's other GPU jobs (server.py 56dfb585).
        self.jobs = {
            "prep/status": "idle",
            "look/status": "idle",
            "captions/status": "idle",
            "extract/status": "idle",
        }
        # helper/info (web/helpers.py info()): this GPU working for another computer.
        self.helper = dict(training="", worker=dict(state="", text=""), sharing=[])
        self.queued = []  # Fizgig's training queue
        self.meta = dict(private=str(root), ss_trigger_word="token")
        self.busy = False
        self.expire = False
        self.fault = ""
        self.tint = None
        self.embedder = "test"
        # Model choices Studio keys a load on (studio.layout at 80b90f5).
        self.choices = dict(
            render_choice=None, follow_ck="", follow_look="", follow_turbo=""
        )
        # Upstream /api/prefs returns SETTING_PREFS as strings under "settings" (server.py 80b90f5).
        self.int8 = ""
        self.logins = 0
        # /api/about returns about_info(): version, update, commit (server.py 80b90f5).
        self.commit = "56dfb585b36097ca7ae6d6469b87bb8992097cb6"
        self.gets = []
        self.calls = []  # every request as (method, path), login included
        self.deny = set()  # routes that answer 403 even on a valid session
        # Restart tests: a file another process reads to count simulated POSTs,
        # and a callback that can stop a worker before a POST is acknowledged.
        self.journal = None
        self.hold = None

    def posted(self, path, body):
        self.posts.append((path, body))
        if self.journal:
            with open(self.journal, "a") as out:
                out.write(path + "\n")
                out.flush()
                os.fsync(out.fileno())
        if self.hold:
            self.hold(path)

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        self.calls.append((req.method, path))
        if path == "/":
            return httpx.Response(
                200, text='<meta content="fake-token" name="fizgig-token">'
            )
        assert req.headers["X-Fizgig-Token"] == "fake-token"
        if path == "login":
            self.logins += 1
            assert json.loads(req.content) == {"password": "fake-pw"}
            return httpx.Response(
                200, json={"ok": True}, headers={"set-cookie": "auth=ok; Path=/"}
            )
        assert req.headers["cookie"] == "auth=ok"
        if self.expire:
            self.expire = False
            return httpx.Response(403)
        if req.method == "GET":
            self.gets.append(path)
        if path in self.deny:
            return httpx.Response(403)
        if path == "about" and self.commit == "lost":
            raise httpx.ConnectError("refused")
        if path == "about" and self.commit is None:
            return httpx.Response(404, json=dict(error="Not found"))
        if path == "about" and self.commit == "nested":
            return httpx.Response(200, text="[" * 100_000 + "]" * 100_000)
        if req.method == "POST":
            b = json.loads(req.content)
            self.posted(path, b)
            if path == "studio/setup_save":
                assert b["overwrite"] is False
                if self.fault == "collision":
                    return httpx.Response(200, json={"exists": True})
                self.setups[b["name"]] = b["data"]
                return httpx.Response(200, json={"ok": True, "name": b["name"]})
            if path == "studio/load":
                self.jobs["captions/status"] = "idle"  # captions.unload()
                self.status.update(
                    state="ready", primary=b["primary"], family=b["family"], load_id=1
                )
                return httpx.Response(200, json=dict(ok=True, load_id=1))
            if path == "studio/render":
                self.status["shown"] += 1
                if self.fault == "timeout":
                    raise httpx.ReadTimeout("lost response")
                if self.fault == "skip":
                    self.status["baseline_skipped"] = True
                if self.fault == "queued":
                    return httpx.Response(200, json=dict(ok=True, queued=True))
                return httpx.Response(200, json=dict(ok=True, gen=self.status["shown"]))
            assert path == "profile/run"
            if self.fault == "timeout":
                raise httpx.ReadTimeout("lost response")
            self.report.write_text("report", encoding="utf-8")
            side = self.report.with_suffix(".json")
            side.write_text(
                json.dumps(
                    dict(
                        hash=sha(self.path),
                        version=2,
                        architecture="test",
                        profile_kind="weights"
                        if b["mode"] == "weights"
                        else "rendered",
                        rank_for={"0.95": 4},
                        top_active_blocks=[],
                        groups=[],
                    )
                ),
                encoding="utf-8",
            )
            self.profile = dict(
                state="done",
                result=dict(
                    report=str(self.report),
                    sidecar=str(side),
                    lines=[
                        "Rank: 16 in the file; 95% of the change fits in rank 4, 99% in rank 8."
                    ],
                ),
            )
            return httpx.Response(200, json={"ok": True})
        if path == "studio/image":
            if self.fault == "baseline" and self.status["shown"] == 2:
                return httpx.Response(200, content=self.alternate)
            data = io.BytesIO()
            Image.new(
                "RGB",
                (256, 256),
                "blue" if req.url.params["which"] == "baseline" else self.tint or "red",
            ).save(data, "PNG")
            return httpx.Response(200, content=data.getvalue())
        if path == "studio/metrics":
            if self.fault == "swap" and self.status["shown"] == 2:
                self.status["primary_seq"] += 1
            if self.fault == "stale":
                self.status["shown"] += 1
            if req.url.params.get("ref"):
                self.scored.append(req.url.params["ref"])
                state = self.posts[-1][1]["state"]
                strength = state["blocks"]["a"]["primary_strength"]
                change = (strength - 1) * (
                    0.1 if state["prompt"] == "token person" else 0.4
                )
                return httpx.Response(
                    200,
                    json=dict(
                        embedder=self.embedder,
                        ref_set=True,
                        ref_face=True,
                        like_base=0.6,
                        like_tweak=0.6 + change,
                    ),
                )
            return httpx.Response(
                200, json=dict(clip_base=3, clip_tweak=1, ref_face=False)
            )
        if path == "studio/setup" and req.url.params["name"] not in self.setups:
            return httpx.Response(404, json=dict(error="Could not read the setup"))
        fam = dict(families=[dict(key="test", lora_name_suffix="test")])
        routes = {
            "about": dict(version="v1.0.0", update="", commit=self.commit),
            "schema": fam,
            "studio/setups": dict(setups=[dict(name=k) for k in self.setups]),
            "studio/setup": self.setups.get(req.url.params.get("name")),
            "profile/prefill": dict(baselines=self.gallery),
            "studio/families": fam,
            "profile/info": fam,
            "run": dict(
                running=self.busy, state="idle", web_queue={"items": self.queued}
            ),
            "helper/info": self.helper,
            **{k: dict(state=v) for k, v in self.jobs.items()},
            "prefs": dict(
                abs=dict(profiles_dir=str(self.root)),
                models={},
                studio_autosave={},
                settings=dict(
                    inference_blocks_to_swap="Auto", inference_int8=self.int8
                ),
            ),
            "runs": dict(
                runs=[
                    dict(
                        id="run01",
                        output_dir=str(self.root),
                        image_folder=str(self.root / "dataset"),
                        family="test",
                        lora="subject",
                        result="finished",
                    )
                ]
            ),
            "checkpoints": dict(
                items=[dict(path=str(self.path), kind="lora", size=9, run="subject")]
            ),
            "metadata": dict(meta=self.meta),
            "studio/lorafamily": dict(key="test"),
            "studio/layout": dict(
                key=req.url.params.get("family", "test"),
                groups=[dict(blocks=[dict(id="a"), dict(id="b")])],
                kind="stills",
                sizes=["256"],
                **self.choices,
            ),
            "studio/status": self.status,
            "studio/queue": dict(left=0, job="", waiting=""),
            "royale/status": dict(state="idle"),
            "refmod/status": dict(state="idle"),
            "profile/status": self.profile,
        }
        return httpx.Response(200, json=routes[path])


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", "weights,studio,quick,thorough")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", json.dumps({"local": str(tmp_path)}))
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    f = Fake(tmp_path)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    return f, w, ck


def preview(w, ck):
    return w.compare_blocks(
        ck, ["token jacket", "jacket"], [2718, 3141], {"a": 0.8}, 256, 256
    )["plan_id"]


def finish(w, key):
    return settled(w, w.run_experiment(key)["experiment_id"])


def test_batch(lab):
    f, w, ck = lab
    f.expire = True
    key = preview(w, ck)
    assert not f.posts and f.logins == 2
    r = finish(w, key)
    assert r["state"] == "complete" and r["completed"] == 4
    assert w.run_experiment(key) == r and len(f.posts) == 5
    assert str(f.root) not in json.dumps(r)
    blocks = f.posts[1][1]["state"]["blocks"]
    assert (
        blocks["a"]["primary_strength"] == 0.8 and blocks["b"]["primary_strength"] == 1
    )
    assert not blocks["a"]["donor_enabled"]
    data, images = w.get_comparison(r["pairs"][0]["pair"], True)
    assert (
        data["metrics"]["clip"]["delta"] == -2
        and data["metrics"]["like"]["delta"] is None
    )
    assert len(images) == 2 and images[0] != images[1]


@pytest.mark.parametrize(
    ("fault", "state", "count"),
    [
        ("skip", "unknown", 0),
        ("stale", "unknown", 0),
        ("swap", "partial", 1),
        ("timeout", "unknown", 0),
        ("queued", "unknown", 0),
    ],
)
def test_interruption(lab, fault, state, count):
    f, w, ck = lab
    f.fault = fault
    key = preview(w, ck)
    r = finish(w, key)
    assert r["state"] == state and len(r["pairs"]) == count
    assert w.run_experiment(key) == r and len(f.posts) == count + 2


@pytest.mark.parametrize("mode", ["weights", "quick", "thorough"])
def test_profile(lab, mode):
    f, w, ck = lab
    key = w.profile_lora(ck, mode, None if mode == "weights" else "trigger")["plan_id"]
    r = finish(w, key)
    assert w.get_profile(r["experiment_id"])["profile"]["rank"]["p95"] == 4
    assert w.inspect_lora(ck)["existing_profile"]["rank_for"]["0.95"] == 4
    plan = w.profile_lora(ck)
    assert plan["collision"]
    with pytest.raises(Problem, match="exists"):
        w.run_experiment(plan["plan_id"])
    f.report.with_suffix(".json").write_text("{", encoding="utf-8")
    assert "Malformed" in w.inspect_lora(ck)["warning"]


def test_int8_toggle_keeps_weights_profile(lab):
    # The weights report loads no inference model (profile_run.py at 80b90f5).
    f, w, ck = lab
    key = w.profile_lora(ck, "weights")["plan_id"]
    f.int8 = "1"
    assert finish(w, key)["state"] == "complete"


@pytest.mark.parametrize("mode", ["quick", "thorough"])
def test_int8_toggle_refuses_measured_profile(lab, mode):
    # Measured profiles load through studio.plan(), whose precision follows INT8 (80b90f5).
    f, w, ck = lab
    key = w.profile_lora(ck, mode, "trigger")["plan_id"]
    f.int8 = "1"
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(key)
    assert not f.posts


def test_preflight(lab):
    f, w, ck = lab
    key = preview(w, ck)
    f.busy = True
    assert w.run_experiment(key)["state"] == "busy"
    f.busy = False
    f.status["load_id"] += 1
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(key)
    with pytest.raises(Problem, match="three"):
        w.profile_lora(ck, "quick", "trigger", references=["one"])
    w.enabled.clear()
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(key)
    f.path.write_bytes(b"replacement")
    with pytest.raises(Problem, match="changed"):
        w.inspect_lora(ck)
    assert not f.posts


def test_symlink(lab):
    f, w, ck = lab
    other = f.path.rename(f.path.with_suffix(".other"))
    f.path.symlink_to(other)
    assert w.list_checkpoints(library="local")["items"] == []
    with pytest.raises(Problem):
        w.resolve(ck)


def test_recovery(lab):
    f, w, ck = lab
    w.store.put("exp-x", {"state": "running"})
    with w.store.lock():
        assert Store(w.client.url).get("exp", "exp-x")["state"] == "running"
    assert Store(w.client.url).get("exp", "exp-x")["state"] == "unknown"


def test_stdio(lab):
    f, w, ck = lab
    pair = finish(w, preview(w, ck))["pairs"][0]["pair"]

    async def check():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "fizgig-mcp"),
            cwd=f.root,
            env=os.environ.copy(),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            init = await s.initialize()
            assert init.serverInfo.name == "fizgig-mcp"
            assert init.serverInfo.version == version("fizgig-mcp")
            tools = {t.name: t for t in (await s.list_tools()).tools}
            assert len(tools) == 62
            for name in DATASET_TOOLS:  # reads and previews; run_experiment writes
                assert tools[name].annotations.readOnlyHint, name
            for previews in (False, True):
                r = await s.call_tool(
                    "get_comparison", {"pair": pair, "previews": previews}
                )
                assert not r.isError and r.structuredContent["generation"] == 1
                assert [x.type for x in r.content].count("image") == 2 * previews
            r = await s.call_tool(
                "compare_blocks",
                {
                    "checkpoint": ck,
                    "prompts": ["x"],
                    "seeds": [1],
                    "overrides": {"a": 3},
                    "extra": True,
                },
            )
            assert r.isError

    asyncio.run(check())


def test_library_and_references(lab, monkeypatch):
    f, w, ck = lab
    photos = [f.root / f"ref{x}.png" for x in range(3)]
    for path in photos:
        path.write_bytes(b"synthetic photo")
    monkeypatch.setenv("FIZGIG_REFERENCES", json.dumps(list(map(str, photos))))
    lab2 = Workbench(w.client, w.store)
    refs = lab2.list_runs()["references"]
    external = lab2.list_checkpoints(library="local")["items"][0]["checkpoint"]
    plan = lab2.profile_lora(external, "quick", "person", references=refs)
    assert str(f.root) not in json.dumps(plan)
    photos[0].write_bytes(b"changed")
    with pytest.raises(Problem, match="changed"):
        lab2.run_experiment(plan["plan_id"])
    assert not f.posts


def test_expired_and_full(lab):
    f, w, ck = lab
    key = preview(w, ck)
    entry = w.store.get("plan", key)
    w.store.put(key, {**entry, "expires": 0})
    with pytest.raises(Problem, match="expired"):
        w.run_experiment(key)
    w.store.limit = 0
    with pytest.raises(Problem, match="budget"):
        preview(w, ck)
    assert not f.posts


def test_remote_rejected(monkeypatch):
    monkeypatch.setenv("FIZGIG_URL", "http://localhost.example.org:8081")
    with pytest.raises(Problem):
        Client()


def measured(f, plain="photo of, person"):
    f.report.write_text(
        f'<meta name="fizgig-lora-hash" content="{sha(f.path)}"><h2>Bleed check: “{plain}”</h2><div>Prompt: photo of token, person · 2 seed(s) · 256×256.</div>',
        encoding="utf-8",
    )
    scores = {
        "trigger": {"change": 0.5, "score": 0.2},
        "class": {"change": 0.4, "score": 0.5},
    }
    group = dict(
        id="a", label="A", blocks=["a"], verdict="both", alone=scores, left_out=scores
    )
    f.report.with_suffix(".json").write_text(
        json.dumps(
            dict(
                hash=sha(f.path),
                version=2,
                architecture="test",
                profile_kind="rendered",
                groups=[group],
                gain={"trigger": 0.4, "class": 0.4},
                rank_for={"0.95": 4},
                top_active_blocks=[],
            )
        ),
        encoding="utf-8",
    )


def test_analysis(lab):
    f, w, ck = lab
    measured(f)
    a = w.analyze_profile(ck)
    assert a["trigger"] == "token" and "incomplete" in a["warnings"][0]
    assert a["groups"][0]["bleed_delta"] == -20
    assert a["approved_prefill_references"] == [] and str(f.root) not in json.dumps(a)
    assert w.recommend_adjustments(ck)["variants"] == [
        {"a": 0.9},
        {"a": 0.8},
        {"a": 0.7},
    ]
    f.report.write_text("unverified", encoding="utf-8")
    assert not w.validate_profile(ck)["report"]
    assert not f.posts


def test_profile_comparison(lab):
    f, w, ck = lab
    measured(f, "photo of person")
    f.path = f.root / "second.safetensors"
    f.path.write_bytes(b"another model")
    f.report = f.root / "second_test_profile.html"
    measured(f, "photo of person")
    second = w.list_checkpoints(library="local")["items"][0]["checkpoint"]
    assert w.compare_profiles(ck, second)["gain_delta_points"]["trigger"] == 0
    measured(f, "other control")
    assert w.compare_profiles(ck, second)["gain_delta_points"]["trigger"] is None


def test_profile_comparison_reports_parity_mismatch(lab):
    f, w, ck = lab
    measured(f, "photo of person")
    f.path = f.root / "second.safetensors"
    f.path.write_bytes(b"another model")
    f.report = f.root / "second_test_profile.html"
    measured(f, "photo of person")
    second = w.list_checkpoints(library="local")["items"][0]["checkpoint"]
    f.report.write_text(
        f.report.read_text(encoding="utf-8")
        + '<div class="lab">Rank holding 95%</div><div class="big">5</div>',
        encoding="utf-8",
    )
    c = w.compare_profiles(ck, second)
    assert c["second"]["report_parity"]["status"] == "mismatch"
    assert c["matching_report_settings"] is True
    assert c["parity_mismatch"] == ["second"]
    assert c["gain_delta_points"] == {"trigger": None, "class": None}
    assert "disagree for second" in c["caveat"]
    assert not f.posts


def sweep(w, ck, ref=None):
    return w.sweep_blocks(
        ck,
        "token person",
        "person",
        [101, 102],
        [{"a": 0.9}, {"a": 0.8}, {"a": 0.5}],
        256,
        256,
        ref,
    )


def test_sweep(lab):
    f, w, ck = lab
    photo = f.root / "private.png"
    photo.write_bytes(b"synthetic")
    w.photos = [photo]
    ref = w.list_runs()["references"][0]
    diagnostic = sweep(w, ck, ref)
    assert not diagnostic["training_references"]
    (f.root / "dataset").mkdir()
    for i in range(3):
        pic = f.root / "dataset" / f"{i}.png"
        pic.write_bytes(b"training")
        f.gallery.append(str(pic))
    plan = sweep(w, ck)
    assert plan["training_references"]
    assert plan["renders"] == 24 and not plan["enabled"]
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(plan["plan_id"])
    w.enabled.add("sweep")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["completed"] == 12
    exp = r["experiment_id"]
    ranked = w.rank_variants(exp)
    assert [x["variant"] for x in ranked["ranking"]] == ["B", "A"]
    assert ranked["ranking"][0]["bleed_delta"] == -8
    assert "C" in ranked["excluded"]
    assert "variant" not in f.posts[1][1]["state"]
    sheet, images = w.comparison_grid(exp, 102)
    assert len(images) == 1 and len(sheet["rows"]) == 2
    assert Image.open(io.BytesIO(images[0])).size == (1536, 844)
    pair = r["pairs"][1]["pair"]
    plan = w.save_studio_setup(pair, "New setup")
    assert not plan["enabled"] and plan["overrides"] == {"a": 0.8}
    w.enabled.add("setup")
    assert finish(w, plan["plan_id"])["state"] == "complete"
    data = f.setups["New setup"]
    assert data["values"]["repair_seed_var"] == "101"
    assert data["values"]["repair_primary_var"] == str(f.path)
    assert data["blocks"]["a"]["primary_strength"] == 0.8
    assert data["blocks"]["b"]["primary_strength"] == 1
    with pytest.raises(Problem, match="already exists"):
        w.save_studio_setup(pair, "New setup")
    f.fault = "collision"
    assert finish(w, w.save_studio_setup(pair, "Other")["plan_id"])["state"] == "failed"


def test_sweep_missing_evidence(lab):
    f, w, ck = lab
    w.enabled.add("sweep")
    r = finish(w, sweep(w, ck)["plan_id"])
    assert r["state"] == "complete"
    assert not w.rank_variants(r["experiment_id"])["ranking"]
    with pytest.raises(Problem, match="distinct"):
        w.sweep_blocks(
            ck, "foo", "bar", [1], [{"a": 0.9}, {"a": 0.9, "b": 1}], 256, 256
        )
    with pytest.raises(Problem, match="Unknown block"):
        w.sweep_blocks(ck, "foo", "bar", [1], [{"x": 0.7}], 256, 256)


def test_drift(lab):
    f, w, ck = lab
    f.fault = "baseline"
    data = io.BytesIO()
    Image.new("RGB", (256, 256), "green").save(data, "PNG")
    f.alternate = data.getvalue()
    w.enabled.add("sweep")
    r = finish(w, sweep(w, ck)["plan_id"])
    assert r["state"] == "partial" and r["completed"] == 1 and "Baseline" in r["detail"]
    assert not w.rank_variants(r["experiment_id"])["ranking"]


def test_grid_stdio(lab):
    f, w, ck = lab
    w.enabled.add("sweep")
    exp = finish(w, sweep(w, ck)["plan_id"])["experiment_id"]

    async def check():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "fizgig-mcp"),
            cwd=f.root,
            env=os.environ.copy(),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            await s.initialize()
            result = await s.call_tool(
                "comparison_grid", {"experiment_id": exp, "seed": 101}
            )
            assert not result.isError
            assert [x.type for x in result.content] == ["text", "text", "image"]
            assert result.content[1].text == "Comparison grid"
            result = await s.call_tool(
                "sweep_blocks",
                {
                    "checkpoint": ck,
                    "trigger_prompt": "a",
                    "class_prompt": "b",
                    "seeds": [1],
                    "variants": [{"a": 0.8}] * 6,
                },
            )
            assert result.isError and "5" in result.content[0].text

    asyncio.run(check())


def save_synthetic_sweep(w, record, key):
    """Materialize independent captures after changing synthetic metrics or controls."""
    p = record["plan"]
    p["cases"] = []
    for row in record["pairs"]:
        data = w.store.get("pair", row["pair"])
        row["prompt"] = p[row["role"] + "_prompt"]
        case = {k: row[k] for k in ("seed", "role", "variant", "prompt")}
        p["cases"].append(case)
        settings = {
            k: v for k, v in p.items() if k not in ("cases", "variants", "block_ids")
        }
        settings["overrides"] = p["variants"][row["variant"]]
        data.update(
            experiment_id=key, case=case, metrics=row["metrics"], settings=settings
        )
        row["pair"] = w.store.handle("pair", data)
    w.store.put(
        key,
        dict(
            record, experiment_id=key, completed=len(p["cases"]), total=len(p["cases"])
        ),
    )


def test_ties_disagreements_and_missing(lab):
    f, w, ck = lab
    w.enabled.add("sweep")
    r = finish(w, sweep(w, ck)["plan_id"])
    exp = r["experiment_id"]
    r["plan"]["references"] = ["synthetic"]
    r["plan"]["training_references"] = True
    for row in r["pairs"]:
        row["metrics"] = dict(
            embedder="test",
            like=dict(delta=-0.01 if row["role"] == "trigger" else -0.03),
        )
    save_synthetic_sweep(w, r, exp)
    assert [item["rank"] for item in w.rank_variants(exp)["ranking"]] == [1, 1, 1]
    r["pairs"][0]["metrics"]["like"]["delta"] = None
    r["pairs"][-1]["metrics"]["like"]["delta"] = 0.01
    save_synthetic_sweep(w, r, exp)
    ranking = w.rank_variants(exp)
    assert [x["variant"] for x in ranking["ranking"]] == ["B"]
    assert set(ranking["excluded"]) == {"A", "C"}
    assert ranking["ranking"][0]["separation_delta"] == 2
    for row in r["pairs"]:
        if row["variant"] == "B" and row["role"] == "class":
            row["metrics"]["like"]["delta"] = -0.005
    save_synthetic_sweep(w, r, exp)
    ranking = w.rank_variants(exp)
    assert ranking["ranking"][0]["separation_delta"] == -0.5
    assert any(
        "Variant B did not improve" in warning for warning in ranking["warnings"]
    )


def test_gallery_sweep(lab):
    f, w, ck = lab
    measured(f)
    folder = f.root / "dataset"
    folder.mkdir()
    for n in range(3):
        p = folder / f"{n}.png"
        p.write_bytes(b"synthetic")
        f.gallery.append(str(p))
    info = w.validate_profile(ck)
    assert info["gallery_selection_count"] == 3 and str(folder) not in json.dumps(info)
    w.enabled.add("sweep")
    plan = w.sweep_blocks(
        ck, "token person", "person", [100], [{"a": 0.9}], 256, 256, use_gallery=True
    )
    assert plan["references"] == info["approved_prefill_references"]
    assert not f.scored
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and f.scored == f.gallery * 2
    assert r["pairs"][0]["metrics"]["reference_count"] == 3
    assert w.rank_variants(r["experiment_id"])["ranking"][0]["likeness_delta"] == -1
    key = w.sweep_blocks(
        ck, "token person", "person", [200], [{"a": 0.7}], 256, 256, use_gallery=True
    )["plan_id"]
    outside = f.root / "outside.png"
    outside.write_bytes(b"private")
    f.gallery[0] = str(outside)
    with pytest.raises(Problem, match="Gallery selection"):
        w.run_experiment(key)
    with pytest.raises(Problem, match="Three valid"):
        w.sweep_blocks(
            ck,
            "token person",
            "person",
            [200],
            [{"a": 0.7}],
            256,
            256,
            use_gallery=True,
        )
    assert w.validate_profile(ck)["gallery_selection_count"] == 2


def test_reference_average():
    from fizgig_mcp.studio import score_references

    def api(route, ref):
        return dict(embedder="one", ref_face=ref != 0, like_base=0.5, like_tweak=ref)

    assert score_references(api, [0.3, 0.4, 0.8])["like"]["delta"] == pytest.approx(0)
    assert score_references(api, [0.3, 0.4, 0])["like"]["delta"] is None


def test_upstream_match(lab):
    f, w, ck = lab
    before = posts(f)
    up = w.inspect_studio()["upstream"]
    assert up == dict(
        expected="56dfb585b36097ca7ae6d6469b87bb8992097cb6",
        observed="56dfb585b36097ca7ae6d6469b87bb8992097cb6",
        match=True,
        basis="commit",
    )
    assert w.list_runs()["upstream"] == up
    plan = w.compare_blocks(ck, ["token jacket"], [1], {"a": 0.8}, 256, 256)
    assert "upstream_warning" not in plan
    assert f.gets.count("about") == 1 and posts(f) == before == ["login"]


def posts(f):
    """Every POST the fake saw, login included (f.posts omits login)."""
    return [path for method, path in f.calls if method == "POST"]


def upstream_lab(tmp_path, monkeypatch, commit):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", "weights")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", "{}")
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    f = Fake(tmp_path)
    f.commit = commit
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    up = w.list_runs()["upstream"]
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    return f, w, ck, up


def test_upstream_mismatch_warns_without_blocking(tmp_path, monkeypatch):
    other = "0123456789abcdef0123456789abcdef01234567"
    f, w, ck, up = upstream_lab(tmp_path, monkeypatch, other)
    assert up["match"] is False and up["observed"] == other
    assert w.inspect_studio()["upstream"] == up
    for plan in (
        w.compare_blocks(ck, ["token jacket"], [1], {"a": 0.8}, 256, 256),
        w.profile_lora(ck),
    ):
        assert "56dfb58" in plan["upstream_warning"]
        assert "\n" not in plan["upstream_warning"]
    assert not f.posts
    assert finish(w, w.profile_lora(ck)["plan_id"])["state"] == "complete"
    assert f.gets.count("about") == 1


@pytest.mark.parametrize("commit", [None, "lost", "nested", "", "not-a-hash", 42])
def test_upstream_unknown(tmp_path, monkeypatch, commit):
    f, w, ck, up = upstream_lab(tmp_path, monkeypatch, commit)
    logins = f.logins
    assert up == dict(
        expected="56dfb585b36097ca7ae6d6469b87bb8992097cb6",
        observed=None,
        match="unknown",
        basis="commit",
    )
    plan = w.compare_blocks(ck, ["token jacket"], [1], {"a": 0.8}, 256, 256)
    assert "upstream_warning" not in plan and not f.posts
    assert f.gets.count("about") == 1 and f.logins == logins == 1


def test_upstream_denied_never_reauthenticates(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", "weights")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", "{}")
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    f = Fake(tmp_path)
    f.deny = {"about"}
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    up = w.list_runs()["upstream"]
    session, logins, before = c.session, f.logins, posts(f)
    assert up["match"] == "unknown" and up["observed"] is None
    assert session and logins == 1 and before == ["login"]
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    assert w.inspect_studio()["upstream"] == up
    plan = w.profile_lora(ck)
    assert "upstream_warning" not in plan
    assert c.session == session and f.logins == logins and posts(f) == before
    assert f.gets.count("about") == 1
    assert finish(w, plan["plan_id"])["state"] == "complete"
    assert c.session == session and f.logins == logins
    assert f.gets.count("about") == 1


def test_upstream_rechecks_after_new_session(lab):
    f, w, ck = lab
    before = posts(f)
    assert w.inspect_studio()["upstream"]["match"] is True
    f.commit = "0123456789abcdef0123456789abcdef01234567"
    w.client.session = "restarted"
    assert w.inspect_studio()["upstream"]["match"] is False
    assert f.gets.count("about") == 2 and posts(f) == before


def bare_client(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    f = Fake(tmp_path)
    return f, Client(httpx.MockTransport(f))


def test_no_reauth_without_session_does_no_io(tmp_path, monkeypatch):
    f, c = bare_client(tmp_path, monkeypatch)
    with pytest.raises(Problem):
        c.request("about", reauth=False)
    assert f.calls == [] and f.logins == 0 and c.session is None


def test_upstream_session_cleared_before_dispatch(lab):
    f, w, ck = lab
    w.checked = None
    calls, logins = len(f.calls), f.logins
    real = w.api

    def cleared(*args, **kwargs):
        w.client.session = None  # another request reset the session meanwhile
        return real(*args, **kwargs)

    w.api = cleared
    assert w.upstream()["match"] == "unknown"
    assert f.calls[calls:] == [] and f.logins == logins and w.client.session is None


def test_upstream_concurrent_first_calls_fetch_once(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_LIBRARIES", "{}")
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    f, c = bare_client(tmp_path, monkeypatch)
    started = threading.Event()

    def slow(req):
        if req.url.path == "/api/about":
            started.set()
            time.sleep(0.3)
        return f(req)

    c.http = httpx.Client(
        base_url=c.url, transport=httpx.MockTransport(slow), trust_env=False
    )
    c.login()
    w = Workbench(c, Store(c.url))
    out = {}
    first = threading.Thread(target=lambda: out.update(a=w.list_runs()["upstream"]))
    second = threading.Thread(
        target=lambda: out.update(b=w.inspect_studio()["upstream"])
    )
    first.start()
    assert started.wait(5)
    second.start()
    first.join(10)
    second.join(10)
    assert out["a"] == out["b"] and out["a"]["match"] is True
    assert f.gets.count("about") == 1
    assert w.checked == (c.session, out["a"])


def test_upstream_unexpected_error_is_logged_by_class(lab, capsys):
    f, w, ck = lab
    w.checked = None
    capsys.readouterr()

    def broken(*args, **kwargs):
        raise TypeError("secret /home/someone/private token=abc")

    w.api = broken
    assert w.upstream()["match"] == "unknown"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "fizgig-mcp: upstream commit check failed (TypeError)\n"


def test_dashboard_reader_does_not_recover_or_initialize(lab):
    _, w, _ = lab
    w.store.put("exp-x", {"state": "submitted"})
    reader = SnapshotReader(w.client.url)
    assert reader.get("exp", "exp-x")["state"] == "submitted"
    assert w.store.get("exp", "exp-x")["state"] == "submitted"
    empty = SnapshotReader("http://localhost:19876")
    with pytest.raises(Problem, match="storage unavailable"):
        empty.get("exp", "exp-x")
    assert not empty.root.exists()


@pytest.mark.parametrize("mode", ["quick", "thorough"])
def test_measured_profile_rechecks_choices_after_idle(lab, mode, monkeypatch):
    f, w, ck = lab
    key = w.profile_lora(ck, mode, "trigger")["plan_id"]
    idle = w.idle

    def changed(*args):
        status = idle(*args)
        f.choices["follow_ck"] = "Other checkpoint"
        return status

    monkeypatch.setattr(w, "idle", changed)
    record = finish(w, key)
    assert record["state"] == "failed"
    assert "Model choices changed" in record["detail"]
    assert not f.posts


@pytest.mark.parametrize("mode", ["quick", "thorough"])
@pytest.mark.parametrize(
    "drift,message",
    [
        ("session", "session changed before load"),
        ("models", "render settings changed"),
        ("layout", "render settings changed"),
    ],
)
def test_measured_profile_rechecks_session_and_render_settings_after_idle(
    lab, monkeypatch, mode, drift, message
):
    f, w, ck = lab
    key = w.profile_lora(ck, mode, "trigger")["plan_id"]
    idle, api = w.idle, w.api

    def drifted(route, *args, **kwargs):
        data = api(route, *args, **kwargs)
        if route == "prefs" and drift == "models":
            data["models"] = {"vae": "other"}
        if route == "studio/layout" and drift == "layout":
            data["sizes"] = ["512"]
        return data

    def changed(*args):
        status = idle(*args)
        if drift == "session":
            w.client.session = "replaced"
        else:
            monkeypatch.setattr(w, "api", drifted)
        return status

    monkeypatch.setattr(w, "idle", changed)
    record = finish(w, key)
    assert record["state"] == "failed"
    assert message in record["detail"]
    assert not f.posts


@pytest.mark.parametrize(
    "name,value",
    [
        ("FIZGIG_LIBRARIES", '{"local": ""}'),
        ("FIZGIG_LIBRARIES", '["private"]'),
        ("FIZGIG_REFERENCES", '{"private":true}'),
        ("FIZGIG_REFERENCES", "[null]"),
        ("FIZGIG_REFERENCES", "private"),
        ("FIZGIG_STORAGE_MB", "private"),
        ("FIZGIG_STORAGE_MB", "-2"),
        ("FIZGIG_URL", ""),
        ("FIZGIG_URL", "http://localhost:65536"),
    ],
)
def test_invalid_configuration_is_redacted(lab, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(Problem, match=name) as exc:
        client = Client()
        Workbench(client, Store(client.url))
    assert "private" not in str(exc.value)


def test_unexpected_worker_error_is_redacted(lab, monkeypatch, caplog):
    _, w, ck = lab
    key = preview(w, ck)

    def fail(*args):
        raise RuntimeError("private information")

    monkeypatch.setattr(w, "compare", fail)
    record = finish(w, key)
    assert record["state"] == "unknown"
    assert "RuntimeError" in caplog.text
    assert "private information" not in caplog.text + record["detail"]


@pytest.mark.parametrize("mode", ["weights", "quick", "thorough"])
@pytest.mark.parametrize(
    "fault,expected",
    [("timeout", "unknown"), ("stopped", "failed"), ("failed", "failed")],
)
def test_interrupted_profile_never_resubmitted(lab, monkeypatch, fault, expected, mode):
    f, w, ck = lab
    key = w.profile_lora(ck, mode, None if mode == "weights" else "trigger")["plan_id"]
    api = w.api

    def interrupted(route, *args, **kwargs):
        if route == "profile/status" and f.posts and fault != "timeout":
            return {"state": fault}
        return api(route, *args, **kwargs)

    monkeypatch.setattr(w, "api", interrupted)
    f.fault = fault
    r = finish(w, key)
    assert r["state"] == expected and r["completed"] == 0
    assert w.run_experiment(key) == r
    assert [route for route, _ in f.posts] == ["profile/run"]


def test_inspection_reports_only_loaded_layout_blocks_and_numeric_progress(lab):
    f, w, _ = lab
    assert w.inspect_studio()["primary_blocks"] is None
    f.status.update(
        family="test",
        state="ready",
        primary=str(f.path),
        primary_blocks=["a", "private"],
        shown=3,
        rendering=True,
        progress=[2, 8],
    )
    status = w.inspect_studio()
    assert status["primary_blocks"] == {"available": ["a"], "absent": ["b"]}
    assert status["render_progress"] == [2, 8]
    assert not status["pair_available"]
    assert w.inspect_studio("other")["primary_blocks"] is None
    f.status.update(progress=["private", 8])
    assert w.inspect_studio()["render_progress"] is None
    f.status.update(rendering=False, progress=[2, 8], pending=True)
    assert not w.inspect_studio()["pair_available"]
    assert w.inspect_studio()["render_progress"] is None
    assert not f.posts


def test_profile_html_and_json_consistency(lab):
    f, w, ck = lab
    measured(f)
    assert w.validate_profile(ck)["report_parity"]["status"] == "unverified"
    side = f.report.with_suffix(".json")
    data = json.loads(side.read_text(encoding="utf-8"))
    data["rank_for"]["0.99"] = 8
    side.write_text(json.dumps(data), encoding="utf-8")
    page = f.report.read_text(encoding="utf-8") + (
        '<div class="lab">Rank holding 95%</div><div class="big">4</div>'
        '<div class="lab">Rank holding 99%</div><div class="big">8</div>'
        '<div class="cell tag-both"><img src="synthetic"><b>Only A</b></div>'
    )
    f.report.write_text(page, encoding="utf-8")
    assert w.analyze_profile(ck)["report_parity"]["status"] == "matched"
    for old, new in [
        ('big">4', 'big">5'),
        ("tag-both", "tag-minor"),
        ("Only A", "Only B"),
    ]:
        f.report.write_text(page.replace(old, new), encoding="utf-8")
        assert w.validate_profile(ck)["report_parity"]["status"] == "mismatch"
        assert not w.recommend_adjustments(ck)["variants"]
    assert not f.posts


@pytest.mark.parametrize("mode", ["weights", "quick"])
def test_profile_destination_changes_after_idle(lab, monkeypatch, mode):
    f, w, ck = lab
    key = w.profile_lora(ck, mode, None if mode == "weights" else "trigger")["plan_id"]
    idle, api = w.idle, w.api

    def redirect(route, *args, **kwargs):
        data = api(route, *args, **kwargs)
        if route == "prefs":
            data["abs"]["profiles_dir"] = str(f.root / "changed")
        return data

    def changed(*args):
        s = idle(*args)
        monkeypatch.setattr(w, "api", redirect)
        return s

    monkeypatch.setattr(w, "idle", changed)
    r = finish(w, key)
    assert r["state"] == "failed" and "destination" in r["detail"]
    assert not f.posts


def test_blank_embedder_with_three_scores_withholds_mean():
    from fizgig_mcp.studio import score_references

    def api(*args, **kwargs):
        return dict(embedder="  ", ref_face=True, like_base=0.3, like_tweak=0.6)

    scores = score_references(api, ["a", "b", "c"])
    assert scores["like"]["delta"] is None
    assert len(scores["likeness_by_reference"]) == 3
