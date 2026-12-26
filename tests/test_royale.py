import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image
from test_workbench import Fake, finish

from fizgig_mcp.client import Client, Problem, digest
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store
from fizgig_mcp.training import signature


class Tournament(Fake):
    def __init__(self, root):
        super().__init__(root)
        self.entries = []
        for i in range(1, 5):
            path = root / f"subject-{i:06d}.safetensors"
            path.write_bytes(bytes([i]))
            self.entries.append([i, str(path)])
        self.folder = root / "dataset"
        self.folder.mkdir()
        for i in range(6):
            p = self.folder / f"ref{i}.png"
            p.write_bytes(bytes([i]))
            if i < 3:
                self.gallery.append(str(p))
        self.royale = dict(state="idle", gen=0, items=[], meta={}, total=0)
        samples = root / "sample"
        samples.mkdir()
        scores = {}
        for i in range(1, 5):
            for j in (0, 1):
                name = f"subject_e{i:06d}_{j:02d}_20261205090000_{123 + j}.png"
                (samples / name).touch()
                scores[name] = 0.8 if j else 0.1 * i
        names = [Path(x).name for x in self.gallery]
        d = dict(
            baselines=names,
            embedder_label="test",
            real_sig=signature(self.folder, names)[0],
            real=dict(n=2, p25=0.5, median=0.6, p75=0.7, best=0.8),
            scores=scores,
        )
        (samples / "likeness_subject.json").write_text(json.dumps(d), encoding="utf-8")

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        if path == "runs":
            out = super().__call__(req).json()
            out["runs"][0]["values"] = dict(
                CAPTION_TRIGGER_WORD="token",
                SAMPLE_PROMPT="photo of token, short hair\nphoto of a person",
            )
            return httpx.Response(200, json=out)
        if path == "checkpoints":
            return httpx.Response(
                200,
                json={
                    "items": [
                        dict(path=p, kind="lora", run="subject", size=1)
                        for _, p in self.entries
                    ]
                },
            )
        if not path.startswith("royale/"):
            return super().__call__(req)
        if path == "royale/scan":
            return httpx.Response(
                200, json=dict(run="subject", items=self.entries, starred=[1, 4])
            )
        if path == "royale/info":
            return httpx.Response(
                200, json=dict(families=[dict(key="test", video=False)])
            )
        if path == "royale/status":
            return httpx.Response(200, json=self.royale)
        if path == "royale/image":
            if self.fault == "stale":
                self.royale["gen"] += 1
            out = io.BytesIO()
            # One distinct picture per position, so snapshots can be damaged singly.
            shade = 40 * int(req.url.params.get("i", 0))
            Image.new("RGB", (256, 256), (shade, 0, 255)).save(out, "PNG")
            return httpx.Response(200, content=out.getvalue())
        body = json.loads(req.content)
        self.posted(path, body)
        if path == "royale/render":
            gen = self.royale["gen"] + 1
            items = self.entries if body["max"] == "4" else self.entries[::3]
            self.royale = dict(
                state="done",
                gen=gen,
                meta=body,
                total=len(items),
                items=[
                    dict(label=e, path=p, png="synthetic", i=i)
                    for i, (e, p) in enumerate(items)
                ],
            )
            if self.fault == "order":
                self.royale["items"].reverse()
            if self.fault == "timeout":
                raise httpx.ReadTimeout("lost")
            return httpx.Response(
                200, json=dict(ok=True, gen=gen, total=len(items), family="test")
            )
        assert path == "royale/score"
        assert set(body["refs"]) <= set(self.gallery)
        if self.royale["gen"] == 2 and self.fault == "interrupt":
            self.royale["gen"] += 1
        vals = (
            [0.4, 0.7, 0.7, 0.6]
            if "token" in self.royale["meta"]["prompt"]
            else [0.5, 0.3, 0.3, 0.2]
        )
        if self.fault == "missing" and body["refs"] == self.gallery[:1]:
            vals[1] = None
        return httpx.Response(
            200,
            json=dict(
                scores={str(i + 1): v for i, v in enumerate(vals)}, embedder="test"
            ),
        )


@pytest.fixture
def tour(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "db"))
    monkeypatch.setenv("FIZGIG_ENABLE", "royale")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    f = Tournament(tmp_path)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    return f, w, w.list_runs()["runs"][0]["run"]


def plan(w, run, starred=False):
    return w.compare_epochs(
        run,
        "token, a person",
        "a person",
        [0, 2],
        starred=starred,
        width=256,
        height=256,
        limit=4,
    )


def test_training_evidence(tour):
    f, w, run = tour
    scan = w.scan_epochs(run, limit=3)
    assert [x["epoch"] for x in scan["selected"]] == [1, 3, 4]
    assert scan["cached_leaders"][0]["epoch"] == 4
    assert scan["baseline"]["training_range"]["median"] == 60
    ck = scan["selected"][0]["checkpoint"]
    review = w.review_sample_prompts(ck, True)
    assert (
        review["prompts"][0]["suggested_test"]["class_prompt"]
        == "photo of a person, short hair"
    )
    assert review["prompts"][1]["triggered"] is False
    assert str(f.root) not in json.dumps([review, scan])
    (f.folder / "ref4.png").write_bytes(b"changed")
    assert w.training_baseline(ck)["training_range"] is None
    assert not f.posts


def test_royale_scoring(tour):
    f, w, run = tour
    preview = plan(w, run)
    assert preview["renders"] == 16 and not f.posts
    r = finish(w, preview["plan_id"])
    assert r["state"] == "complete" and len(r["batches"]) == 4
    assert w.run_experiment(preview["plan_id"]) == r
    result, imgs = w.get_epoch_results(r["experiment_id"], 1)
    assert result["frontier"] == [2, 3, 4]
    assert result["scores"][1]["vs_training_median"] == 10
    assert imgs[0].startswith(b"\x89PNG")
    assert w.inspect_royale(True)[0]["epochs"] == [1, 2, 3, 4]
    assert str(f.root) not in json.dumps(r)
    assert f.posts[-1][1]["refs"] == f.gallery


def test_stars(tour):
    f, w, run = tour
    p = plan(w, run, True)
    assert [c["epoch"] for c in p["candidates"]] == [1, 4]
    assert finish(w, p["plan_id"])["state"] == "complete"
    assert f.posts[0][1]["max"] == "starred"


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("order", "unknown"),
        ("timeout", "unknown"),
        ("stale", "unknown"),
        ("interrupt", "partial"),
    ],
)
def test_attribution(tour, fault, expected):
    f, w, run = tour
    f.fault = fault
    r = finish(w, plan(w, run)["plan_id"])
    assert r["state"] == expected
    assert r["completed"] == int(expected == "partial")
    assert not w.get_epoch_results(r["experiment_id"])["frontier"]
    assert sum(path == "royale/render" for path, _ in f.posts) == 1 + r["completed"]


def test_missing_photo_score(tour):
    f, w, run = tour
    f.fault = "missing"
    r = finish(w, plan(w, run)["plan_id"])
    result = w.get_epoch_results(r["experiment_id"])
    assert result["scores"][1]["trigger"] is None and 2 not in result["frontier"]


def test_drift(tour):
    f, w, run = tour
    with pytest.raises(Problem, match="complete class"):
        w.compare_epochs(
            run, "photo of token, hair", "photo of, hair", [1], width=256, height=256
        )
    p = plan(w, run)
    Path(f.entries[2][1]).write_bytes(b"changed")
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(p["plan_id"])
    f.gallery.pop()
    with pytest.raises(Problem, match="Three"):
        plan(w, run)
    assert not f.posts


def test_suites_and_confirmation(tour):
    f, w, run = tour
    suites = w.list_evaluation_suites()["suites"]
    assert len(suites) == 3
    preview = w.plan_evaluation(run, width=256, height=256)
    assert not f.posts and preview["renders"] == 16
    screen = finish(w, preview["plan_id"])
    assert screen["state"] == "complete"
    result = w.get_epoch_results(screen["experiment_id"])
    assert len(result["scenes"]) == 2
    assert result["scenes"][0]["scores"][1]["separation"] == 40
    next_plan = w.plan_finalists(screen["experiment_id"], epochs=[1, 4])
    assert next_plan["renders"] == 12
    assert {x["seed"] for x in screen["plan"]["cases"]}.isdisjoint(
        {x["seed"] for x in next_plan["cases"]}
    )
    confirmed = finish(w, next_plan["plan_id"])
    assert confirmed["state"] == "complete"
    with pytest.raises(Problem, match="independent"):
        w.plan_finalists(confirmed["experiment_id"])
    with pytest.raises(Problem, match="distinct"):
        w.plan_finalists(screen["experiment_id"], [1, 1])
    assert w.get_epoch_results(confirmed["experiment_id"], 6)[1][0].startswith(
        b"\x89PNG"
    )


def test_automatic_finalists_and_drift(tour):
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    p = w.plan_finalists(r["experiment_id"])
    assert [c["epoch"] for c in p["candidates"]] == [2, 3]
    Path(f.gallery[1]).write_bytes(b"changed")
    with pytest.raises(Problem, match="reference"):
        w.plan_finalists(r["experiment_id"])


def test_budget_and_missing(tour):
    f, w, run = tour
    f.fault = "missing"
    p = w.plan_evaluation(run, "control-v1", width=256, height=256)
    r = finish(w, p["plan_id"])
    assert len(r["batches"]) == 6
    assert 2 not in w.get_epoch_results(r["experiment_id"])["frontier"]
    with pytest.raises(Problem, match="measured"):
        w.plan_finalists(r["experiment_id"], epochs=[1, 2])


@pytest.fixture
def board(tour):
    """The dashboard's production server for one finished Royale run."""
    from test_review_web import serving

    from fizgig_mcp import review_web
    from fizgig_mcp.dashboard import handler

    f, w, run = tour
    key = finish(w, plan(w, run)["plan_id"])["experiment_id"]
    srv = review_web.make_server(None, "127.0.0.1", 0, 5, handler(w.store, [key]))
    with (
        serving(srv),
        httpx.Client(
            base_url=f"http://127.0.0.1:{srv.server_port}", trust_env=False
        ) as client,
    ):
        yield f, w, srv, client


def test_dashboard(board):
    f, w, srv, client = board
    hidden = w.store.image(b"not part of this run")
    assert client.get("/").status_code == 404
    assert client.get(srv.prefix).status_code == 200
    assert client.get(srv.prefix + hidden + ".png").status_code == 404
    assert client.post(srv.prefix + "data").status_code == 501
    reply = client.get(srv.prefix + "data")
    assert str(f.root) not in reply.text and "token, a person" not in reply.text
    d = reply.json()[0]
    assert len(d["groups"]) == 4 and "checkpoint" not in d["table"][0]
    image = client.get(srv.prefix + d["groups"][0]["tiles"][0]["image"] + ".png")
    assert image.content.startswith(b"\x89PNG")


def dashboard_paths(client, prefix):
    tile = client.get(prefix + "data").json()[0]["groups"][0]["tiles"][0]["image"]
    return ["", "app.js", "data", tile + ".png"]


def test_dashboard_refuses_a_wrong_token(board):
    _, _, srv, client = board
    for path in dashboard_paths(client, srv.prefix):
        assert client.get(srv.prefix + path).status_code == 200
        for wrong in ("/", "/example/", "/" + "A" * 32 + "/", srv.prefix[:-2] + "/"):
            assert client.get(wrong + path).status_code == 404, wrong
    assert client.post("/example/data").status_code == 404


def test_dashboard_refuses_an_expired_link(board):
    import time
    from threading import Thread

    _, _, srv, client = board
    paths = dashboard_paths(client, srv.prefix)
    srv.deadline = 0
    time.sleep(2 * srv.timeout)  # serve() has stopped; answer by hand from here
    for path in paths:
        thread = Thread(target=srv.handle_request, daemon=True)
        thread.start()
        assert client.get(srv.prefix + path).status_code == 404, path
        thread.join()


def test_budget_stops_between_batches(tour, monkeypatch):
    from types import SimpleNamespace

    from fizgig_mcp import royale

    f, w, run = tour
    times = iter([0, 0, 45, 45])
    monkeypatch.setattr(royale, "time", SimpleNamespace(monotonic=lambda: next(times)))
    p = w.plan_evaluation(run, width=256, height=256, minutes=1)
    r = finish(w, p["plan_id"])
    assert r["state"] == "partial" and r["completed"] == 1 and "Budget" in r["detail"]
    assert not w.get_epoch_results(r["experiment_id"])["frontier"]


def test_numeric_control_drop_needs_review(tour):
    _, w, run = tour
    screen = finish(w, plan(w, run)["plan_id"])
    preview = w.plan_finalists(screen["experiment_id"], epochs=[1, 4])
    r = finish(w, preview["plan_id"])
    eid = r["experiment_id"]
    # A cropped subject can still yield a numeric score from a bystander.
    for batch in r["batches"][1::2]:
        batch["images"][0]["points"] = 60
    r["batches"][1]["images"][0]["points"] = 3
    w.store.put(eid, r)
    raw = w.get_epoch_results(eid)
    assert raw["scenes"][0]["review_flags"] == ["epoch_1_plain_drop"]
    assert raw["scenes"][0]["batches"] == [1, 2]
    from fizgig_mcp.dashboard import project

    assert project(w.store, eid)["flagged_pairs"] == [1]
    assert raw["scores"][0]["class"] == 41
    assert raw["reviewed"] is None
    reviewed = w.get_epoch_results(eid, reviewed_pairs=[2, 3])
    assert reviewed["reviewed"]["scores"][0]["class"] == 60
    assert reviewed["scores"] == raw["scores"]
    assert w.get_epoch_results(eid) == raw
    for invalid in ([], [1, 1], [4]):
        with pytest.raises(Problem, match="distinct"):
            w.get_epoch_results(eid, reviewed_pairs=invalid)


def test_review_rejects_company_and_preserves_missing(tour):
    f, w, run = tour
    f.fault = "missing"
    r = finish(
        w, w.plan_evaluation(run, "control-v1", width=256, height=256)["plan_id"]
    )
    eid = r["experiment_id"]
    with pytest.raises(Problem, match="single-person"):
        w.get_epoch_results(eid, reviewed_pairs=[3])
    result = w.get_epoch_results(eid, reviewed_pairs=[1])
    assert result["scenes"][2]["review_flags"] == ["multiple_subjects"]
    assert "epoch_2_unscored" in result["scenes"][0]["review_flags"]
    assert result["reviewed"]["scores"][1]["separation"] is None


# The layout keys Royale digested in 0.4.0 (catalog.layout at 474f91c).
LAYOUT_040 = (
    "kind",
    "groups",
    "sizes",
    "dit_fast",
    "dit_full",
    "cfg_fast",
    "follows_samples",
    "follow_cfg",
    "follow_steps",
    "studio_options",
)


def test_screening_from_040_still_confirms(tour):
    f, w, run = tour
    f.choices.update(follow_ck="SFT", follow_turbo="Turbo LoRA")
    f.int8 = "1"
    screen = finish(w, w.plan_evaluation(run, width=256, height=256)["plan_id"])
    layout = w.api("studio/layout", family="test")
    old = digest([{k: layout.get(k) for k in LAYOUT_040}, w.api("prefs")["models"]])
    screen["plan"].pop("model_choices")
    screen["plan"]["render_settings"] = old
    w.store.put(screen["experiment_id"], screen)
    finals = w.plan_finalists(screen["experiment_id"], epochs=[1, 4])
    assert finals["render_settings"] == old
    assert any("Legacy screening" in effect for effect in finals["effects"])


@pytest.mark.parametrize(
    "choice", ["follow_ck", "follow_look", "follow_turbo", "render_choice", "int8"]
)
def test_royale_choices_bind_submission_and_confirmation(tour, choice):
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    key = plan(w, run)["plan_id"]
    count = len(f.posts)
    if choice == "int8":
        f.int8 = "1"
    else:
        f.choices[choice] = "different"
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(key)
    with pytest.raises(Problem, match="model choices changed"):
        w.plan_finalists(r["experiment_id"])
    assert len(f.posts) == count


def test_royale_drift_between_batches_preserves_verified_results(tour, monkeypatch):
    f, w, run = tour
    original = w.idle

    def change(*args):
        status = original(*args)
        if any(path == "royale/render" for path, _ in f.posts):
            f.int8 = "1"
        return status

    monkeypatch.setattr(w, "idle", change)
    record = finish(w, plan(w, run)["plan_id"])
    assert record["state"] == "partial"
    assert record["completed"] == len(record["batches"]) == 1
    assert sum(path == "royale/render" for path, _ in f.posts) == 1


def test_unlabelled_scores_cannot_select_finalists(tour):
    _, w, run = tour
    record = finish(w, plan(w, run)["plan_id"])
    for batch in record["batches"]:
        batch["embedder"] = " "
    key = record["experiment_id"]
    w.store.put(key, record)
    result = w.get_epoch_results(key)
    assert not result["frontier"]
    assert result["scenes"][0]["scores"][0]["separation"] is None
    with pytest.raises(Problem, match="face models"):
        w.plan_finalists(key)
