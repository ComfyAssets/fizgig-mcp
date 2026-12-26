"""Process-restart regressions: a worker process dies after durable evidence.

A disposable child (restart_child.py) runs one plan against the synthetic Fizgig in a
scrubbed environment and a temporary working directory, then stops before the second
launch POST is acknowledged. The parent stops only that child and reopens the same
temporary state. Every simulated POST is journaled to a file the parent reads.
"""

import asyncio
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import httpx
import pytest
from filelock import Timeout
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from platform_marks import change_times, child_environment
from test_royale import plan, tour  # noqa: F401
from test_workbench import Fake, finish, lab, preview, sweep  # noqa: F401

from fizgig_mcp.client import Client, Problem
from fizgig_mcp.dashboard import project
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader, Store

URL = "http://localhost:9101"
INSTANCE = "http://127.0.0.1:9101"  # Client.url; names the state directory
WAIT = 30  # seconds; bounds every wait on the child
CHILD = Path(__file__).with_name("restart_child.py")
SWEEP_POSTS = ["studio/load", "studio/render", "studio/render"]
ROYALE_POSTS = ["royale/render", *["royale/score"] * 4, "royale/render"]


def settings(tmp_path, enable):
    """Only synthetic values: nothing from the user's environment or .env."""
    return {
        "FIZGIG_URL": URL,
        "FIZGIG_PASSWORD": "fake-pw",
        "FIZGIG_STATE": str(tmp_path / "state"),
        "FIZGIG_ENABLE": enable,
        "FIZGIG_LIBRARIES": "{}",
        "FIZGIG_REFERENCES": "[]",
    }


def scrubbed(tmp_path, enable):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return child_environment() | {
        "HOME": str(home),
        "USERPROFILE": str(home),
        **settings(tmp_path, enable),
    }


class Worker:
    """A disposable child that reports its plan, then holds before an acknowledgement."""

    def __init__(self, tmp_path, mode):
        self.root = tmp_path / "child"
        self.root.mkdir()
        self.journal = tmp_path / "posts.log"
        cwd = tmp_path / "cwd"  # empty: no .env to load
        cwd.mkdir()
        self.proc = subprocess.Popen(
            [sys.executable, str(CHILD), mode, str(self.root), str(self.journal)],
            cwd=cwd,
            env=scrubbed(tmp_path, "sweep" if mode == "sweep" else "royale"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
        )
        self.stderr = None
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self.read, daemon=True)
        try:
            self.reader.start()
            self.plan_id = None
            while (line := self.next()) != "held":
                if line.startswith("plan "):
                    self.plan_id = line.split()[1]
            assert self.plan_id
        except BaseException:
            self.stop()  # never leave a child holding worker.lock
            raise

    def read(self):
        for line in self.proc.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def next(self):
        try:
            line = self.lines.get(timeout=WAIT)
        except queue.Empty:
            pytest.fail("Synthetic worker did not reach the hold point: " + self.stop())
        if line is None:
            pytest.fail("Synthetic worker exited early: " + self.stop())
        return line

    @property
    def experiment_id(self):
        return self.plan_id.replace("plan-", "exp-", 1)

    def posts(self):
        return self.journal.read_text(encoding="utf-8").split()

    def stop(self):
        """Kill the child, drain its pipes and return the tail of its stderr."""
        if self.stderr is None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=WAIT)
            if self.reader.is_alive() or self.reader.ident:
                self.reader.join(timeout=WAIT)  # stdout reaches EOF once the child dies
            self.stderr = self.proc.stderr.read()[-2000:]
            self.proc.stdout.close()
            self.proc.stderr.close()
        return self.stderr


@pytest.fixture
def worker(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("FIZGIG_"):
            monkeypatch.delenv(name)
    for name, value in settings(tmp_path, "studio,sweep,royale").items():
        monkeypatch.setenv(name, value)
    started = []

    def start(mode):
        started.append(Worker(tmp_path, mode))
        return started[-1]

    yield start
    for child in started:
        child.stop()


def reopen(tmp_path):
    """A new MCP client in this process, with its own synthetic Fizgig for transport."""
    root = tmp_path / "parent"
    root.mkdir(exist_ok=True)
    f = Fake(root)
    c = Client(httpx.MockTransport(f))
    return f, Workbench(c, Store(c.url))


def reopen_elsewhere(tmp_path, plan_id):
    """A new MCP client in a fresh process: startup recovery and a repeated plan ID."""
    root = tmp_path / "fresh"
    root.mkdir()
    journal = tmp_path / "fresh-posts.log"
    done = subprocess.run(
        [sys.executable, str(CHILD), "reopen", plan_id, str(root), str(journal)],
        cwd=tmp_path / "cwd",
        env=scrubbed(tmp_path, "studio,sweep"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        timeout=WAIT,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert not journal.exists() or not journal.read_text(encoding="utf-8").split()
    return json.loads(done.stdout.splitlines()[-1])


def verified(store, name):
    data = store.read_image(name)
    assert hashlib.sha256(data).hexdigest() == name
    return data


def test_killed_sweep_worker_keeps_pair_and_never_relaunches(worker, tmp_path):
    child = worker("sweep")
    exp = child.experiment_id
    child.stop()
    assert child.posts() == SWEEP_POSTS
    before = SnapshotReader(INSTANCE).get("exp", exp)
    assert before["state"] == "running" and before["completed"] == 1

    fresh = reopen_elsewhere(tmp_path, child.plan_id)
    assert fresh["state"] == "unknown" and "interrupted" in fresh["detail"]
    assert fresh["completed"] == fresh["pairs"] == 1 and fresh["snapshots"] == 2
    assert fresh["verified"] and not fresh["ranking"]
    assert fresh["resubmit_same"] and fresh["posts"] == 0
    assert child.posts() == SWEEP_POSTS

    f, w = reopen(tmp_path)
    r = w.get_experiment(exp)
    assert r["state"] == "unknown" and "interrupted" in r["detail"]
    assert r["completed"] == len(r["pairs"]) == 1 and r["total"] == 12
    with w.store.lock():
        pass
    pair = r["pairs"][0]["pair"]
    data, images = w.get_comparison(pair, True)
    assert len(images) == 2
    assert [verified(w.store, h) for h in data["sha256"]][0] != b""
    score = w.score_experiment(exp)
    assert not score["ranking_available"]
    assert "Incomplete sweep. Ranking withheld." in score["warnings"]
    ranked = w.rank_variants(exp)
    assert not ranked["ranking"]
    assert set(ranked["excluded"].values()) == {"Unverified sweep"}
    assert project(SnapshotReader(INSTANCE), exp)["groups"]

    assert w.run_experiment(child.plan_id) == r
    assert Store(INSTANCE).get("exp", exp) == r
    assert child.posts() == SWEEP_POSTS and not f.posts


def test_killed_royale_worker_keeps_batch_and_never_relaunches(worker, tmp_path):
    child = worker("royale")
    exp = child.experiment_id
    child.stop()
    assert child.posts() == ROYALE_POSTS
    before = SnapshotReader(INSTANCE).get("exp", exp)
    assert before["state"] == "running" and before["completed"] == 1

    f, w = reopen(tmp_path)
    result = w.get_epoch_results(exp)
    assert result["state"] == "unknown" and "interrupted" in result["detail"]
    assert len(result["batches"]) == 1
    assert len(result["batches"][0]["images"]) == 4
    assert not result["frontier"]
    assert len(result["scores"]) == 4
    assert all(
        x[role] is None for x in result["scores"] for role in ("trigger", "class")
    )
    with w.store.lock():
        pass
    for image in result["batches"][0]["images"]:
        verified(w.store, image["sha256"])
    _, sheets = w.get_epoch_results(exp, preview_batch=1)
    assert len(sheets) == 1
    with pytest.raises(Problem, match="not available"):
        w.get_epoch_results(exp, preview_batch=2)
    with pytest.raises(Problem, match="complete comparison"):
        w.get_epoch_results(exp, reviewed_pairs=[1])
    with pytest.raises(Problem, match="completed Royale"):
        w.plan_finalists(exp)

    record = w.get_experiment(exp)
    assert w.run_experiment(child.plan_id) == record
    assert child.posts() == ROYALE_POSTS and not f.posts


def test_live_worker_lock_leaves_job_alone(worker, tmp_path):
    child = worker("sweep")
    exp = child.experiment_id
    reader = SnapshotReader(INSTANCE)
    assert reader.get("exp", exp)["state"] == "running"
    assert project(reader, exp)["groups"]

    f, w = reopen(tmp_path)  # startup recovery runs and must skip the owned job
    running = w.get_experiment(exp)
    assert running["state"] == "running" and running["completed"] == 1
    assert w.run_experiment(child.plan_id) == running
    ck = w.list_checkpoints(run=w.list_runs()["runs"][0]["run"])["items"][0][
        "checkpoint"
    ]
    other = w.run_experiment(preview(w, ck))
    assert other["state"] == "busy"
    assert not f.posts
    asyncio.run(asyncio.wait_for(stdio_view(tmp_path, child.plan_id, exp), WAIT))
    with pytest.raises(Timeout):
        w.store.lock().acquire()
    assert reader.get("exp", exp) == running
    assert child.posts() == SWEEP_POSTS

    child.stop()
    assert Store(INSTANCE).get("exp", exp)["state"] == "unknown"
    assert child.posts() == SWEEP_POSTS and not f.posts


async def stdio_view(tmp_path, plan_id, exp):
    """A second stdio MCP server opened on the same state while the worker holds it."""
    params = StdioServerParameters(
        command=str(Path(sys.executable).parent / "fizgig-mcp"),
        cwd=tmp_path / "cwd",
        env=scrubbed(tmp_path, ""),
    )
    async with stdio_client(params) as streams, ClientSession(*streams) as s:
        await s.initialize()
        for name, args in (
            ("get_experiment", {"experiment_id": exp}),
            ("run_experiment", {"plan_id": plan_id}),
        ):
            r = await s.call_tool(name, args)
            assert not r.isError
            assert r.structuredContent["state"] == "running", json.dumps(
                r.structuredContent
            )[:200]


def damage(store, missing=(), corrupt=()):
    """Delete or overwrite snapshots, as a crash or disk fault might."""
    for name in missing:
        (store.root / (name + ".png")).unlink()
    for name in corrupt:
        (store.root / (name + ".png")).write_bytes(b"corrupt")


def test_damaged_sweep_snapshots_after_restart_are_reported_not_ranked(lab):  # noqa: F811
    f, w, ck = lab
    (f.root / "dataset").mkdir()
    for i in range(3):
        pic = f.root / "dataset" / f"{i}.png"
        pic.write_bytes(b"training")
        f.gallery.append(str(pic))
    w.enabled.add("sweep")
    r = finish(w, sweep(w, ck)["plan_id"])
    exp = r["experiment_id"]
    assert r["state"] == "complete" and w.rank_variants(exp)["ranking"]
    names = [h for x in r["pairs"] for h in w.store.get("pair", x["pair"])["sha256"]]
    # The fake renders one baseline and one tweaked image, shared by every pair.
    assert len(set(names)) == 2
    baseline, tweaked = names[:2]
    damage(w.store, missing=[baseline], corrupt=[tweaked])
    posts = len(f.posts)

    w2 = Workbench(w.client, Store(w.client.url))
    first = r["pairs"][0]["pair"]
    with pytest.raises(Problem, match="missing or corrupt"):
        w2.get_comparison(first, True)
    assert w2.get_comparison(first)[0]["sha256"][0] == baseline
    score = w2.score_experiment(exp)
    assert not score["ranking_available"]
    assert score["damaged_snapshots"] == 2
    assert "2 snapshot(s) missing or corrupt. Ranking withheld." in score["warnings"]
    assert not w2.rank_variants(exp)["ranking"]
    assert w2.get_experiment(exp)["state"] == "complete"
    with pytest.raises(Problem, match="missing or corrupt"):
        w2.comparison_grid(exp, 101)
    view = project(SnapshotReader(w.client.url), exp)
    assert view["damaged_snapshots"] == 2
    assert len(f.posts) == posts


@pytest.mark.parametrize("fault", ["missing", "corrupt", "partial"])
def test_damaged_royale_snapshots_after_restart_are_reported_not_ranked(tour, fault):  # noqa: F811
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    exp = r["experiment_id"]
    assert w.get_epoch_results(exp)["frontier"]
    assert w.plan_finalists(exp)["plan_id"]
    names = sorted({x["sha256"] for b in r["batches"] for x in b["images"]})
    # Tournament renders one picture per position, shared by both roles.
    assert len(names) == 4
    if fault == "missing":
        damage(w.store, missing=names)
    elif fault == "corrupt":
        damage(w.store, corrupt=names)
    else:
        damage(w.store, missing=names[:1])
    posts = len(f.posts)

    w2 = Workbench(w.client, Store(w.client.url))
    result = w2.get_epoch_results(exp)
    assert result["damaged_snapshots"] == (1 if fault == "partial" else 4)
    assert not result["frontier"]
    assert len(result["scores"]) == 4
    assert all(x["separation"] is None for x in result["scores"])
    with pytest.raises(Problem, match="missing or corrupt"):
        w2.get_epoch_results(exp, preview_batch=1)
    with pytest.raises(Problem, match="missing or corrupt"):
        w2.get_epoch_results(exp, reviewed_pairs=[1])
    with pytest.raises(Problem, match="missing or corrupt"):
        w2.plan_finalists(exp)
    view = project(SnapshotReader(w.client.url), exp)
    assert view["damaged_snapshots"] == result["damaged_snapshots"]
    assert len(view["table"]) == 4
    assert all(x["separation"] is None for x in view["table"])
    assert w2.get_experiment(exp)["state"] == "complete"
    assert len(f.posts) == posts


def test_dashboard_page_load_hashes_each_snapshot_once(tour, monkeypatch):  # noqa: F811
    from test_review_web import serving

    from fizgig_mcp import review_web
    from fizgig_mcp.dashboard import handler

    f, w, run = tour
    exp = finish(w, plan(w, run)["plan_id"])["experiment_id"]
    reader = SnapshotReader(w.client.url)
    hashed = []
    original = SnapshotReader.intact

    def counted(p, name):
        hashed.append(name)
        return original(p, name)

    monkeypatch.setattr(SnapshotReader, "intact", staticmethod(counted))
    srv = review_web.make_server(None, "127.0.0.1", 0, 5, handler(reader, [exp]))
    with (
        serving(srv),
        httpx.Client(
            base_url=f"http://127.0.0.1:{srv.server_port}{srv.prefix}", trust_env=False
        ) as client,
    ):
        d = client.get("data").json()[0]
        tiles = [t["image"] for g in d["groups"] for t in g["tiles"]]
        assert len(tiles) == 16 and len(set(tiles)) == 4
        assert d["damaged_snapshots"] == 0
        assert sorted(hashed) == sorted(set(tiles))
        for image in tiles:
            assert client.get(f"{image}.png").status_code == 200
        assert client.get("data").json()[0] == d
        # The images and the second poll reuse the verified file stats.
        assert len(hashed) == 4
        damage(reader, corrupt=tiles[:1])
        again = client.get("data").json()[0]
        assert again["damaged_snapshots"] == 1 and len(hashed) == 5
        assert client.get(f"{tiles[0]}.png").status_code == 404
    # A running record is never hashed while the dashboard polls it.
    running = dict(w.store.get("exp", exp), state="running")
    w.store.put("exp-running-copy", running)
    hashed.clear()
    assert project(reader, "exp-running-copy")["damaged_snapshots"] == 0
    assert hashed == []


def overwrite_keeping_stat(path, data):
    """Same-size in-place overwrite that restores the old mtime, as cp -p or a
    backup restore can; only st_ctime records the change."""
    st = path.stat()
    assert len(data) == st.st_size
    with open(path, "r+b") as f:
        f.write(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert path.stat().st_mtime_ns == st.st_mtime_ns


@change_times
def test_store_hashes_from_disk_and_reader_evicts_on_failed_read(tour):  # noqa: F811
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    name = r["batches"][0]["images"][0]["sha256"]
    path = w.store.root / (name + ".png")
    reader = SnapshotReader(w.client.url)
    assert w.store.damaged([name]) == 0 and reader.damaged([name]) == 0
    assert name not in w.store.verified and name in reader.verified
    overwrite_keeping_stat(path, bytes(len(path.read_bytes())))
    # The server ranks and plans from this count, so it always hashes.
    assert w.store.damaged([name]) == 1
    assert w.store.verified == {}
    # The reader keys on ctime too, so it sees the change.
    assert reader.damaged([name]) == 1
    # Where stat cannot see a change (coarse clock, bit rot), a failed read evicts.
    st = path.stat()
    reader.verified[name] = (
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    )
    assert reader.damaged([name]) == 0
    with pytest.raises(Problem, match="missing or corrupt"):
        reader.read_image(name)
    assert name not in reader.verified
    assert reader.damaged([name]) == 1


def test_reader_never_caches_a_file_replaced_after_hashing(tour, monkeypatch):  # noqa: F811
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    name = r["batches"][0]["images"][0]["sha256"]
    reader = SnapshotReader(w.client.url)
    original = SnapshotReader.intact

    def swapped(p, n):
        seen = original(p, n)
        temp = p.with_suffix(".tmp")
        temp.write_bytes(b"corrupt")
        temp.replace(p)
        return seen

    monkeypatch.setattr(SnapshotReader, "intact", staticmethod(swapped))
    assert reader.damaged([name]) == 0
    assert name not in reader.verified
    monkeypatch.setattr(SnapshotReader, "intact", staticmethod(original))
    assert reader.damaged([name]) == 1


def test_reader_never_caches_a_file_overwritten_in_place_while_hashing(
    tour,  # noqa: F811
    monkeypatch,
):
    import fizgig_mcp.store as store

    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    name = r["batches"][0]["images"][0]["sha256"]
    path = w.store.root / (name + ".png")
    inode = path.stat().st_ino
    reader = SnapshotReader(w.client.url)

    class Overwritten:
        """Reads the intact bytes, then the file is overwritten on the same inode."""

        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def fileno(self):
            return self.f.fileno()

        def read(self):
            data = self.f.read()
            with open(path, "r+b") as g:
                g.write(b"corrupt")
                g.truncate()
            return data

    monkeypatch.setattr(
        store, "open", lambda p, mode: Overwritten(open(p, mode)), raising=False
    )
    assert reader.damaged([name]) == 0
    assert path.stat().st_ino == inode
    assert name not in reader.verified
    monkeypatch.delattr(store, "open")
    assert reader.damaged([name]) == 1


def test_reader_never_caches_a_hash_taken_before_an_eviction(tour, monkeypatch):  # noqa: F811
    f, w, run = tour
    r = finish(w, plan(w, run)["plan_id"])
    name = r["batches"][0]["images"][0]["sha256"]
    reader = SnapshotReader(w.client.url)
    original = SnapshotReader.intact

    def evicted(p, n):
        seen = original(p, n)
        reader.forget(n)  # a concurrent failed read_image lands here
        return seen

    monkeypatch.setattr(SnapshotReader, "intact", staticmethod(evicted))
    assert reader.damaged([name]) == 0
    assert name not in reader.verified
    monkeypatch.setattr(SnapshotReader, "intact", staticmethod(original))
    assert reader.damaged([name]) == 0
    assert name in reader.verified


def test_finalist_launch_rechecks_screening_snapshots(tour):  # noqa: F811
    f, w, run = tour
    w.enabled.add("royale")
    r = finish(w, plan(w, run)["plan_id"])
    finals = w.plan_finalists(r["experiment_id"])
    name = r["batches"][0]["images"][0]["sha256"]
    damage(w.store, corrupt=[name])
    posts = len(f.posts)
    with pytest.raises(Problem, match="Snapshot missing or corrupt. Re-run before"):
        w.run_experiment(finals["plan_id"])
    assert len(f.posts) == posts
    assert w.store.get("exp", "exp-" + finals["plan_id"][5:], True) is None
