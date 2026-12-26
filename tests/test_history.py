"""list_experiments: read-only, paged discovery of local experiment records."""

import asyncio
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import httpx
import pytest
import test_workbench
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_workbench import Fake, finish, preview

from fizgig_mcp.client import Client, Problem
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader, Store

lab = test_workbench.lab  # the shared fixture
PROMPT = "token jacket"


def exp(n):
    return "exp-" + f"{n:032x}"


def record(n, operation="studio", state="complete", **plan):
    return dict(
        experiment_id=exp(n),
        state=state,
        plan=dict(operation=operation, **plan),
        completed=0,
        total=2,
        pairs=[],
    )


def ids(page):
    return [x["experiment_id"] for x in page["experiments"]]


def walk(w, **kwargs):
    seen, cursor = [], None
    while True:
        page = w.list_experiments(cursor=cursor, **kwargs)
        seen += ids(page)
        if not (cursor := page["next_cursor"]):
            return seen


def raw_rows(store):
    with closing(sqlite3.connect(store.database)) as db:
        return db.execute("SELECT rowid, id, body FROM records ORDER BY id").fetchall()


def test_pages_newest_first_and_stable_under_concurrent_inserts(lab):
    _, w, ck = lab
    for n in range(1, 8):
        w.store.put(exp(n), record(n, checkpoint=ck))
    first = w.list_experiments(limit=3)
    assert ids(first) == [exp(7), exp(6), exp(5)]
    w.store.put(exp(8), record(8, checkpoint=ck))  # newer: must not shift pages
    w.store.put(exp(4), record(4, state="failed", checkpoint=ck))  # update in place
    second = w.list_experiments(limit=3, cursor=first["next_cursor"])
    assert ids(second) == [exp(4), exp(3), exp(2)]
    assert second["experiments"][0]["state"] == "failed"
    third = w.list_experiments(limit=3, cursor=second["next_cursor"])
    assert ids(third) == [exp(1)] and third["next_cursor"] is None
    assert walk(w, limit=100) == [exp(n) for n in range(8, 0, -1)]


def test_limits_and_defaults(lab):
    _, w, _ = lab
    for n in range(1, 26):
        w.store.put(exp(n), record(n))
    page = w.list_experiments()
    assert len(page["experiments"]) == 20 and page["next_cursor"]
    assert len(w.list_experiments(limit=100)["experiments"]) == 25
    assert w.list_experiments(state="running") == dict(
        experiments=[],
        next_cursor=None,
        filters=dict(run=None, checkpoint=None, operation=None, state="running"),
    )


def test_cursor_misuse_is_refused(lab):
    _, w, _ = lab
    for n in range(1, 4):
        w.store.put(exp(n), record(n))
    cursor = w.list_experiments(limit=1)["next_cursor"]
    with pytest.raises(Problem, match="other filters"):
        w.list_experiments(limit=1, cursor=cursor, state="complete")
    for bad in ("x", "AAAA", cursor[:-2], "W10"):
        with pytest.raises(Problem, match="Invalid cursor"):
            w.list_experiments(cursor=bad)


def test_filters(lab):
    f, w, ck = lab
    real = finish(w, preview(w, ck))["experiment_id"]
    other_ck = w.store.handle("ckpt", dict(run=None, library="local", path="x"))
    other_run = w.store.handle("run", dict(id="other"))
    run_ck = w.store.handle("ckpt", dict(run=other_run, library=None, path="y"))
    w.store.put(exp(1), record(1, "sweep", "partial", checkpoint=other_ck))
    w.store.put(exp(2), record(2, "quick", "failed", checkpoint=other_ck))
    w.store.put(
        exp(3),
        record(
            3,
            "royale",
            checkpoint=run_ck,
            candidates=[dict(checkpoint=run_ck), dict(checkpoint=ck)],
        ),
    )
    run = w.store.get("ckpt", ck)["run"]
    assert walk(w) == [exp(3), exp(2), exp(1), real]
    assert walk(w, operation="sweep") == [exp(1)]
    assert walk(w, state="failed") == [exp(2)]
    assert walk(w, checkpoint=ck) == [exp(3), real]
    assert walk(w, checkpoint=other_ck) == [exp(2), exp(1)]
    assert walk(w, run=run) == [exp(3), real]
    assert walk(w, run=other_run) == [exp(3)]
    assert walk(w, run=other_run, operation="quick") == []
    assert walk(w, operation="studio", state="complete", checkpoint=ck) == [real]
    royale = w.list_experiments(operation="royale")["experiments"][0]
    assert royale["checkpoints"] == [run_ck, ck] and royale["run"] == other_run
    assert royale["progress"] == dict(unit="batches", completed=0, planned=2)


def test_summary_of_a_real_experiment_is_redacted(lab, monkeypatch):
    f, w, ck = lab
    photo = f.root / "private.png"
    photo.write_bytes(b"synthetic")
    monkeypatch.setenv("FIZGIG_REFERENCES", json.dumps([str(photo)]))
    w = Workbench(w.client, w.store)
    ref = w.list_runs()["references"][0]
    plan = w.compare_blocks(ck, [PROMPT, "jacket"], [2718], {"a": 0.8}, 256, 256, ref)[
        "plan_id"
    ]
    r = finish(w, plan)
    item = w.list_experiments()["experiments"][0]
    run = w.store.get("ckpt", ck)["run"]
    assert item == dict(
        experiment_id=r["experiment_id"],
        operation="studio",
        state="complete",
        created=item["created"],
        progress=dict(unit="pairs", completed=2, planned=2),
        renders_planned=4,
        family=r["plan"]["family"],
        checkpoints=[ck],
        run=run,
        library=None,
        parents=[],
    )
    assert item["created"].endswith("Z")
    text = json.dumps(w.list_experiments())
    stamps = [json.dumps(w.store.get("ref", ref)["stamp"])]
    for secret in (PROMPT, "jacket", str(f.root), "private.png", ref, *stamps):
        assert secret not in text
    for pair in r["pairs"]:
        assert pair["pair"] not in text


def test_parent_links(lab):
    _, w, ck = lab
    source = finish(w, preview(w, ck))
    pair = source["pairs"][0]["pair"]
    w.store.put(exp(1), record(1, "royale", screening_id=source["experiment_id"]))
    w.store.put(
        exp(2),
        record(2, "replay", compare_pair=pair, comparison=dict(pair=pair)),
    )
    w.store.put(exp(3), record(3, "setup", pair=pair))
    w.store.put(exp(4), record(4, "royale", screening_id="../etc"))
    items = {x["experiment_id"]: x for x in w.list_experiments()["experiments"]}
    assert items[exp(1)]["parents"] == [
        dict(relation="screening", experiment_id=source["experiment_id"])
    ]
    assert items[exp(2)]["parents"] == [
        dict(relation="replayed_pair", experiment_id=source["experiment_id"], pair=pair)
    ]
    assert items[exp(3)]["parents"] == [
        dict(
            relation="setup_source_pair",
            experiment_id=source["experiment_id"],
            pair=pair,
        )
    ]
    assert items[exp(4)]["parents"] == []


def test_legacy_rows_follow_dated_ones_without_timestamps(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    url = "http://localhost:9101"
    root = SnapshotReader(url)  # paths only; creates nothing
    root.root.mkdir(parents=True)
    with closing(sqlite3.connect(root.database)) as db, db:
        db.execute("CREATE TABLE records(id TEXT PRIMARY KEY, body TEXT)")
        for n in (1, 2, 3):
            db.execute(
                "INSERT OR REPLACE INTO records VALUES(?,?)",
                (exp(n), json.dumps(record(n))),
            )
    store = Store(url)  # additive migration
    with closing(sqlite3.connect(store.database)) as db, db:
        db.execute("INSERT INTO records VALUES(?,?)", (exp(8), "[1, 2]"))
        db.execute("INSERT INTO records VALUES(?,?)", (exp(9), "not json"))
    w = Workbench(Client(httpx.MockTransport(Fake(tmp_path))), store)
    store.put(exp(4), record(4))
    store.put(exp(2), record(2, state="failed"))  # legacy update stays legacy
    # An earlier version sharing the state still writes its two-column rows.
    with closing(sqlite3.connect(store.database)) as db, db:
        db.execute(
            "INSERT OR REPLACE INTO records VALUES(?,?)",
            (exp(5), json.dumps(record(5))),
        )
    items = walk(w, limit=2)
    assert items == [exp(4), exp(5), exp(9), exp(8), exp(3), exp(2), exp(1)]
    page = {x["experiment_id"]: x for x in w.list_experiments(limit=100)["experiments"]}
    assert page[exp(4)]["created"] and page[exp(2)]["created"] is None
    assert page[exp(2)]["state"] == "failed"
    assert page[exp(9)] == dict(
        experiment_id=exp(9),
        operation=None,
        state=None,
        created=None,
        progress=dict(unit="steps", completed=None, planned=None),
        renders_planned=None,
        family=None,
        checkpoints=[],
        run=None,
        library=None,
        parents=[],
    )


def test_put_keeps_rowid_and_creation(lab):
    _, w, _ = lab
    w.store.put(exp(1), record(1))
    w.store.put(exp(2), record(2))
    before = {k: r for r, k, _ in raw_rows(w.store)}
    with closing(sqlite3.connect(w.store.database)) as db:
        created = db.execute("SELECT seq, id, at FROM created").fetchall()
    w.store.put(exp(1), record(1, state="failed"))
    assert {k: r for r, k, _ in raw_rows(w.store)} == before
    with closing(sqlite3.connect(w.store.database)) as db:
        assert db.execute("SELECT seq, id, at FROM created").fetchall() == created
    assert w.get_experiment(exp(1))["state"] == "failed"


def test_instances_are_isolated(lab, monkeypatch):
    f, w, ck = lab
    w.store.put(exp(1), record(1))
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9102")
    c = Client(httpx.MockTransport(Fake(f.root)))
    other = Workbench(c, Store(c.url))
    assert other.store.root != w.store.root
    assert other.list_experiments()["experiments"] == []
    other.store.put(exp(2), record(2))
    assert walk(other) == [exp(2)] and walk(w) == [exp(1)]


def test_listing_is_read_only_and_works_while_a_worker_runs(lab, monkeypatch):
    f, w, ck = lab
    finish(w, preview(w, ck))
    for n in range(1, 4):
        w.store.put(exp(n), record(n, checkpoint=ck))
    posts, logins = len(f.posts), f.logins
    database = w.store.database.read_bytes()
    pngs = {p.name: p.read_bytes() for p in w.store.root.glob("*.png")}

    def offline(*args, **kwargs):
        raise AssertionError("listing contacted Fizgig")

    monkeypatch.setattr(w.client, "request", offline)
    monkeypatch.setattr(w.store, "put", offline)
    worker = w.store.lock()
    monkeypatch.setattr(w.store, "lock", offline)
    with worker:  # a worker owns the instance
        # A writer has started but not committed.
        with closing(sqlite3.connect(w.store.database, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("UPDATE records SET body=body WHERE id=?", (exp(1),))
            assert len(walk(w, limit=2)) == 4
            db.execute("ROLLBACK")
        assert worker.is_locked
    assert w.store.database.read_bytes() == database
    assert {p.name: p.read_bytes() for p in w.store.root.glob("*.png")} == pngs
    assert len(f.posts) == posts and f.logins == logins


def test_stdio_schema_is_strict(lab):
    f, w, ck = lab
    real = finish(w, preview(w, ck))["experiment_id"]

    async def check():
        params = StdioServerParameters(
            command=str(Path(sys.executable).parent / "fizgig-mcp"),
            cwd=f.root,
            env=os.environ.copy(),
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as s:
            await s.initialize()
            tools = {t.name: t for t in (await s.list_tools()).tools}
            tool = tools["list_experiments"]
            assert tool.annotations.readOnlyHint is True
            assert tool.inputSchema["additionalProperties"] is False
            r = await s.call_tool("list_experiments", {"checkpoint": ck, "limit": 5})
            assert not r.isError
            assert [x["experiment_id"] for x in r.structuredContent["experiments"]] == [
                real
            ]
            for bad in (
                {"extra": True},
                {"limit": 0},
                {"limit": 101},
                {"limit": "5"},
                {"run": ck},
                {"operation": "train"},
                {"state": "planned"},
                {"cursor": "a/b"},
            ):
                r = await s.call_tool("list_experiments", bad)
                assert r.isError, bad

    asyncio.run(check())


def test_malformed_candidates_neither_crash_nor_match(lab):
    _, w, ck = lab
    for n, candidates in ((1, 123), (2, True), (3, {"a": dict(checkpoint=ck)})):
        w.store.put(exp(n), record(n, "royale", candidates=candidates))
    items = w.list_experiments()["experiments"]
    assert [x["experiment_id"] for x in items] == [exp(3), exp(2), exp(1)]
    assert all(x["checkpoints"] == [] for x in items)
    assert walk(w, checkpoint=ck) == []
    assert walk(w, run=w.store.get("ckpt", ck)["run"]) == []


def legacy_database(tmp_path, monkeypatch, url="http://localhost:9103"):
    """A 0.5.x state: records only, no created table."""
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    reader = SnapshotReader(url)
    reader.root.mkdir(parents=True)
    with closing(sqlite3.connect(reader.database)) as db, db:
        db.execute("CREATE TABLE records(id TEXT PRIMARY KEY, body TEXT)")
        for n in (1, 2, 3):
            db.execute(
                "INSERT INTO records VALUES(?,?)", (exp(n), json.dumps(record(n)))
            )
    return reader


def test_reader_lists_a_pre_0_6_database_without_changing_it(tmp_path, monkeypatch):
    reader = legacy_database(tmp_path, monkeypatch)
    before = reader.database.read_bytes()
    rows, more, _ = reader.experiments("1", [], None, 2)
    assert [r[2] for r in rows] == [exp(3), exp(2)] and more
    assert all(r[0] == 1 and r[4] is None for r in rows)
    rows, more, _ = reader.experiments("1", [], rows[-1][:2], 2)
    assert [r[2] for r in rows] == [exp(1)] and not more
    assert reader.database.read_bytes() == before
    with closing(sqlite3.connect(reader.database)) as db:
        tables = {t for (t,) in db.execute("SELECT name FROM sqlite_master")}
    assert "created" not in tables


def plan_of(store, query, params):
    with closing(sqlite3.connect(store.database)) as db:
        return [r[3] for r in db.execute("EXPLAIN QUERY PLAN " + query, params)]


def test_queries_use_the_indexes_and_only_experiments_are_dated(lab):
    from fizgig_mcp.history import filters
    from fizgig_mcp.store import dated_rows, legacy_rows

    _, w, ck = lab
    for n in range(1, 30):
        w.store.put(exp(n), record(n, checkpoint=ck))
        w.store.put("pair-" + f"{n:032x}", dict(experiment_id=exp(n)))
    with closing(sqlite3.connect(w.store.database)) as db:
        dated = [i for (i,) in db.execute("SELECT id FROM created")]
    assert dated and all(i.startswith("exp-") for i in dated)
    run = w.store.get("ckpt", ck)["run"]
    for f in (
        dict(),
        dict(run=run, checkpoint=ck, operation="studio", state="complete"),
    ):
        where, params = filters(
            f.get("run"), f.get("checkpoint"), f.get("operation"), f.get("state")
        )
        for rows in (dated_rows, legacy_rows(True)):
            for key in ([], [7]):
                below = " AND e.key < ?" if key else ""
                query = (
                    f"SELECT * FROM ({rows}) e WHERE ({where}){below}"
                    " ORDER BY e.key DESC LIMIT ?"
                )
                plan = plan_of(w.store, query, [*params, *key, 3])
                assert not any(p.startswith("SCAN r") for p in plan), plan
                assert any("sqlite_autoindex_records_1" in p for p in plan), plan
                if rows is dated_rows:
                    # Walks created's primary key in order: no sort, stops at limit.
                    assert not any("TEMP B-TREE" in p for p in plan), plan
                    assert plan[0] in (
                        "SCAN c",
                        "SEARCH c USING INTEGER PRIMARY KEY (rowid<?)",
                    )


def test_tool_points_to_saved_royale_results():
    from fizgig_mcp.history import History

    doc = History.list_experiments.__doc__
    assert "get_epoch_results" in doc and "inspect_royale" not in doc


def test_crafted_cursors_and_the_largest_sequence(lab):
    from fizgig_mcp.history import encode

    _, w, _ = lab
    w.store.put(exp(1), record(1))
    with closing(sqlite3.connect(w.store.database)) as db, db:
        db.execute("UPDATE created SET seq = ? WHERE id = ?", (2**63 - 1, exp(1)))
    w.store.put(exp(2), record(2))  # takes the next free sequence below
    assert walk(w) == [exp(1), exp(2)]
    scope = w.list_experiments(limit=1)["next_cursor"]
    import base64

    seen = json.loads(base64.urlsafe_b64decode(scope + "=" * (-len(scope) % 4)))[-1]
    for crafted in ([True, False, 5, seen], [1.0, 0.0, 5, seen], [1, True, 5, seen]):
        raw = json.dumps(crafted).encode()
        bad = base64.urlsafe_b64encode(raw).decode().rstrip("=")
        with pytest.raises(Problem, match="Invalid cursor"):
            w.list_experiments(cursor=bad)
    assert ids(w.list_experiments(cursor=encode((1, 2**63 - 1), seen))) == []


def test_trailing_newlines_are_not_accepted(lab):
    _, w, ck = lab
    body = record(1, family="moss_image\n", checkpoint=ck + "\n")
    body["experiment_id"] = exp(1) + "\n"
    w.store.put(exp(1), body)
    lib = w.store.handle("ckpt", dict(run=None, library="local\n", path="z"))
    w.store.put(exp(2), record(2, checkpoint=lib))
    with closing(sqlite3.connect(w.store.database)) as db, db:
        db.execute("UPDATE created SET at = at || char(10) WHERE id = ?", (exp(1),))
    items = {x["experiment_id"]: x for x in w.list_experiments()["experiments"]}
    assert items[exp(1)]["family"] is None and items[exp(1)]["created"] is None
    assert items[exp(1)]["checkpoints"] == []
    assert items[exp(2)]["library"] is None and items[exp(2)]["created"]
    from fizgig_mcp.history import handle

    assert handle("exp", exp(1) + "\n") is None


def test_startup_recovery_survives_a_malformed_record(tmp_path, monkeypatch):
    reader = legacy_database(tmp_path, monkeypatch)
    with closing(sqlite3.connect(reader.database)) as db, db:
        db.execute("INSERT INTO records VALUES(?,?)", (exp(8), "not json"))
        db.execute(
            "INSERT INTO records VALUES(?,?)",
            (exp(9), json.dumps(record(9, state="running"))),
        )
        db.execute(
            "INSERT INTO records VALUES(?,?)",
            ("pair-" + "0" * 32, json.dumps(dict(state="running"))),
        )
    store = Store("http://localhost:9103")
    assert store.get("exp", exp(9))["state"] == "unknown"
    assert store.get("pair", "pair-" + "0" * 32)["state"] == "running"
    with closing(sqlite3.connect(store.database)) as db:
        assert db.execute(
            "SELECT body FROM records WHERE id = ?", (exp(8),)
        ).fetchone() == ("not json",)


def test_many_linked_handles_are_looked_up_in_chunks(lab):
    _, w, ck = lab
    many = [dict(checkpoint="ckpt-" + f"{n:032x}") for n in range(33000)]
    w.store.put(exp(1), record(1, "royale", candidates=[dict(checkpoint=ck), *many]))
    item = w.list_experiments()["experiments"][0]
    assert len(item["checkpoints"]) == 33001
    assert item["run"] is None  # the plan names no checkpoint of its own


def test_failed_royale_and_setup_summaries_are_redacted(lab):
    _, w, ck = lab
    secrets = ("private detail", "my-setup-name", "my-report", PROMPT, "/home/x")
    failed = record(1, "royale", "failed", checkpoint=ck, prompts=[PROMPT])
    failed.update(detail="private detail at /home/x", report_name="my-report")
    w.store.put(exp(1), failed)
    setup = record(2, "setup", setup_name="my-setup-name", prompt=PROMPT)
    w.store.put(exp(2), setup)
    w.store.put(exp(3), record(3, "profile", report_name="my-report"))
    text = json.dumps(w.list_experiments())
    for secret in secrets:
        assert secret not in text


@pytest.mark.parametrize("bad", [[], {"unknown": 1}])
def test_malformed_labels_do_not_break_pagination(lab, bad):
    _, w, _ = lab
    w.store.put(exp(1), record(1))
    w.store.put(exp(2), record(2, operation=bad, state=bad))
    item = w.list_experiments(limit=1)["experiments"][0]
    assert item["operation"] is item["state"] is None
    assert walk(w, limit=1) == [exp(2), exp(1)]
