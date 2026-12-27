import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

from filelock import FileLock, Timeout

from .client import Problem, digest
from .review_files import file_identity as identity

# Operations that never wait for another experiment: each has a lock of its own, while all
# others share worker.lock. Pausing or stopping a run must work during any other work.
OWN_LOCKS = frozenset({"train_pause", "train_stop"})
# SQL over records: an experiment with a worker, and its operation as text ('' when unreadable).
# CASE keeps json_extract from ever seeing invalid JSON.
ACTIVE = """id >= 'exp-' AND id < 'exp.'
    AND CASE WHEN json_valid(body) THEN json_extract(body,'$.state') END
    IN ('running','submitted')"""
OPERATION = """CASE WHEN json_valid(body)
    THEN CAST(coalesce(json_extract(body,'$.plan.operation'),'') AS TEXT) ELSE '' END"""


class StorageError(Problem):
    """The local record store could not be read. Never a statement about a record's content."""


def state_folder():
    """The folder that holds one subfolder of records per Fizgig address."""
    return Path(os.getenv("FIZGIG_STATE", "~/.local/state/fizgig-mcp")).expanduser()


def storage_limit():
    try:
        limit = int(os.getenv("FIZGIG_STORAGE_MB", "512")) * 1024**2
        if limit <= 0:
            raise ValueError
    except ValueError:
        raise Problem("FIZGIG_STORAGE_MB must be a positive integer.") from None
    return limit


class SnapshotReader:
    """The dashboard must never initialize storage or recover interrupted jobs."""

    def __init__(self, url):
        self.root = state_folder() / digest(url)[:16]
        self.database = self.root / "records.sqlite"
        # Dashboard only: name -> identity() of the file last verified against its hash.
        self.verified = {}
        # Bumped by forget(); a hash taken before an eviction is never published.
        self.evictions = 0
        self.guard = threading.Lock()

    def get(self, kind, key, optional=False):
        if not key.startswith(kind + "-"):
            raise Problem("Wrong handle type.")
        uri = self.database.absolute().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as db:
                row = db.execute(
                    "SELECT body FROM records WHERE id=?", (key,)
                ).fetchone()
        except sqlite3.Error:
            raise StorageError(
                "Experiment storage unavailable. Check FIZGIG_STATE and the instance."
            ) from None
        if row:
            return json.loads(row[0])
        if not optional:
            raise Problem("Unknown handle. Refresh the listing.")

    def get_many(self, kind, keys):
        """Read many handles of one kind in a single read-only SQLite connection."""
        prefix = kind + "-"
        wanted = list(dict.fromkeys(keys))
        for key in wanted:
            if not isinstance(key, str) or not key.startswith(prefix):
                raise Problem("Wrong handle type.")
        if not wanted:
            return {}
        uri = self.database.absolute().as_uri() + "?mode=ro"
        found = {}
        try:
            with closing(sqlite3.connect(uri, uri=True)) as db:
                for i in range(0, len(wanted), LOOKUP_CHUNK):
                    chunk = wanted[i : i + LOOKUP_CHUNK]
                    marks = ",".join("?" * len(chunk))
                    for k, body in db.execute(
                        f"SELECT id, body FROM records WHERE id IN ({marks})", chunk
                    ):
                        found[k] = json.loads(body)
        except sqlite3.Error:
            raise StorageError(
                "Experiment storage unavailable. Check FIZGIG_STATE and the instance."
            ) from None
        if len(found) != len(wanted):
            raise Problem("Unknown handle. Refresh the listing.")
        return found

    def raw(self, key):
        """The one-tuple (body,) of a row as stored, readable or not (even SQL NULL
        or a BLOB), or None when the row is absent."""
        uri = self.database.absolute().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True)) as db:
                row = db.execute(
                    "SELECT body FROM records WHERE id=?", (key,)
                ).fetchone()
        except sqlite3.Error:
            raise StorageError(
                "Experiment storage unavailable. Check FIZGIG_STATE and the instance."
            ) from None
        return row

    def experiments(self, where, params, after, limit):
        """Read one page of experiment rows, newest first, on a read-only connection
        in one read transaction. Never writes, recovers or takes the worker lock.

        Rows the store dated on first insert (table created) come first by their
        insertion sequence; legacy rows follow by rowid. after is the (tier, key)
        of the previous page's last row, or None for the first page. Returns
        (rows, more, links): up to limit rows (tier, key, id, body, created), whether
        another page follows, and the run, library and experiment_id fields of the
        checkpoint and pair handles those rows name.
        """
        uri = self.database.absolute().as_uri() + "?mode=ro"
        try:
            with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
                db.execute("BEGIN")
                dated = db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='created'"
                ).fetchone()
                rows = []
                # One row more than the page tells whether another page follows.
                if dated and (after is None or after[0] == 0):
                    key = after[1] if after else None
                    rows += page(db, dated_rows, where, params, key, limit + 1)
                if len(rows) <= limit:
                    key = after[1] if after and after[0] == 1 else None
                    query = legacy_rows(dated)
                    rows += page(db, query, where, params, key, limit + 1 - len(rows))
                more, rows = len(rows) > limit, rows[:limit]
                links = lookup(db, rows)
                db.execute("COMMIT")
        except sqlite3.Error:
            raise StorageError(
                "Experiment storage unavailable. Check FIZGIG_STATE and the instance."
            ) from None
        return rows, more, links

    def read_image(self, name):
        data = None
        if isinstance(name, str) and IMAGE_NAME.fullmatch(name):
            try:
                data = (self.root / (name + ".png")).read_bytes()
            except OSError:
                data = None
        if data is None or hashlib.sha256(data).hexdigest() != name:
            self.forget(name)
            raise Problem(
                "Snapshot missing or corrupt. Its recorded SHA-256 cannot be verified."
            )
        return data

    def damaged(self, names):
        """Count distinct snapshots that are missing, unreadable or fail their hash."""
        return sum(not self.unchanged(n) for n in set(names))

    def forget(self, name):
        with self.guard:
            self.evictions += 1
            self.verified.pop(name, None)

    def unchanged(self, name):
        """Hash a snapshot again only when its file changed since it last verified.
        Only the read-only dashboard relies on this; Store always hashes."""
        if not isinstance(name, str) or not IMAGE_NAME.fullmatch(name):
            return False
        p = self.root / (name + ".png")
        try:
            before = identity(p.stat())
        except OSError:
            self.forget(name)
            return False
        with self.guard:
            if self.verified.get(name) == before:
                return True
            evictions = self.evictions
        seen = self.intact(p, name)
        if not seen:
            self.forget(name)
            return False
        try:
            now = identity(p.stat())
        except OSError:
            now = None
        with self.guard:
            # Publish only the identity of the bytes hashed, and only if the path
            # still names that file and nothing was evicted meanwhile; otherwise
            # the next poll hashes again.
            if now == seen and self.evictions == evictions:
                self.verified[name] = seen
            else:
                self.verified.pop(name, None)
        return True

    @staticmethod
    def intact(p, name):
        """The identity of the file hashed if it matches name, else None. One open
        descriptor supplies both the bytes and the identity, taken before reading so
        an overwrite in place during the read changes the path's identity."""
        if not isinstance(name, str) or not IMAGE_NAME.fullmatch(name):
            return None
        try:
            with open(p, "rb") as f:
                st = os.fstat(f.fileno())
                data = f.read()
        except OSError:
            return None
        return identity(st) if hashlib.sha256(data).hexdigest() == name else None


def as_object(column):
    """SQL for a body as a JSON object, '{}' if malformed. CASE is evaluated
    lazily, so json_type never sees invalid JSON."""
    return (
        f"CASE WHEN NOT json_valid({column}) THEN '{{}}'"
        f" WHEN json_type({column}) = 'object' THEN {column} ELSE '{{}}' END"
    )


# Experiment handles as an id range, so SQLite searches the primary key index.
EXPERIMENT_IDS = "{0} >= 'exp-' AND {0} < 'exp.'"
# Dated rows walk created's primary key newest first and stop at the page size;
# the unary + keeps SQLite from choosing the id index and sorting instead.
dated_rows = f"""SELECT 0 AS tier, c.seq AS key, r.id AS id,
    {as_object("r.body")} AS body, c.at AS created
    FROM created c JOIN records r ON r.id = c.id
    WHERE {EXPERIMENT_IDS.format("+c.id")}"""
LOOKUP_CHUNK = 500
LINKED = re.compile(r"(ckpt|pair)-[a-f0-9]{24,32}")
IMAGE_NAME = re.compile(r"[a-f0-9]{64}")


def legacy_rows(dated):
    """Experiment rows without a creation record, by rowid (tier 1)."""
    query = f"""SELECT 1 AS tier, r.rowid AS key, r.id AS id,
    {as_object("r.body")} AS body, NULL AS created
    FROM records r WHERE {EXPERIMENT_IDS.format("r.id")}"""
    if dated:
        query += " AND NOT EXISTS (SELECT 1 FROM created c WHERE c.id = r.id)"
    return query


def page(db, rows, where, params, key, limit):
    """Up to limit rows of one tier, newest first, below key if given."""
    if limit <= 0:
        return []
    below = " AND e.key < ?" if key is not None else ""
    query = (
        f"SELECT tier, key, id, body, created FROM ({rows}) e"
        f" WHERE ({where}){below} ORDER BY e.key DESC LIMIT ?"
    )
    bound = [*params, *([key] if key is not None else []), limit]
    return db.execute(query, bound).fetchall()


def lookup(db, rows):
    """run, library and experiment_id of the handles the rows name."""
    names = sorted({h for r in rows for h in linked(json.loads(r[3]))})
    links = {}
    for i in range(0, len(names), LOOKUP_CHUNK):
        chunk = names[i : i + LOOKUP_CHUNK]
        marks = ",".join("?" * len(chunk))
        for k, run, library, exp in db.execute(
            "SELECT id, json_extract(b, '$.run'),"
            " json_extract(b, '$.library'),"
            " json_extract(b, '$.experiment_id') FROM"
            f" (SELECT id, {as_object('body')} AS b FROM records"
            f" WHERE id IN ({marks}))",
            chunk,
        ):
            links[k] = dict(run=run, library=library, experiment_id=exp)
    return links


def linked(body):
    """Checkpoint and pair handles an experiment body names, for its summary."""
    p = body.get("plan") if isinstance(body.get("plan"), dict) else {}
    found = [p.get("checkpoint"), p.get("pair"), p.get("compare_pair")]
    candidates = p.get("candidates")
    if isinstance(candidates, list):
        found += [c.get("checkpoint") for c in candidates if isinstance(c, dict)]
    if isinstance(p.get("comparison"), dict):
        found.append(p["comparison"].get("pair"))
    return [h for h in found if isinstance(h, str) and LINKED.fullmatch(h)]


class Store(SnapshotReader):
    def __init__(self, url):
        super().__init__(url)
        self.limit = storage_limit()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, body TEXT)"
            )
            # Additive (0.6.0): first-insert order and time, kept beside records so
            # earlier versions sharing this state keep writing records unchanged.
            db.execute(
                "CREATE TABLE IF NOT EXISTS created(seq INTEGER PRIMARY KEY,"
                " id TEXT UNIQUE NOT NULL, at TEXT NOT NULL)"
            )
        self.recover()

    def recover(self) -> None:
        """Mark experiments left active by a dead worker as unknown. A live worker holds
        its operation's lock, in this process or another, and then its records stay. A lock
        with nothing to recover is not touched: taking it could turn a stop away."""
        with closing(sqlite3.connect(self.database)) as db:
            active = db.execute(
                f"SELECT DISTINCT {OPERATION} FROM records WHERE {ACTIVE}"
            ).fetchall()
        shared = [x for (x,) in active if x not in OWN_LOCKS]
        own = [[x] for (x,) in active if x in OWN_LOCKS]
        for operations in filter(None, [shared, *own]):
            try:
                with self.lock(operations[0]):
                    self.mark_unknown(operations)
            except Timeout:
                pass

    def mark_unknown(self, operations: list[str]) -> None:
        marks = ",".join("?" * len(operations))
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute(
                f"""UPDATE records SET body=json_replace(json_set(body,'$.state','unknown','$.detail','Worker interrupted. Check Fizgig before replanning.'),'$.partial',json('false'))
                 WHERE {ACTIVE} AND {OPERATION} IN ({marks})""",
                operations,
            )

    def damaged(self, names):
        """The server ranks and plans from this count, so it hashes every snapshot
        from disk on every call and keeps no cache."""
        return sum(not self.intact(self.root / (n + ".png"), n) for n in set(names))

    def lock(self, operation: str = "") -> FileLock:
        """The lock a worker holds from before its record exists until it is final."""
        name = operation if operation in OWN_LOCKS else "worker"
        return FileLock(self.root / f"{name}.lock", timeout=0, thread_local=False)

    def put(self, key, value):
        """Insert or update in place. The rowid, and the creation time and sequence
        recorded on first insert, never change on later writes."""
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with closing(sqlite3.connect(self.database)) as db, db:
            # Only experiments are listed by creation, so only they are dated.
            db.execute(
                "INSERT OR IGNORE INTO created(id, at) SELECT ?, ?"
                " WHERE ? >= 'exp-' AND ? < 'exp.'"
                " AND NOT EXISTS (SELECT 1 FROM records WHERE id = ?)",
                (key, at, key, key, key),
            )
            db.execute(
                "INSERT INTO records(id, body) VALUES(?,?)"
                " ON CONFLICT(id) DO UPDATE SET body = excluded.body",
                (key, json.dumps(value)),
            )

    def save_reviews(self, experiment_id, body, expected):
        """Atomically compare the reviewed experiment and the previous revision."""
        from .review import parse

        key = "reviews-" + experiment_id
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = dict(
                db.execute(
                    "SELECT id,body FROM records WHERE id IN (?,?)",
                    (experiment_id, key),
                )
            )
            try:
                record = json.loads(rows[experiment_id])
            except (KeyError, TypeError, ValueError, RecursionError):
                record = None
            if record is None or digest(record) != body["record_digest"]:
                raise Problem("Experiment changed. Refresh before saving reviews.")
            if key not in rows:
                current = "new"
            else:
                # The same derivation as review.recalled, so any stored body stays replaceable.
                current = parse(rows[key])[1]
            if current != expected:
                raise Problem(
                    "Review revision changed. Read the latest reviews before replacing them."
                )
            db.execute(
                "INSERT INTO records(id,body) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                (key, json.dumps(body)),
            )

    def handle(self, kind, value):
        key = kind + "-" + digest(value)[:24]
        self.put(key, value)
        return key

    def space(self, needed):
        used = 0
        with os.scandir(self.root) as entries:
            for entry in entries:
                if entry.name.endswith(".png"):
                    try:
                        used += entry.stat().st_size
                    except FileNotFoundError:
                        pass
        if used + needed > self.limit:
            raise Problem("Image storage budget exceeded. Check FIZGIG_STORAGE_MB.")

    def image(self, data):
        """Store a snapshot by content. An existing file is reused only if its hash still
        matches; a corrupt or unreadable one is replaced atomically from these bytes."""
        name = hashlib.sha256(data).hexdigest()
        p = self.root / (name + ".png")
        if p.exists() and self.intact(p, name):
            return name
        if not p.exists():
            self.space(len(data))
        temp = self.root / f".{name}.{uuid.uuid4().hex}.tmp"
        try:
            temp.write_bytes(data)
            temp.replace(p)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return name
