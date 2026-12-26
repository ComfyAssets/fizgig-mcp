"""Disposable worker process for test_restart.py.

Runs one plan against the synthetic Fizgig and stops before Fizgig acknowledges the
second launch POST, after the first pair or batch has been saved. The parent kills
this process at that point. Every POST is appended to a journal file the parent reads.
With "reopen", a fresh process opens the same state after the kill, reports the
recovered record as one JSON line and resubmits the original plan ID.
Usage: restart_child.py sweep|royale ROOT JOURNAL | reopen PLAN_ID ROOT JOURNAL
"""

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_royale import Tournament, plan  # noqa: E402
from test_workbench import Fake, sweep  # noqa: E402

from fizgig_mcp.client import Client  # noqa: E402
from fizgig_mcp.runner import Workbench  # noqa: E402
from fizgig_mcp.store import Store  # noqa: E402

# Bounded: the parent kills this process long before either wait ends.
LIMIT = 60
LAUNCH = {"sweep": "studio/render", "royale": "royale/render"}
SAYING = threading.Lock()


def say(*words):
    """One whole line per write: the worker thread and main thread both report."""
    with SAYING:
        sys.stdout.write(" ".join(map(str, words)) + "\n")
        sys.stdout.flush()


def reopen(plan_id, root, journal):
    """Startup recovery in a new process, then a repeat of the original plan ID."""
    f = Fake(root)
    f.journal = journal
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    exp = plan_id.replace("plan-", "exp-", 1)
    r = w.get_experiment(exp)
    with w.store.lock():
        pass
    hashes = [h for x in r["pairs"] for h in w.store.get("pair", x["pair"])["sha256"]]
    verified = all(
        hashlib.sha256(w.store.read_image(h)).hexdigest() == h for h in hashes
    )
    say(
        json.dumps(
            dict(
                state=r["state"],
                detail=r["detail"],
                completed=r["completed"],
                pairs=len(r["pairs"]),
                snapshots=len(hashes),
                verified=verified,
                ranking=bool(w.rank_variants(exp)["ranking"]),
                resubmit_same=w.run_experiment(plan_id) == r,
                posts=len(f.posts),
            )
        )
    )


def main():
    if sys.argv[1] == "reopen":
        reopen(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
        return
    mode, root, journal = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    launches = []
    never = threading.Event()

    def hold(route):
        if route != LAUNCH[mode]:
            return
        launches.append(route)
        if len(launches) == 2:
            say("held")
            never.wait(LIMIT)
            os._exit(3)

    if mode == "royale":
        f = Tournament(root)
    else:
        f = Fake(root)
        (root / "dataset").mkdir()
        for i in range(3):
            pic = root / "dataset" / f"{i}.png"
            pic.write_bytes(b"training")
            f.gallery.append(str(pic))
    f.journal = journal
    f.hold = hold
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    run = w.list_runs()["runs"][0]["run"]
    if mode == "royale":
        key = plan(w, run)["plan_id"]
    else:
        ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
        key = sweep(w, ck)["plan_id"]
    say("plan", key)
    say("started", w.run_experiment(key)["state"])
    never.wait(LIMIT)
    os._exit(4)


if __name__ == "__main__":
    main()
