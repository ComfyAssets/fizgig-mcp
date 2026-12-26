"""Records without disk syncing, for the test process only.

SQLite waits for the disk at every commit. The suite makes tens of thousands of them, which took
over ten minutes for one file on a Windows runner. Syncing only matters when the power fails, and
no test does that: a killed process loses nothing. The product keeps the full sync, which
test_desktop_systems.py checks with real_connect.
"""

import sqlite3

real_connect = sqlite3.connect


def connect(*args, **kwargs):
    db = real_connect(*args, **kwargs)
    db.execute("PRAGMA synchronous=OFF")
    return db


def install() -> None:
    sqlite3.connect = connect
