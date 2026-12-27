"""Time-limited read access to explicitly selected, locally stored experiments."""

import argparse
import re
import sys
import threading

from . import config, review_web
from .client import Client, Problem
from .royale import snapshots, summary
from .store import SnapshotReader

PAIRED = ("sweep", "studio", "trigger_test")


def pairs(store, record, key):
    found = store.get_many("pair", [p["pair"] for p in record["pairs"]])
    for pair in record["pairs"]:
        item = found[pair["pair"]]
        if item["experiment_id"] != key:
            raise Problem("Pair belongs to another experiment.")
        yield pair, item


def _images_state(store, key):
    """(names, live): snapshot hashes an experiment may serve and whether it may still grow."""
    record = store.get("exp", key)
    mode = record["plan"]["operation"]
    live = record.get("state") in ("submitted", "running")
    if mode == "royale":
        return set(snapshots(record)), live
    if mode in PAIRED:
        return {
            h for _, item in pairs(store, record, key) for h in item["sha256"]
        }, live
    raise Problem("Select a Royale, Studio, sweep or trigger-test experiment.")


def images(store, key):
    """Snapshot names an experiment may serve: stored hashes only, nothing read or hashed."""
    return _images_state(store, key)[0]


def damaged(store, record, names):
    """Only a finished record is checked: running work has no ranking to withhold."""
    return store.damaged(names) if record["state"] == "complete" else 0


def project(store, key):
    record = store.get("exp", key)
    plan = record["plan"]
    mode = plan["operation"]
    groups = []
    table = []
    flagged_pairs = []
    broken = 0
    if mode == "royale":
        broken = damaged(store, record, snapshots(record))
        report = summary(record, damaged=broken)
        flagged_pairs = [s["pair"] for s in report["scenes"] if s["review_flags"]]
        table = [
            {
                k: x[k]
                for k in (
                    "epoch",
                    "trigger",
                    "class",
                    "separation",
                    "vs_training_median",
                )
            }
            for x in report["scores"]
        ]
        for index, batch in enumerate(report["batches"]):
            groups.append(
                dict(
                    title=f"Pair {index // 2 + 1} · {batch.get('scene', 'Portrait')} · {batch['role']} · seed {batch['seed']}",
                    hint=batch.get(
                        "review", "Check prompt adherence and facial detail"
                    ),
                    tiles=[
                        dict(
                            label=f"Epoch {x['epoch']}",
                            image=x["sha256"],
                            value=x["points"],
                        )
                        for x in batch["images"]
                    ],
                )
            )
    elif mode in PAIRED:
        for pair, item in pairs(store, record, key):
            scores = item["metrics"].get("like", {})

            def value(k, scores=scores):
                return None if scores.get(k) is None else round(scores[k] * 100, 2)

            title = f"{pair.get('role', 'Comparison')} · seed {pair['seed']}"
            if mode == "trigger_test":
                number = pair["candidate"] + 1
                title = f"Checkpoint {number} · {pair['scene']} · {title}"
            if not groups or mode == "studio" or groups[-1]["title"] != title:
                groups.append(
                    dict(
                        title=title,
                        hint="Original followed by edited strengths",
                        tiles=[
                            dict(
                                label="Original",
                                image=item["sha256"][0],
                                value=value("baseline"),
                            )
                        ],
                    )
                )
            vals = set(item["settings"]["overrides"].values())
            label = pair.get("variant", "Variant") + (
                f" · {next(iter(vals)):g}" if len(vals) == 1 else ""
            )
            groups[-1]["tiles"].append(
                dict(label=label, image=item["sha256"][1], value=value("tweaked"))
            )
        broken = damaged(
            store, record, [t["image"] for g in groups for t in g["tiles"]]
        )
    else:
        raise Problem("Select a Royale, Studio, sweep or trigger-test experiment.")
    baseline = (
        plan.get("baseline") if mode == "royale" else plan.get("training_baseline")
    )
    return dict(
        key=key,
        family=plan["family"],
        mode=mode,
        suite=plan.get("suite", ""),
        state=record["state"],
        progress=record.get("progress"),
        completed=record["completed"],
        total=record["total"],
        groups=groups,
        table=table,
        flagged_pairs=flagged_pairs,
        damaged_snapshots=broken,
        calibration=(baseline or {}).get("training_range"),
    )


def handler(store, keys):
    guard = threading.Lock()
    cached = {}  # finished experiment key -> frozenset of snapshot hashes

    def allowed(name):
        for k in keys:
            with guard:
                known = cached.get(k)
            if known is None:
                names, live = _images_state(store, k)
                if not live:
                    with guard:
                        cached[k] = frozenset(names)
                known = names
            if name in known:
                return True
        return False

    class Viewer(review_web.Handler):
        static = review_web.assets("dashboard")
        writable = False

        def resource(self, route):
            try:
                if route == "data":
                    return "application/json", [project(store, k) for k in keys]
                if re.fullmatch(r"[0-9a-f]{64}\.png", route) and allowed(route[:-4]):
                    return "image/png", store.read_image(route[:-4])
            except (Problem, ValueError, OSError, KeyError):
                pass
            raise KeyError

    return Viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--minutes", type=int, default=120)
    config.add_option(parser)
    args = parser.parse_args()
    if (
        not 1 <= args.minutes <= 1440
        or len(args.experiments) > 12
        or not 0 <= args.port <= 65535
    ):
        parser.error("Share at most 12 experiments for 1–1440 minutes on port 0–65535.")
    try:
        config.load(args.config)
        store = SnapshotReader(Client().url)
        for key in args.experiments:
            project(store, key)
    except Problem as e:
        parser.error(str(e))
    try:
        srv = review_web.make_server(
            None, args.host, args.port, args.minutes, handler(store, args.experiments)
        )
    except (OSError, ValueError) as e:
        parser.error(str(e))
    with srv:
        print(
            f"http://{review_web.netloc(srv.host, srv.server_port)}{srv.prefix}",
            file=sys.stderr,
            flush=True,
        )
        review_web.serve(srv)


if __name__ == "__main__":
    main()
