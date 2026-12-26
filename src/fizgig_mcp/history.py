"""Read-only discovery of this instance's experiment records (roadmap §3, M7)."""

import base64
import binascii
import json
import re
from typing import Annotated, Literal

from pydantic import Field

from .client import Problem, digest
from .store import as_object

PageSize = Annotated[int, Field(ge=1, le=100)]
PageCursor = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,200}$")]
RunHandle = Annotated[str, Field(pattern=r"^run-[a-f0-9]{24,32}$")]
CheckpointHandle = Annotated[str, Field(pattern=r"^ckpt-[a-f0-9]{24,32}$")]
Operation = Literal[
    "weights",
    "quick",
    "thorough",
    "studio",
    "sweep",
    "royale",
    "setup",
    "replay",
    "training_settings",
    "trigger_test",
    "masks",
    "prep",
    "screen",
    "captions",
    "picture_removal",
    "picture_restore",
    "recaption",
    "caption_restore",
    "full_quality",
    "comfy_loras",
    "train_start",
    "train_pause",
    "train_resume",
    "train_stop",
]
State = Literal[
    "submitted", "running", "complete", "partial", "failed", "unknown", "busy"
]

STATES = set(State.__args__)
OPERATIONS = set(Operation.__args__)
UNITS = {
    "trigger_test": "pairs",
    "studio": "pairs",
    "sweep": "pairs",
    "replay": "pairs",
    "royale": "batches",
    "full_quality": "renders",
    "comfy_loras": "files",
}
PATTERNS = {
    kind: re.compile(rf"{kind}-[a-f0-9]{{24,32}}")
    for kind in ("exp", "ckpt", "run", "pair")
}
# Matched with fullmatch: a trailing newline never passes.
LIBRARY = re.compile(r"[\w.-]{1,64}")
FAMILY = re.compile(r"[\w.-]{1,80}")
CREATED = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
# Every checkpoint an experiment names: its own plus a Royale plan's candidates
# (only when they form an array, as item() reads them).
CHECKPOINTS = (
    "SELECT json_extract(e.body, '$.plan.checkpoint') UNION ALL"
    " SELECT CASE WHEN j.type = 'object'"
    " THEN json_extract(j.value, '$.checkpoint') END"
    " FROM json_each(CASE WHEN json_type(e.body, '$.plan.candidates') = 'array'"
    " THEN json_extract(e.body, '$.plan.candidates') ELSE '[]' END) j"
)


def handle(kind, value):
    return value if isinstance(value, str) and PATTERNS[kind].fullmatch(value) else None


def count(value):
    return value if type(value) is int and value >= 0 else None


def filters(run, checkpoint, operation, state):
    """SQL conditions over the experiment body e.body, with their parameters."""
    where, params = ["1"], []
    if operation:
        where.append("json_extract(e.body, '$.plan.operation') = ?")
        params.append(operation)
    if state:
        where.append("json_extract(e.body, '$.state') = ?")
        params.append(state)
    if checkpoint:
        where.append(f"? IN ({CHECKPOINTS})")
        params.append(checkpoint)
    if run:
        where.append(
            "EXISTS (SELECT 1 FROM records k"
            f" WHERE k.id IN ({CHECKPOINTS})"
            f" AND json_extract({as_object('k.body')}, '$.run') = ?)"
        )
        params.append(run)
    return " AND ".join(where), params


def encode(position, scope):
    raw = json.dumps([1, *position, scope], separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode(cursor, scope):
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        version, tier, key, seen = json.loads(raw)
    except (binascii.Error, ValueError, TypeError):
        version = None
    if not (
        type(version) is int
        and version == 1
        and type(tier) is int
        and tier in (0, 1)
        and type(key) is int
        and 0 <= key < 2**63
        and isinstance(seen, str)
    ):
        raise Problem("Invalid cursor. List again without a cursor.")
    if seen != scope:
        raise Problem("Cursor belongs to other filters. Repeat the same filters.")
    return tier, key


def progress(body, operation):
    """Verified counts: saved pair handles or scored batches, else the record's own count."""
    unit = UNITS.get(operation, "steps")
    if unit == "pairs":
        done = body.get("pairs")
    elif unit == "batches":
        done = body.get("batches")
    else:
        done = None
    completed = len(done) if isinstance(done, list) else count(body.get("completed"))
    return dict(unit=unit, completed=completed, planned=count(body.get("total")))


def parents(plan, links, own):
    """Experiments this one was derived from, as recorded in its plan."""
    found = []
    screening = handle("exp", plan.get("screening_id"))
    if screening:
        found.append(dict(relation="screening", experiment_id=screening))
    adaptive = plan.get("adaptive")
    if isinstance(adaptive, dict) and (source := handle("exp", adaptive.get("parent"))):
        found.append(dict(relation="development", experiment_id=source))
    comparison = plan.get("comparison")
    sources = [
        (
            "replayed_pair",
            (comparison or {}).get("pair") if isinstance(comparison, dict) else None,
        ),
        ("replayed_pair", plan.get("compare_pair")),
        ("setup_source_pair", plan.get("pair")),
    ]
    for relation, pair in sources:
        pair = handle("pair", pair)
        source = handle("exp", (links.get(pair) or {}).get("experiment_id"))
        entry = dict(relation=relation, experiment_id=source, pair=pair)
        if pair and entry not in found:
            found.append(entry)
    return [x for x in found if x["experiment_id"] != own]


def item(key, body, created, links):
    plan = body.get("plan") if isinstance(body.get("plan"), dict) else {}
    operation = plan.get("operation")
    if not isinstance(operation, str) or operation not in OPERATIONS:
        operation = None
    state = body.get("state")
    own = handle("ckpt", plan.get("checkpoint"))
    candidates = plan.get("candidates")
    named = [
        handle("ckpt", c.get("checkpoint")) if isinstance(c, dict) else None
        for c in (candidates if isinstance(candidates, list) else [])
    ]
    checkpoints = [h for h in dict.fromkeys([own, *named]) if h]
    origin = links.get(own) or {}
    library = origin.get("library")
    return dict(
        experiment_id=handle("exp", key),
        operation=operation,
        state=state if isinstance(state, str) and state in STATES else None,
        created=created
        if isinstance(created, str) and CREATED.fullmatch(created)
        else None,
        progress=progress(body, operation),
        renders_planned=count(plan.get("renders")),
        family=plan.get("family")
        if isinstance(plan.get("family"), str) and FAMILY.fullmatch(plan["family"])
        else None,
        checkpoints=checkpoints,
        run=handle("run", origin.get("run")),
        library=library
        if isinstance(library, str) and LIBRARY.fullmatch(library)
        else None,
        parents=parents(plan, links, key),
    )


class History:
    def list_experiments(
        self,
        run: RunHandle | None = None,
        checkpoint: CheckpointHandle | None = None,
        operation: Operation | None = None,
        state: State | None = None,
        limit: PageSize = 20,
        cursor: PageCursor | None = None,
    ):
        """List this instance's saved experiments, newest first, for get_experiment. Filter by run, checkpoint, operation or state. Pages hold up to limit items; pass next_cursor with the same filters for the next page, which new experiments never shift. Each item gives the ID, operation, state, creation time (null for records saved before 0.6.0, which follow all dated ones), verified progress, checkpoint, run and parent experiments. Prompts, photos, paths and snapshot checks are left out: use get_experiment, score_experiment or get_epoch_results. Reads local records only."""
        scope = digest([run, checkpoint, operation, state])[:16]
        after = decode(cursor, scope) if cursor else None
        where, params = filters(run, checkpoint, operation, state)
        rows, more, links = self.store.experiments(where, params, after, limit)
        return dict(
            experiments=[
                item(key, json.loads(body), created, links)
                for _, _, key, body, created in rows
            ],
            next_cursor=encode(rows[-1][:2], scope) if more else None,
            filters=dict(
                run=run, checkpoint=checkpoint, operation=operation, state=state
            ),
        )
