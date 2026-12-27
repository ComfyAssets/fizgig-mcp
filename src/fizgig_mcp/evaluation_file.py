"""evaluation.json, format 1: what one training made of its dataset, for any tool to read.

docs/evaluation-file.md is the contract. The file belongs to no trainer: it says which tool wrote
it, what that tool can measure and what it did measure. None always means unknown, never good.
Files are known by content hash, so no path, file name, picture, caption, prompt or trigger word
is in it. A reader takes the fields it knows and leaves the rest alone.
"""

import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from .client import Problem
from .datasets import LIMIT_PICTURES, CaptionExt, file_sha, snapshot
from .review_files import ReviewError, read_private

FORMAT = 1
FILE = "evaluation.json"
LIMIT_BYTES = 32 * 1024**2
# An absolute path (also a file:// one) or a file name that only a model or picture has.
PRIVATE = re.compile(
    r"(?:^|[\s\"'(=:,])(?:/[^\s/]|~[/\\]|[A-Za-z]:[\\/]|\\\\)|file:/"
    r"|\.(?:safetensors|ckpt|gguf|png|jpe?g|webp|bmp|avif)\b",
    re.I,
)
# What is looked at, and the signals each check can give in format 1.
CHECKS = dict(
    loss=(
        "excluded_by_trainer",
        "loss_high_all_through",
        "loss_high_early",
        "loss_high_lately",
    ),
    caption_changes=("caption_changed_in_run",),
    captions=(
        "caption_missing",
        "caption_empty",
        "caption_not_utf8",
        "caption_unusable",
    ),
    names=("shared_name",),
    trigger=("trigger_missing",),
    trigger_tokens=("trigger_splits_badly",),
    caption_review=("caption_contradicts_picture",),
    duplicates=("identical_picture", "near_duplicate"),
    look=("look_outlier",),
    masks=("no_mask",),
    likeness=(),  # gives scores, not findings
)
NOTHING_SAID = "It ran, but says nothing about any item."
CHECK_OF = {signal: check for check, names in CHECKS.items() for signal in names}
PROPOSALS = frozenset(
    {"look_at", "change_caption", "leave_out", "add_mask", "add_more_of", "none"}
)


def private_text(text):
    return bool(PRIVATE.search(text))


def public(text):
    if private_text(text):
        raise ValueError("A path or a file name is not allowed in this file.")
    return text


Text = Annotated[str, Field(max_length=500), AfterValidator(public)]
Word = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Commit = Annotated[str, Field(pattern=r"^[a-f0-9]{7,64}$")]
Time = Annotated[str, Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")]
Key = Annotated[str, Field(pattern=r"^[a-z]\d{1,6}$")]
Count = Annotated[int, Field(ge=0)]
Item = Annotated[int, Field(ge=1)]
Scalar = bool | int | FiniteFloat | Text | None
Role = Literal["media", "caption", "mask"]


class Part(BaseModel):
    """Unknown fields are left alone: a later writer of this format may add some."""

    model_config = ConfigDict(strict=True, extra="ignore")


class WrittenBy(Part):
    tool: Text
    version: Text
    at: Time


class Capability(Part):
    check: Word
    available: bool | None
    signals: list[Word]


class Measured(Part):
    check: Word
    state: Literal["measured", "not_used", "not_tied_to_run", "unknown"]
    why: Text | None
    # Items this check says nothing about although it ran.
    unknown_items: dict[Key, list[Item]] = {}


class File(Part):
    role: Role
    sha256: Sha
    derived_from: Sha | None = None


class DatasetItem(Part):
    item: Item
    curate_item: Count | None = None
    changed_since_run_started: bool | None
    files: Annotated[list[File], Field(min_length=1, max_length=3)]

    @model_validator(mode="after")
    def one_of_each(self):
        roles = [f.role for f in self.files]
        if "media" not in roles or len(set(roles)) != len(roles):
            raise ValueError(
                "An item is one picture with at most one of each other file."
            )
        return self

    def sha(self, role):
        return next((f.sha256 for f in self.files if f.role == role), None)


class Difference(Part):
    problem: Literal["changed", "missing", "added"]
    role: Role
    sha256: Sha


class CurateRecord(Part):
    state: Literal["matches", "differs", "not_covered", "unreadable"]
    snapshot: Sha | None
    differences: list[Difference] = []


class Dataset(Part):
    dataset: Key
    use: Word
    hashed_at: Time
    caption_extension: CaptionExt | None
    trained_on: Literal["these_files", "unknown"]
    trained_on_why: Text
    curate: CurateRecord | None
    items: Annotated[list[DatasetItem], Field(max_length=LIMIT_PICTURES)]


class Trainer(Part):
    name: Text
    version: Text | None
    commit: Commit | None
    changed_locally: bool | None


class Run(Part):
    id: Text
    trainer: Trainer
    family: Text | None
    state: Literal["running", "paused", "finished", "stopped", "failed"] | None
    started_at: Time | None
    seed: int | None
    epochs_done: Count | None
    epochs_planned: Count | None
    steps_done: Count | None
    steps_planned: Count | None
    settings: dict[Word, Scalar | list[Scalar]]


class Checkpoint(Part):
    checkpoint: Key
    name: Text | None  # for people, such as "epoch 20"; never the file's name
    sha256: Sha | None
    epoch: Count | None
    step: Count | None


class About(Part):
    scope: Literal["items", "dataset"]
    dataset: Key
    items: list[Item] = []
    compared_with: list[Item] = []

    @model_validator(mode="after")
    def names_items(self):
        if (self.scope == "items") != bool(self.items):
            raise ValueError("Only a finding about items names items.")
        return self


class Evidence(Part):
    count: Count
    unit: Text


class Finding(Part):
    id: Annotated[str, Field(pattern=r"^find-[a-f0-9]{24}$")]
    about: About
    signal: Word
    meaning: Text
    strength: dict[Word, Scalar]
    evidence: Evidence
    against: list[Text]
    counterexamples: Count | None
    proposal: Word


class Scorer(Part):
    name: Text | None
    version: Text | None


class Spread(Part):
    median: FiniteFloat
    standard_deviation: FiniteFloat | None
    min: FiniteFloat
    max: FiniteFloat


class Sample(Part):
    sha256: Sha | None
    prompt: Key
    seed: int | None
    value: FiniteFloat | None


class Render(Part):
    previews: bool | None
    speed_addon: bool | None
    settings: dict[Word, Scalar]


class Score(Part):
    checkpoint: Key
    measure: Word
    higher_is_better: bool
    unit: Text
    value: FiniteFloat | None
    why: Text | None
    pictures: Count
    without_score: Count
    spread: Spread | None
    chosen_by_person: bool
    scorer: Scorer
    prompt_set: Text | None
    render: Render
    samples: list[Sample]


class Evaluation(Part):
    format: Literal[1]
    evaluation: Annotated[str, Field(pattern=r"^eval-[a-f0-9]{32}$")]
    written_by: WrittenBy
    can_measure: list[Capability]
    measured: list[Measured]
    datasets: Annotated[list[Dataset], Field(max_length=16)]
    datasets_complete: bool | None
    run: Run
    checkpoints: list[Checkpoint]
    findings: list[Finding]
    scores: list[Score]

    @model_validator(mode="after")
    def refers_to_itself(self):
        """Ids are unique, and everything named by one is in the file."""
        items = {d.dataset: {i.item for i in d.items} for d in self.datasets}
        names = {c.checkpoint for c in self.checkpoints}
        for whole, unique in (
            (self.datasets, items),
            (self.checkpoints, names),
            (self.findings, {f.id for f in self.findings}),
            (self.measured, {m.check for m in self.measured}),
            *((d.items, items[d.dataset]) for d in self.datasets),
        ):
            if len(whole) != len(unique):
                raise ValueError("An id is used twice.")
        named = [
            (f.about.dataset, [*f.about.items, *f.about.compared_with])
            for f in self.findings
        ] + [x for m in self.measured for x in m.unknown_items.items()]
        if any(k not in items or not items[k].issuperset(v) for k, v in named):
            raise ValueError("Something is about an item that is not in the file.")
        if any(s.checkpoint not in names for s in self.scores):
            raise ValueError("A score is about a checkpoint that is not in the file.")
        return self


# -- reading


def refuse_constant(name):
    raise ValueError(name)


def parse(data):
    """The evaluation in untrusted bytes. The format is read before anything else, so a later
    one is told apart from a damaged file."""
    if len(data) > LIMIT_BYTES:
        raise Problem("The evaluation file is too large.")
    try:
        body = json.loads(data, parse_constant=refuse_constant)
    except (ValueError, RecursionError):
        raise Problem("The evaluation file is not valid JSON.") from None
    found = body.get("format") if isinstance(body, dict) else None
    if type(found) is not int or found < 1:
        raise Problem("This is not an evaluation file: it names no format.")
    if found > FORMAT:
        raise Problem(
            f"This evaluation file has format {found}, and this version reads up to {FORMAT}. "
            "Nothing was read from it. Update fizgig-mcp, or export in an older format."
        )
    try:
        return Evaluation.model_validate(body)
    except ValidationError as e:
        where = ".".join(str(x) for x in e.errors(include_input=False)[0]["loc"])
        place = f" at {where[:80]}" if where and where.isprintable() else ""
        raise Problem(f"The evaluation file is damaged{place}.") from None


def load(path):
    try:
        data = read_private(Path(path), LIMIT_BYTES)
    except ReviewError:
        raise Problem("The evaluation file cannot be read.") from None
    if data is None:
        raise Problem("The evaluation file does not exist.")
    return parse(data)


def understood(proposal, known=PROPOSALS):
    """What a reader offers for a proposal: one it does not know only means look at it."""
    return proposal if proposal in known else "look_at"


# -- checking against files


def files_now(folder, ext):
    """[(media, caption, mask)] hashes of a folder's pictures today."""
    snap = snapshot(folder, ext)
    return [
        tuple(
            None if name is None else file_sha(snap.folder / name)
            for name in (p.name, p.caption, p.mask)
        )
        for p in snap.pictures
    ]


def assign_items(dataset, present):
    """{item: (matched | changed | not_matched, index in present or None)}. Files present once
    belong to one item only, and exact matches go first."""
    free = dict(enumerate(present))
    found = {}
    for state, width in (("matched", 3), ("changed", 1)):
        by_key = {}
        for index in reversed(free):
            by_key.setdefault(free[index][:width], []).append(index)
        for item in dataset.items:
            key = tuple(item.sha(r) for r in ("media", "caption", "mask"))[:width]
            if item.item not in found and by_key.get(key):
                found[item.item] = (state, by_key[key].pop())
                del free[found[item.item][1]]
    return {i.item: found.get(i.item, ("not_matched", None)) for i in dataset.items}


def match_items(dataset, present):
    return {i: state for i, (state, _) in assign_items(dataset, present).items()}


def finding_state(finding, matches):
    """current, stale or not_checked: whether the finding still describes today's files."""
    found = matches.get(finding.about.dataset)
    if found is None:
        return "not_checked"
    items = [*finding.about.items, *finding.about.compared_with] or found
    return "current" if all(found[i] == "matched" for i in items) else "stale"


def coverage(evaluation):
    """({check: state, why}, {check: {dataset: items}} it says nothing about). A check that ran
    but says nothing about any item is unknown."""
    every = {(d.dataset, i.item) for d in evaluation.datasets for i in d.items}
    states, silent = {}, {}
    for m in evaluation.measured:
        states[m.check] = dict(state=m.state, why=m.why)
        gaps = {k: sorted(set(v)) for k, v in m.unknown_items.items() if v}
        if m.state != "measured" or not gaps:
            continue
        if every == {(k, i) for k, v in gaps.items() for i in v}:
            states[m.check] = dict(state="unknown", why=m.why or NOTHING_SAID)
        else:
            silent[m.check] = gaps
    return states, silent


def is_measured(finding, states, silent):
    """None for a signal this version does not know. False when the file itself says that the
    check did not run, or says nothing about one of the finding's items."""
    check = CHECK_OF.get(finding.signal)
    if check is None:
        return None
    gaps = silent.get(check, {}).get(finding.about.dataset, [])
    return states.get(check, {}).get("state") == "measured" and not (
        set(gaps) & set(finding.about.items)
    )


def check_evaluation(evaluation, folders=None):
    """What a reader can rely on. folders: {dataset key: folder} of today's files."""
    matches = {
        d.dataset: match_items(d, files_now(folders[d.dataset], d.caption_extension))
        for d in evaluation.datasets
        if d.dataset in (folders or {}) and d.caption_extension
    }
    states, silent = coverage(evaluation)
    rows = []
    for f in evaluation.findings:
        rows.append(
            dict(
                id=f.id,
                signal=f.signal,
                supported=f.signal in CHECK_OF,
                measured=is_measured(f, states, silent),
                state=finding_state(f, matches),
                proposal=understood(f.proposal),
                proposal_known=f.proposal in PROPOSALS,
            )
        )
    return dict(
        format=evaluation.format,
        evaluation=evaluation.evaluation,
        files={
            key: {
                state: sorted(i for i, s in found.items() if s == state)
                for state in ("matched", "changed", "not_matched")
            }
            for key, found in matches.items()
        },
        files_not_checked=[
            d.dataset for d in evaluation.datasets if d.dataset not in matches
        ],
        not_measured=[
            dict(check=c, **states[c])
            if c in states
            else dict(check=c, state="unknown", why="The file does not mention it.")
            for c in dict.fromkeys([*CHECKS, *states])
            if c not in states or states[c]["state"] != "measured"
        ],
        partly_measured=[dict(check=c, unknown_items=v) for c, v in silent.items()],
        unsupported_checks=sorted(set(states) - set(CHECKS)),
        findings=rows,
        stale=sum(r["state"] == "stale" for r in rows),
        unsupported=sum(not r["supported"] for r in rows),
        scores_from_previews=sum(s.render.previews is True for s in evaluation.scores),
    )
