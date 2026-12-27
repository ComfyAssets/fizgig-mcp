"""Fizgig's training form as data: fields, changes, conflicts and private-safe display.

Upstream contract at shootthesound/Fizgig 56dfb585. GET /api/schema describes every model's form
(families/form.py form()); the page fills a saved map with the rows' defaults (app.js defaults()),
applies a row's `sets` when its choice is picked (app.js onValue) and then whatever
/api/form/state forces (form.py state()). Nothing here sends a request.
"""

import difflib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from .client import Problem
from .jobs import check
from .replay import fingerprint

EDITABLE = frozenset({"check", "choice", "radio", "combo", "entry", "text", "split"})
PATHS = frozenset({"path", "folder"})
PATH_KEY = re.compile(r"_(DIR|PATH|FOLDER|FILE)[0-9]*$")
NOT_SETTINGS = frozenset({"note", "shown"})
KIND = "FAMILY_KIND"
TRIGGER = "CAPTION_TRIGGER_WORD"
RESUME = "RESUME_TRAINING"
REG = "FAMILY_REG_ON"
PEOPLE = "FAMILY_PEOPLE_MODE"
NAME = "LORA_NAME"
OTHER_KINDS = frozenset({"edit", "slider", "finetune"})  # their cards' section ids
LOCKED = frozenset({RESUME, TRIGGER, KIND})
TEXT_LIMIT = 8192
PRODIGY = frozenset({"prodigy", "prodigyplus"})
# Free text that is a setting, not a prompt, caption or path.
PLAIN_TEXT = frozenset(
    {NAME, "OPTIMIZER_ARGS", "DATASET_CAPTION_EXT", "FAMILY_DOP_CLASS"}
    | {f"FAMILY_DOP_CLASS{n}" for n in (2, 3, 4)}
)
FIGURES = re.compile(r"[0-9.:%,+\-eE ]{1,64}")
HIDDEN_PATH = re.compile(r"(?<![\w.])(?:~?/(?=[^\s/])|[A-Za-z]:[\\/]|\\\\).*")
HIDDEN_FILE = re.compile(
    r"[^:;()\n]*[^\s:;()]\.(?:jpe?g|png|webp|bmp|avif|txt|caption|json|toml|mp4|mov|mkv|webm"
    r"|wav|mp3|flac|safetensors|ckpt|pt|gguf)\b",
    re.I,
)
QUOTED = re.compile(r"\"[^\"\n]*\"|(?<!\w)'[^'\n]+'(?!\w)")


@dataclass(frozen=True)
class Field:
    key: str
    label: str
    card: str
    kind: str
    default: object
    choices: tuple = ()
    sets: dict = field(default_factory=dict)
    timesteps: dict = field(default_factory=dict)
    other_kind: bool = False  # on a card only a slider, edit or fine-tune reads
    turbo: dict = field(default_factory=dict)  # preview_follow.py
    follow: dict = field(default_factory=dict)

    def pace(self, side):
        return self.turbo if side == "turbo" else self.follow

    @property
    def is_path(self):
        return self.kind in PATHS or bool(PATH_KEY.search(self.key))

    @property
    def locked(self):
        return (
            self.key in LOCKED
            or self.key.startswith("_")
            or self.is_path
            or self.other_kind
            or self.kind not in EDITABLE
        )

    @property
    def numeric(self):
        return self.kind != "check" and number(self.default) is not None


def number(value):
    """The finite number a value or its text stands for, else None. Booleans are not numbers.

    A whole number is always an exact int: a float rounds a large seed."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        result = float(value)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(result):
        return None
    try:
        exact = Decimal(value)
    except InvalidOperation:  # an exponent past Decimal's range, which float reads as 0
        return result
    whole = int(exact)
    return whole if whole == exact else result


def same(a, b):
    """Equal as JSON. True is not 1, but 1 is 1.0: a page rewrites numbers that way."""
    if not isinstance(a, (bool, str)) and not isinstance(b, (bool, str)):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return (math.isnan(a) and math.isnan(b)) or a == b
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def equal(item, a, b):
    """Equal as settings: a numeric box holding 4e-4 already holds 0.0004."""
    if item and item.kind == "check":
        return bool(a) == bool(b)  # upstream reads an empty tick as off
    if item and item.numeric and number(a) is not None:
        x, y = number(a), number(b)
        # A float is never whole here, only rounded to look it.
        return x == y and isinstance(x, int) == isinstance(y, int)
    return same(a, b)


def typed_like(item, held, value):
    """A typed-in number in the JSON type the form already holds: 43 over 42, "43" over "42".

    Choices stay as Fizgig offers them. A number the held type cannot carry, or a name that only
    looks like one ("007"), stays as it is."""
    if item.kind in ("check", "choice", "radio") or isinstance(value, bool):
        return value
    wanted = number(value)
    if wanted is None or isinstance(held, bool):
        return value
    if isinstance(held, str):
        return str(value)
    if isinstance(held, int):
        if not isinstance(wanted, int):
            return value
        result = wanted
    elif isinstance(held, float):
        result = float(wanted)
        if result != wanted:
            return value
    else:
        return value
    return result if item.numeric or str(result) == str(value) else value


class FormSchema:
    """One model's form rows, with the hidden flags its choices set."""

    def __init__(self, form):
        self.fields = {}
        self.setters = {}  # hidden flag -> the field whose choices set it
        try:
            for section in form["sections"]:
                for row in section["rows"]:
                    self.add(row, section["title"], section["id"] in OTHER_KINDS)
        except (KeyError, TypeError, AttributeError):
            raise Problem("Unexpected training form from Fizgig.") from None
        for item in self.fields.values():
            for target in {k for v in item.sets.values() for k in v}:
                if target not in self.fields:
                    self.setters.setdefault(target, item.key)

    def add(self, row, card, other_kind):
        if row["kind"] in NOT_SETTINGS:
            return
        self.fields[row["key"]] = Field(
            key=row["key"],
            label=row["label"],
            card=card,
            kind="entry" if row["kind"] == "cadence" else row["kind"],
            default=row["default"],
            choices=tuple(row.get("choices") or ()),
            sets=dict(row.get("sets") or {}),
            timesteps=dict(row.get("timesteps") or {}),
            other_kind=other_kind,
            turbo=dict(row.get("turbo") or {}),
            follow=dict(row.get("follow") or {}),
        )
        for part in row.get("parts") or ():  # a cadence row's extra values
            kind = "check" if isinstance(part["default"], bool) else "entry"
            self.fields[part["key"]] = Field(
                key=part["key"],
                label=f"{row['label']} ({part['key']})",
                card=card,
                kind=kind,
                default=part["default"],
                other_kind=other_kind,
            )

    def label(self, key):
        return self.fields[key].label if key in self.fields else key

    def complete(self, saved):
        """The saved map with defaults filled in, as the page loads it. Unknown keys stay."""
        return {**{k: f.default for k, f in self.fields.items()}, **saved}

    def with_flags(self, values):
        """The map with each missing hidden flag read from the choice that sets it. A page saves
        only the visible choice until someone clicks it."""
        implied = {}
        for flag, owner in self.setters.items():
            sets = self.fields[owner].sets
            chosen = next((v for k, v in sets.items() if k == values.get(owner)), {})
            if flag in chosen:
                implied[flag] = chosen[flag]
        return {**implied, **values}

    def protected(self, key):
        return key.startswith("_") or (key in self.fields and self.fields[key].locked)

    def editable(self, key):
        item = self.fields.get(key)
        if key in self.setters:
            owner = self.setters[key]
            raise Problem(f"{key} follows {owner}. Change {owner} instead.")
        if item and not item.locked:
            return item
        if key.startswith("_") or item:
            raise Problem(
                f"{key} cannot be changed here. Set folders, files, the trigger word, "
                "the kind of training and resume in Fizgig."
            )
        names = [k for k, f in self.fields.items() if not f.locked]
        close = difflib.get_close_matches(key, names, 3)
        raise Problem(
            f"Unknown setting {key}."
            + (f" Did you mean {', '.join(close)}?" if close else "")
            + " Send empty changes to list the settings."
        )

    def standard(self, values):
        """Whether the map is a Standard LoRA, always the first kind a model offers."""
        item = self.fields.get(KIND)
        return (
            item is None
            or not item.choices
            or values.get(KIND) in (item.choices[0], "standard")
        )

    def overlay(self, current, source, *, fill, keep=(), exact=False):
        """Another map's settings over the current form. Paths, internal and folder-owned
        values stay current. fill: settings the source lacks return to their defaults.
        exact: also take the source's spelling and type of a value that is already equal."""
        result = dict(current)
        for key in (*self.fields, *self.setters):
            if key in keep or self.stays(key):
                continue
            if key in source or (fill and key in self.fields):
                item = self.fields.get(key)
                value = source[key] if key in source else item.default
                held = key in current and equal(item, current[key], value)
                if exact or not held:
                    result[key] = value
            elif fill:
                result.pop(key, None)
        return result

    def stays(self, key):
        """Values that belong to this form, folder or page, whatever the base says."""
        item = self.fields.get(key)
        return (
            key in (RESUME, TRIGGER)
            or key.startswith("_")
            or bool(PATH_KEY.search(key))
            or bool(item and item.is_path)
        )

    def paths_differing(self, current, source):
        """(label, whether the source had one) of each path the current form keeps instead."""
        found = []
        for f in self.fields.values():
            if not f.is_path or f.key in (RESUME, "LORA_OUTPUT_DIR"):
                continue
            theirs = source.get(f.key, f.default) or ""
            if theirs != (current.get(f.key) or ""):
                found.append((f.label, bool(theirs)))
        return found


def normalize(item, value):
    """One requested value as the page would store it. Errors never repeat the value."""
    key = item.key
    if item.kind == "check":
        check(isinstance(value, bool), f"{key} takes true or false.")
        return value
    check(not isinstance(value, bool), f"{key} takes text or a number.")
    if isinstance(value, (int, float)):
        check(number(value) is not None, f"{key} needs a finite number.")
    if item.kind in ("choice", "radio"):
        for option in item.choices:
            if value == option or (
                not isinstance(value, str) and number(option) == number(value)
            ):
                return option
        raise Problem(f"{key} takes one of: {'; '.join(map(str, item.choices))[:800]}")
    text = value if isinstance(value, str) else str(value)
    check(len(text) <= TEXT_LIMIT, f"{key} is too long.")
    allowed = "\n\t" if item.kind == "text" else ""
    check(
        all(c.isprintable() or c in allowed for c in text),
        f"{key} takes one line of plain text."
        if not allowed
        else f"{key} holds control characters.",
    )
    if key in (NAME, "DATASET_CAPTION_EXT"):
        check(
            not re.search(r'[<>:"/\\|?*]', text) and not text.startswith(".."),
            f"{key} is a name, not a path.",
        )
    if item.numeric and text not in item.choices:
        check(number(text) is not None, f"{key} needs a number.")
    return text


def held_spelling(item, held, value):
    """The first held value that already equals the request, else the request in its type."""
    for other in held:
        if other is not None and equal(item, other, value):
            return other if other is held[0] else typed_like(item, held[0], other)
    return typed_like(item, held[0], value)


def apply_changes(schema, base, changes, current):
    """(values, requested, linked): the base with the request and what its choices also set.
    current is the saved form, whose value types a requested number keeps."""
    requested = {k: normalize(schema.editable(k), v) for k, v in changes.items()}
    linked = {}
    for key, value in requested.items():
        item = schema.fields[key]
        # The page applies a choice's other settings on a change only. Hidden flags have no
        # row of their own, so they always follow the choice.
        picked = not (key in base and equal(item, base[key], value))
        for target, other in (item.sets.get(value) or {}).items():
            if target in requested:
                continue  # a visible setting the request also chooses
            if not picked and target not in schema.setters:
                continue
            check(
                target not in linked or same(linked[target], other),
                f"{key} contradicts another requested change.",
            )
            check(
                not schema.protected(target),
                f"{key} would change a protected setting.",
            )
            linked[target] = other
        window = (item.timesteps.get(value) or ()) if picked else ()
        for target, other in zip(
            ("MIN_TIMESTEP", "MAX_TIMESTEP"), window, strict=False
        ):
            if target not in requested:
                linked[target] = other
    if (
        "OPTIMIZER_TYPE" in requested
        and not same(requested["OPTIMIZER_TYPE"], base.get("OPTIMIZER_TYPE"))
        and "OPTIMIZER_ARGS" in schema.fields
        and "OPTIMIZER_ARGS" not in requested
    ):
        # One optimizer's arguments stop another. The form then fills in the new one's own.
        linked["OPTIMIZER_ARGS"] = ""
    # Keep the saved spelling of a value that is already equal, else the saved type.
    requested = {
        k: held_spelling(schema.fields[k], (current.get(k), base.get(k)), v)
        for k, v in requested.items()
    }
    return {**base, **requested, **linked}, requested, linked


def check_learning_rate(values, earlier, changes):
    """Prodigy locks the rate to 1.0. The page restores the old rate on leaving; a write cannot."""
    left = any(str(v.get("OPTIMIZER_TYPE")) in PRODIGY for v in earlier)
    check(
        not left
        or str(values.get("OPTIMIZER_TYPE")) in PRODIGY
        or "LEARNING_RATE" in changes
        or number(values.get("LEARNING_RATE")) != 1,
        "Leaving Prodigy keeps its locked rate of 1.0. Include LEARNING_RATE.",
    )


def subjects(values):
    """Subjects the run trains: concept_count() upstream, or one without Multi Concept."""
    if not values.get("FAMILY_MULTICONCEPT"):
        return 1
    match = re.match(r"[2-4]", str(values.get("FAMILY_CONCEPT_COUNT") or ""))
    return int(match[0]) if match else 2


def modes(values):
    """The Subjects card's switches as launch.py reads them, before regularisation wins."""
    isolation = bool(values.get("FAMILY_MULTI_PERSON"))
    return dict(
        regularisation=bool(values.get(REG)),
        dop=bool(values.get("FAMILY_DOP")) or isolation,
        isolation=isolation,
    )


def empty_classes(values):
    """DOP class boxes left empty. Isolation reads each class from the captions instead."""
    mode = modes(values)
    if not mode["dop"] or mode["isolation"] or mode["regularisation"]:
        return []
    keys = ["FAMILY_DOP_CLASS" + ("" if n == 1 else str(n)) for n in range(1, 5)]
    return [k for k in keys[: subjects(values)] if not str(values.get(k) or "").strip()]


def blocks(values, changes):
    """The operator's two blocking conflicts, unless the request sets the fields itself."""
    found = []
    mode = modes(values)
    if mode["regularisation"] and mode["dop"] and not {REG, PEOPLE} <= set(changes):
        found.append(
            "Regularisation is on together with "
            + ("Isolation" if mode["isolation"] else "DOP")
            + f", and Fizgig would train without it. Set {REG} and {PEOPLE} explicitly."
        )
    if missing := [k for k in empty_classes(values) if k not in changes]:
        found.append(
            f"DOP is on and the subject class is empty. Set {', '.join(missing)} explicitly."
        )
    return found


def shown(schema, key, value):
    """A value as tool replies may carry it. Prompts and captions read as fingerprints and
    paths as set or empty."""
    item = schema.fields.get(key)
    if (item and item.is_path) or PATH_KEY.search(key):
        return "set" if value else "empty"
    if value is None:
        return "unset"
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else "unset"
    if isinstance(value, (dict, list)):
        return f"{len(value)} entries"
    if value == "":
        return "empty"
    if (item and value in item.choices) or FIGURES.fullmatch(value):
        return value
    plain = key in PLAIN_TEXT or key in schema.setters
    if plain and len(value) <= 256 and not re.search(r"[/\\~]", value):
        return value
    return fingerprint(value)


def unchanged(schema, before, after, key):
    if key in schema.setters and not before.get(key) and not after.get(key):
        return True  # a hidden flag: missing means off
    if key not in before or key not in after:
        return key not in before and key not in after
    return same(before[key], after[key])


def row(schema, before, after, key):
    return dict(
        key=key,
        label=schema.label(key),
        card=schema.fields[key].card if key in schema.fields else None,
        before=shown(schema, key, before.get(key)),
        after=shown(schema, key, after.get(key)),
    )


def rows(schema, before, after, keys):
    """The changed settings among keys. The page's own markers (_...) are left out."""
    return [
        row(schema, before, after, k)
        for k in keys
        if not k.startswith("_") and not unchanged(schema, before, after, k)
    ]


def listing(schema, values):
    return [
        dict(
            key=f.key,
            label=f.label,
            card=f.card,
            kind=f.kind,
            value=shown(schema, f.key, values.get(f.key)),
            **({"choices": list(f.choices)} if f.choices else {}),
        )
        for f in schema.fields.values()
        if not f.locked
    ]


def protected(schema, values):
    return [
        dict(key=f.key, label=f.label, state="set" if values.get(f.key) else "empty")
        for f in schema.fields.values()
        if f.is_path
    ]


def private_text(schema, values, extra=()):
    """Every value that must not leave in an upstream message, longest first."""
    found = set(extra)
    for key, value in values.items():
        if isinstance(value, str) and not same(shown(schema, key, value), value):
            found |= {value, *value.splitlines()}
    return sorted((x.strip() for x in found if len(x.strip()) > 2), key=len)[::-1]


def redact(messages, private):
    """Upstream problems and warnings without paths, file names, quoted or private text."""
    result = []
    for message in messages[:20] if isinstance(messages, list) else ():
        text = " ".join(str(message).split())
        text = HIDDEN_PATH.sub("[path hidden]", text)
        for value in private:
            text = re.sub(re.escape(value), "[hidden]", text, flags=re.I)
        text = HIDDEN_FILE.sub("[file hidden]", QUOTED.sub("[hidden]", text))
        result.append(text[:300])
    return result


def differences(schema, expected, observed):
    """(reviewed, benign) keys a saved map changed: benign ones are what a page reload writes."""
    reviewed, benign = [], []
    for key in sorted({*expected, *observed}):
        if key in expected and key in observed and same(expected[key], observed[key]):
            continue
        filled = key not in expected and key in schema.fields
        if (
            key.startswith("_")
            or key == TRIGGER
            or (filled and same(observed[key], schema.fields[key].default))
        ):
            benign.append(key)
        else:
            reviewed.append(key)
    return reviewed, benign
