"""Human confirmation of AI caption verdicts, kept in a private review folder.

The review folder holds observations.json (AI observations, read only) and
human-observations.json (written here, atomically, with a revision guard). The dataset
folder is only read. Evidence IDs are recomputed from the current files on every request,
so an edited image or caption turns its observations stale instead of misapplying them.
"""

import hashlib
import os
import stat
import threading
import time
from contextlib import contextmanager
from typing import Annotated, Literal

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows refused by need_private_folders()
    fcntl = None

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)

from .caption_audit import (
    LIMIT_OBSERVATIONS,
    Observation,
    Phrase,
    audit_captions,
    observations_adapter,
)
from .caption_files import (
    AUDITED,
    bind,
    decode,
    eligible,
    mentioned,
    read_bounded,
    stat_signature,
)
from .caption_policy import Policy, PolicyAttribute, PolicyValue
from .review_files import (
    DIR_FLAGS,
    OPEN_FLAGS,
    Conflict,
    Invalid,
    Malformed,
    ReviewError,
    checked_dir,
    need_private_folders,
    open_file,
    read_private,
    save_private,
)

AI_FILE = "observations.json"
HUMAN_FILE = "human-observations.json"
LIMIT_JSON = 4 * 1024 * 1024
LIMIT_IMAGE = 32 * 1024 * 1024
LIMIT_HUMAN = 400
LIMIT_AUDIT = LIMIT_OBSERVATIONS + LIMIT_HUMAN
MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
EvidenceId = Annotated[str, Field(pattern=r"^cap-[0-9a-f]{24}$")]
Attribute = Literal["clothing", "hair", "other"]
NoteText = Annotated[str, Field(max_length=200, pattern=r"^[^\x00-\x1f\x7f]*$")]
STRICT = ConfigDict(extra="forbid", strict=True)


def not_bool(value):
    """JSON true equals 1 in Python, so a Literal[1] alone would accept it as a version."""
    if isinstance(value, bool):
        raise ValueError("The version is a number.")
    return value


Unbooled = BeforeValidator(not_bool)


class Note(BaseModel):
    model_config = STRICT
    evidence_id: EvidenceId
    attribute: Attribute
    # One pattern (a nested Field(pattern=...) replaces NoteText's): no control character
    # anywhere, and at least one visible one. A bare \S would itself match a control character.
    note: Annotated[
        str,
        Field(
            max_length=200,
            pattern=r"^[^\x00-\x1f\x7f]*[^\s\x00-\x1f\x7f][^\x00-\x1f\x7f]*$",
        ),
    ]


class Intent(BaseModel):
    """Version 1: attributes left out of captions on purpose. Read only, to migrate."""

    model_config = STRICT
    clothing: bool = False
    hair: bool = False


class HumanFile(BaseModel):
    """Version 2: a caption policy per attribute (see caption_policy)."""

    model_config = STRICT
    version: Annotated[Literal[2], Unbooled] = 2
    revision: Annotated[int, Field(ge=0)] = 0
    observations: Annotated[list[Observation], Field(max_length=LIMIT_HUMAN)] = []
    notes: Annotated[list[Note], Field(max_length=LIMIT_HUMAN)] = []
    policy: Policy = Policy()


class HumanFileV1(BaseModel):
    model_config = STRICT
    version: Annotated[Literal[1], Unbooled] = 1
    revision: Annotated[int, Field(ge=0)] = 0
    observations: Annotated[list[Observation], Field(max_length=LIMIT_HUMAN)] = []
    notes: Annotated[list[Note], Field(max_length=LIMIT_HUMAN)] = []
    intent: Intent = Intent()

    def migrated(self):
        """Intent true reads as bind; false as auto, the default."""
        policy = Policy(
            **{
                a: "bind" if on else "auto"
                for a, on in self.intent.model_dump().items()
            }
        )
        return HumanFile(
            revision=self.revision,
            observations=self.observations,
            notes=self.notes,
            policy=policy,
        )


class Decide(BaseModel):
    model_config = STRICT
    op: Literal["decide"]
    revision: Annotated[int, Field(ge=0)]
    evidence_id: EvidenceId
    attribute: Attribute
    mode: Literal["confirm", "change"]
    verdict: Literal["matches", "contradicts", "omits", "not_visible"] | None = None
    caption_phrase: Phrase | None = None
    observed: Annotated[list[Phrase], Field(max_length=8)] = []
    note: NoteText = ""


class Clear(BaseModel):
    model_config = STRICT
    op: Literal["clear"]
    revision: Annotated[int, Field(ge=0)]
    evidence_id: EvidenceId
    attribute: Attribute


class SetPolicy(BaseModel):
    model_config = STRICT
    op: Literal["policy"]
    revision: Annotated[int, Field(ge=0)]
    attribute: PolicyAttribute
    value: PolicyValue


request_adapter = TypeAdapter(
    Annotated[Decide | Clear | SetPolicy, Field(discriminator="op")]
)


FIELD_HELP = dict(
    observed="Describe what the image shows in at most 8 lines of up to 120 characters each.",
    caption_phrase="The caption phrase must be one line of up to 120 characters.",
    note="The note must be one line of up to 200 characters.",
)


LIMIT_ERRORS = ("string_too_long", "string_pattern_mismatch", "too_long")


def field_problem(error):
    """Invalid with help for the first field over a limit or multi-line; anything else Malformed."""
    problems = error.errors()
    for problem in problems:
        loc = problem["loc"]
        if (
            problem["type"] not in LIMIT_ERRORS
            or len(loc) < 2
            or loc[1] not in FIELD_HELP
        ):
            return Malformed("The request does not match the expected fields.")
    return Invalid(FIELD_HELP[problems[0]["loc"][1]])


def key_of(obs):
    return (obs.evidence_id, obs.attribute)


def unique(observations, label):
    keys = [key_of(o) for o in observations]
    if len(keys) != len(set(keys)):
        raise ReviewError(f"{label} has two verdicts for one image and attribute.")


def load_ai(review):
    raw = read_private(review / AI_FILE, LIMIT_JSON)
    if raw is None:
        raise ReviewError(f"The review folder has no {AI_FILE}.")
    try:
        found = observations_adapter.validate_json(raw)
    except ValidationError:
        raise ReviewError(f"{AI_FILE} is not a valid observation list.") from None
    if any(o.source != "ai" for o in found):
        raise ReviewError(f"Every entry in {AI_FILE} must have source 'ai'.")
    unique(found, AI_FILE)
    return found


def load_human(review):
    raw = read_private(review / HUMAN_FILE, LIMIT_JSON)
    if raw is None:
        return HumanFile()
    try:
        found = HumanFile.model_validate_json(raw)
    except ValidationError:
        try:
            found = HumanFileV1.model_validate_json(raw).migrated()
        except ValidationError:
            raise ReviewError(f"{HUMAN_FILE} is not a valid review file.") from None
    if any(o.source != "human" for o in found.observations):
        raise ReviewError(f"Every entry in {HUMAN_FILE} must have source 'human'.")
    unique(found.observations, HUMAN_FILE)
    notes = [(n.evidence_id, n.attribute) for n in found.notes]
    if len(notes) != len(set(notes)):
        raise ReviewError(f"{HUMAN_FILE} has two notes for one image and attribute.")
    return found


def write_atomic(review, payload):
    save_private(review, HUMAN_FILE, payload)


@contextmanager
def review_lock(review, timeout=2.0):
    """Cross-process exclusive lock on the review directory without creating extra files."""
    if fcntl is None:
        yield
        return
    dir_fd = os.open(review, DIR_FLAGS)
    locked = False
    try:
        end = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(dir_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise Conflict() from None
                time.sleep(0.02)
        yield
    finally:
        if locked:
            fcntl.flock(dir_fd, fcntl.LOCK_UN)
        os.close(dir_fd)


def as_dict(obs):
    return None if obs is None else obs.model_dump()


class Review:
    """One dataset folder and its private review folder. Thread-safe."""

    def __init__(self, folder, review, trigger=None):
        need_private_folders()
        self.folder = checked_dir(folder, "dataset folder")
        self.review = checked_dir(review, "review folder")
        if self.folder.is_relative_to(self.review) or self.review.is_relative_to(
            self.folder
        ):
            raise ReviewError(
                "The review folder must not be the dataset folder, inside it or around it."
            )
        self.trigger = trigger
        self.ai = load_ai(self.review)
        load_human(self.review)
        self.lock = threading.Lock()
        self.hashes = {}
        self.current = {}
        self._human_cache = None  # (stat_signature | None, set of evidence_ids)

    # ------------------------------------------------------------ evidence

    def entry(self, image):
        """(evidence_id, record) for one image, hashing only when its stat changed."""
        try:
            fd = open_file(image)
        except OSError:
            return None
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return None
            sig = stat_signature(st)
            cached = self.hashes.get(image.name)
            if cached and cached[0] == sig:
                sha = cached[1]
            else:
                with os.fdopen(os.dup(fd), "rb") as f:
                    sha = hashlib.file_digest(f, "sha256").hexdigest()
                self.hashes[image.name] = (sig, sha)
        except OSError:
            return None
        finally:
            os.close(fd)
        opened, raw = read_bounded(image.with_suffix(".txt"))
        status, text = decode(opened, raw)
        key = bind(image.name, sha, opened, raw)
        return key, dict(image=image, sig=sig, text=text, caption=status)

    def index(self):
        """Current evidence_id -> record for every eligible image. Paths never leave this object."""
        entries = eligible(self.folder)
        if entries is None:
            raise ReviewError("The dataset folder is over the audit limits.")
        found = {}
        for image in entries:
            pair = self.entry(image)
            if pair:
                found[pair[0]] = pair[1]
        self.current = found
        return found

    # ------------------------------------------------------------ reading

    def data(self):
        with self.lock:
            human = load_human(self.review)
            index = self.index()
            return self.project(index, human)

    def project(self, index, human):
        ai = {key_of(o): o for o in self.ai}
        mine = {key_of(o): o for o in human.observations}
        notes = {(n.evidence_id, n.attribute): n.note for n in human.notes}
        ids = {k[0] for k in ai} | {k[0] for k in mine}

        def card(key):
            attrs: list[str] = list(AUDITED)
            if (key, "other") in ai or (key, "other") in mine:
                attrs.append("other")
            return {
                a: dict(
                    ai=as_dict(ai.get((key, a))),
                    human=as_dict(mine.get((key, a))),
                    note=notes.get((key, a)),
                )
                for a in attrs
            }

        items = [
            dict(
                evidence_id=key,
                caption=record["text"],
                caption_status=record["caption"],
                attributes=card(key),
            )
            for key, record in index.items()
            if key in ids
        ]
        stale = [
            dict(evidence_id=key, attributes=card(key))
            for key in sorted(ids - index.keys())
        ]
        return dict(
            revision=human.revision,
            policy=human.policy.model_dump(),
            items=items,
            stale=stale,
            summary=self.summary(human),
        )

    def summary(self, human):
        """The audit over AI and human verdicts, reusing hashes index() cached by stat signature.

        The audit re-hashes any image whose signature changed since, so it never binds old bytes.
        """
        known = {
            record["image"].name: self.hashes[record["image"].name]
            for record in self.current.values()
        }
        try:
            audit = audit_captions(
                self.folder,
                self.trigger,
                [o.model_dump() for o in self.ai + human.observations],
                detail=True,
                image_hashes=known,
                limit=LIMIT_AUDIT,
                policy=human.policy,
            )
        except OSError:
            return dict(error="The dataset folder could not be read for the audit.")
        except ValueError:
            return dict(
                error="The audit cannot combine these verdicts. Reload, or check the AI file."
            )
        if audit["status"] != "audited":
            return dict(error=f"The folder could not be audited ({audit['status']}).")
        keep = (
            "conclusion",
            "recommendation",
            "coverage",
            "repeatable",
            "blocked_by",
            "policy",
            "visual",
            "visual_accuracy",
        )
        return {k: audit[k] for k in keep}

    def image(self, key):
        """(mime, bytes) for an observed, current image. KeyError for anything else."""
        with self.lock:
            observed = {o.evidence_id for o in self.ai} | self.human_ids()
            record = self.current.get(key)
        if record is None or key not in observed:
            raise KeyError(key)
        image = record["image"]
        try:
            dir_fd = os.open(self.folder, DIR_FLAGS)
        except OSError:
            raise KeyError(key) from None
        try:
            fd = os.open(image.name, OPEN_FLAGS, dir_fd=dir_fd)
        except OSError:
            raise KeyError(key) from None
        finally:
            os.close(dir_fd)
        try:
            st = os.fstat(fd)
            sig = stat_signature(st)
            if not stat.S_ISREG(st.st_mode) or sig != record["sig"]:
                raise KeyError(key)
            if st.st_size > LIMIT_IMAGE:
                raise KeyError(key)
            with os.fdopen(os.dup(fd), "rb") as f:
                body = f.read(LIMIT_IMAGE + 1)
        except OSError:
            raise KeyError(key) from None
        finally:
            os.close(fd)
        if len(body) != st.st_size:
            raise KeyError(key)
        return MIME[image.suffix.lower()], body

    def human_ids(self):
        path = self.review / HUMAN_FILE
        try:
            st = os.lstat(path)
            sig = stat_signature(st) if stat.S_ISREG(st.st_mode) else False
        except FileNotFoundError:
            sig = None
        except OSError:
            sig = False
        if sig is not False and self._human_cache and self._human_cache[0] == sig:
            return self._human_cache[1]
        try:
            ids = frozenset(o.evidence_id for o in load_human(self.review).observations)
        except ReviewError:
            self._human_cache = None
            return set()
        if sig is not False:
            self._human_cache = (sig, ids)
        return ids

    # ------------------------------------------------------------ saving

    def apply(self, body):
        try:
            request = request_adapter.validate_python(body)
        except ValidationError as e:
            raise field_problem(e) from None
        with self.lock, review_lock(self.review):
            human = load_human(self.review)
            if request.revision != human.revision:
                raise Conflict()
            updated = self.updated(human, request)
            updated = updated.model_copy(update=dict(revision=human.revision + 1))
            payload = updated.model_dump_json(indent=1).encode() + b"\n"
            write_atomic(self.review, payload)
            self._human_cache = None
            return dict(revision=updated.revision)

    def updated(self, human, request):
        if isinstance(request, SetPolicy):
            policy = human.policy.model_copy(update={request.attribute: request.value})
            return human.model_copy(update=dict(policy=policy))
        key = (request.evidence_id, request.attribute)
        observations = [o for o in human.observations if key_of(o) != key]
        notes = [n for n in human.notes if (n.evidence_id, n.attribute) != key]
        if isinstance(request, Decide):
            observations.append(self.decision(request))
            if note := request.note.strip():
                notes.append(Note(evidence_id=key[0], attribute=key[1], note=note))
        if len(observations) > LIMIT_HUMAN:
            raise Invalid("Too many saved verdicts.")
        return human.model_copy(update=dict(observations=observations, notes=notes))

    def decision(self, request):
        cached = self.current.get(request.evidence_id)
        record = None
        if cached is not None:
            pair = self.entry(cached["image"])
            if pair and pair[0] == request.evidence_id:
                record = pair[1]
                self.current[request.evidence_id] = record
        if record is None:
            record = self.index().get(request.evidence_id)
        if record is None:
            raise Invalid("This image or caption changed since review. It is stale.")
        text = record["text"]
        if text is None:
            raise Invalid("This image has no readable caption text.")
        if request.mode == "confirm":
            if request.verdict or request.caption_phrase or request.observed:
                raise Invalid("Confirm copies the AI verdict; send no verdict fields.")
            source = next((o for o in self.ai if key_of(o) == key_of(request)), None)
            if source is None:
                raise Invalid("There is no AI verdict to confirm for this attribute.")
            fields = source.model_dump(exclude={"source"})
        else:
            if request.verdict is None:
                raise Invalid("Choose a verdict.")
            fields = dict(
                evidence_id=request.evidence_id,
                attribute=request.attribute,
                verdict=request.verdict,
                caption_phrase=request.caption_phrase,
                observed=list(request.observed),
            )
        phrase = fields["caption_phrase"]
        # Confirm follows the audit's (case and whitespace folded) rule; a change is copied exactly.
        exact = request.mode == "confirm" or phrase in (text or "")
        if phrase and not (exact and mentioned(text, phrase)):
            raise Invalid(
                "The caption phrase must be copied exactly from the caption, as whole words."
            )
        try:
            return Observation(source="human", **fields)
        except ValidationError as e:
            message = e.errors()[0]["msg"].removeprefix("Value error, ")
            raise Invalid(message) from None
