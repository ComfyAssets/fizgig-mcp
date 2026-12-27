"""Serve an operator-authored feedback packet. No MCP, model, GPU or dataset access."""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import threading
from pathlib import Path
from typing import Annotated, Literal

from filelock import FileLock, Timeout
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from . import config, review_web
from .client import Problem
from .review_files import (
    Conflict,
    Invalid,
    Malformed,
    ReviewError,
    checked_dir,
    file_identity,
    need_private_folders,
    read_private,
    save_private,
)

MANIFEST = "feedback.json"
RESULT = "answers.json"
MAX_JSON = 1024 * 1024
MAX_IMAGE = 16 * 1024 * 1024
MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
SIGNATURES = {
    "image/png": re.compile(rb"\x89PNG\r\n\x1a\n"),
    "image/jpeg": re.compile(rb"\xff\xd8\xff"),
    "image/webp": re.compile(rb"RIFF.{4}WEBP", re.S),
}
Id = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)
]
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1500)]
Revision = Annotated[int, Field(ge=0)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_max_length=5000)


class Artifact(Strict):
    label: Label
    text: Annotated[str, Field(max_length=5000)] = ""
    image: (
        Annotated[
            str,
            Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,120}\.(png|jpg|jpeg|webp)$"),
        ]
        | None
    ) = None

    @model_validator(mode="after")
    def has_content(self):
        if not self.image and not self.text.strip():
            raise ValueError("Empty artifact")
        return self


class Question(Strict):
    id: Id
    prompt: Label
    detail: Text = ""
    kind: Literal["single", "multiple", "text"] = "single"
    options: Annotated[list[Label], Field(max_length=12)] = []
    artifacts: Annotated[list[Artifact], Field(max_length=6)] = []

    @model_validator(mode="after")
    def choices(self):
        if (
            len(set(self.options)) != len(self.options)
            or (self.kind == "text" and self.options)
            or (self.kind != "text" and len(self.options) < 2)
        ):
            raise ValueError("Invalid options")
        return self


class Packet(Strict):
    version: Annotated[int, Field(ge=1, le=1)]
    title: Label
    description: Text = ""
    questions: Annotated[list[Question], Field(min_length=1, max_length=100)]

    @model_validator(mode="after")
    def unique(self):
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("Duplicate question IDs")
        return self


class Answer(Strict):
    selected: Annotated[
        list[Annotated[int, Field(ge=0, lt=12)]], Field(max_length=12)
    ] = []
    note: Text = ""

    def check(self, q):
        n = len(self.selected)
        if len(set(self.selected)) != n or any(
            i >= len(q.options) for i in self.selected
        ):
            raise Invalid("Choose only the listed options.")
        if q.kind == "text" and not self.note:
            raise Invalid("Enter a response first.")
        if q.kind == "single" and n != 1 or q.kind == "multiple" and not n:
            raise Invalid("Choose an answer first.")


class Results(Strict):
    version: Annotated[int, Field(ge=1, le=1)] = 1
    evidence: str
    revision: Revision = 0
    submitted: bool = False
    answers: dict[Id, Answer] = {}


class Decide(Strict):
    revision: Revision
    op: Literal["answer"]
    id: Id
    answer: Answer


class Submit(Strict):
    revision: Revision
    op: Literal["submit"]


CHANGE = TypeAdapter(Decide | Submit)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Feedback:
    """One immutable packet with a revisioned draft and an explicit final submission."""

    def __init__(self, folder):
        need_private_folders()
        self.folder = checked_dir(folder, "private feedback folder")
        if self.folder.stat().st_mode & 0o077:
            raise ReviewError("Use a dedicated private folder with permissions 700.")
        self.lock = threading.Lock()
        self._verified = {}  # path -> file_identity last verified against expected bytes/hash
        manifest = self.folder / MANIFEST
        self.raw = read_private(manifest, MAX_JSON)
        try:
            self.packet = Packet.model_validate_json(self.raw or b"")
        except ValidationError:
            raise ReviewError(
                "Missing or invalid feedback.json. Check the packet schema."
            ) from None
        self.questions = {q.id: q for q in self.packet.questions}
        self.public = self.packet.model_dump()
        self.images = {}
        self.by_key = {}
        sizes = 0
        for q in self.public["questions"]:
            for a in q["artifacts"]:
                name = a.pop("image")
                if name:
                    path = self.folder / name
                    before = self._regular_identity(path)
                    body = read_private(path, MAX_IMAGE)
                    if not body:
                        raise ReviewError("Missing or empty artifact image.")
                    if not SIGNATURES[MIME[path.suffix]].match(body):
                        raise ReviewError(
                            f"{name} does not match its extension. Export it as PNG, JPEG or WebP."
                        )
                    sizes += len(body)
                    if sizes > 128 * MAX_JSON:
                        raise ReviewError("Use at most 128 MiB of images per packet.")
                    key = sha(body)
                    self.images[name] = (key, path)
                    self.by_key.setdefault(key, path)
                    if before and before == self._regular_identity(path):
                        self._verified[path] = before
                    a["image_id"] = key
        self.evidence = sha(
            self.raw
            + json.dumps(sorted((n, k) for n, (k, _) in self.images.items())).encode()
        )
        self.results()

    @staticmethod
    def _regular_identity(path):
        try:
            st = os.lstat(path)
        except OSError:
            return None
        return file_identity(st) if stat.S_ISREG(st.st_mode) else None

    def check_folder(self):
        if (
            not self.folder.is_dir()
            or self.folder.resolve() != self.folder
            or self.folder.stat().st_mode & 0o077
        ):
            raise ReviewError("The review directory is no longer private.")

    def _unchanged(self, path, expected, limit, *, raw=False):
        before = self._regular_identity(path)
        if before is not None and self._verified.get(path) == before:
            return True
        body = read_private(path, limit)
        ok = (body == expected) if raw else (sha(body or b"") == expected)
        if not ok:
            self._verified.pop(path, None)
            return False
        if before is not None and before == self._regular_identity(path):
            self._verified[path] = before
        else:
            self._verified.pop(path, None)
        return True

    def verify(self):
        self.check_folder()
        if not self._unchanged(self.folder / MANIFEST, self.raw, MAX_JSON, raw=True):
            raise ReviewError("Packet changed. Create a new private review folder.")
        for key, path in self.images.values():
            if not self._unchanged(path, key, MAX_IMAGE):
                raise ReviewError(
                    "An artifact changed. Create a new private review folder."
                )

    def image(self, key):
        self.check_folder()
        path = self.by_key.get(key)
        if path is not None:
            body = read_private(path, MAX_IMAGE)
            if body and sha(body) == key:
                return MIME[path.suffix], body
        raise KeyError

    def results(self):
        raw = read_private(self.folder / RESULT, MAX_JSON)
        if raw is None:
            return Results(evidence=self.evidence)
        try:
            saved = Results.model_validate_json(raw)
            if (
                saved.evidence != self.evidence
                or saved.submitted
                and len(saved.answers) != len(self.questions)
            ):
                raise ValueError
            for key, answer in saved.answers.items():
                answer.check(self.questions[key])
            return saved
        except (ValueError, Invalid, KeyError):
            raise ReviewError(
                "Answers are invalid or belong to other evidence. Preserve the file and start a new packet."
            ) from None

    def responses(self):
        """Final answers for a local caller. Free text is untrusted and private."""
        self.verify()
        saved = self.results()
        if not saved.submitted:
            return None
        return {
            key: dict(
                selected=[self.questions[key].options[i] for i in answer.selected],
                note=answer.note,
            )
            for key, answer in saved.answers.items()
        }

    def data(self):
        with self.lock:
            self.verify()
            return dict(
                self.public,
                **self.results().model_dump(exclude={"version", "evidence"}),
            )

    def apply(self, body):
        try:
            change = CHANGE.validate_python(body)
        except ValidationError:
            raise Malformed("Invalid response fields.") from None
        with self.lock:
            self.check_folder()
            try:
                with FileLock(self.folder / ".feedback.lock", timeout=2):
                    self.verify()
                    saved = self.results()
                    if saved.revision != change.revision or saved.submitted:
                        raise Conflict
                    if isinstance(change, Decide):
                        if change.id not in self.questions:
                            raise Invalid("Unknown question.")
                        change.answer.check(self.questions[change.id])
                        saved.answers[change.id] = change.answer
                    elif len(saved.answers) < len(self.questions):
                        raise Invalid("Answer every question before submitting.")
                    else:
                        saved.submitted = True
                    saved.revision += 1
                    payload = saved.model_dump_json(indent=2).encode() + b"\n"
                    if len(payload) > MAX_JSON:
                        raise Invalid("Responses are too large.")
                    save_private(self.folder, RESULT, payload)
                    return dict(revision=saved.revision)
            except Timeout:
                raise Conflict from None


class FeedbackHandler(review_web.Handler):
    static = review_web.assets("feedback")
    image_route = re.compile(r"image/([a-f0-9]{64})")


def experiment_folder(key, group=False):
    """The packet of one experiment of the configured Fizgig. Contacts nothing."""
    from .client import Client
    from .packet import packet_folder
    from .store import SnapshotReader

    if not re.fullmatch(r"exp-[0-9a-f]{24,32}", key):
        raise ReviewError("Use an experiment ID such as exp-0123….")
    try:
        folder = packet_folder(SnapshotReader(Client().url).root, key, group)
    except Problem as e:
        raise ReviewError(str(e)) from None
    need_private_folders()
    if not folder.is_dir():
        raise ReviewError("No packet for this experiment. Run score_experiment first.")
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    place = parser.add_mutually_exclusive_group(required=True)
    place.add_argument(
        "--review", help="Dedicated private folder containing feedback.json"
    )
    place.add_argument(
        "--experiment",
        help="Open the packet that score_experiment wrote for this trigger test",
    )
    parser.add_argument(
        "--group",
        action="store_true",
        help="With --experiment: open the separate packet of the optional group scene",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--init",
        action="store_true",
        help="Create a new private folder with an editable example packet",
    )
    action.add_argument(
        "--status",
        action="store_true",
        help="Check progress without serving or revealing answers",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--minutes", type=int, default=120)
    config.add_option(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.minutes <= 1440 or not 0 <= args.port <= 65535:
        parser.error("Choose 1–1440 minutes and port 0–65535.")
    if args.experiment and args.init:
        parser.error("Use --init with --review only.")
    if args.group and not args.experiment:
        parser.error("Use --group with --experiment only.")
    try:
        config.load(args.config)
    except Problem as e:
        parser.error(str(e))
    try:
        folder = (
            experiment_folder(args.experiment, args.group)
            if args.experiment
            else Path(os.path.abspath(args.review))
        )
        if args.init:
            if folder.parent.resolve() != folder.parent:
                raise ReviewError("Use a resolved parent folder.")
            need_private_folders()
            try:
                folder.mkdir(mode=0o700)
            except FileExistsError:
                raise ReviewError(
                    "Choose a new folder. Existing reviews are never overwritten."
                ) from None
            save_private(
                folder,
                MANIFEST,
                Path(__file__).with_name("feedback_example.json").read_bytes(),
            )
            print(
                "Created feedback.json. Edit it before starting the review.",
                file=sys.stderr,
            )
            return
        review = Feedback(folder)
        if args.status:
            saved = review.results()
            print(
                json.dumps(
                    dict(
                        answered=len(saved.answers),
                        total=len(review.questions),
                        submitted=saved.submitted,
                        revision=saved.revision,
                    )
                ),
                file=sys.stderr,
            )
            return
        with review_web.make_server(
            review, args.host, args.port, args.minutes, FeedbackHandler
        ) as srv:
            print(
                f"http://{review_web.netloc(srv.host, srv.server_port)}{srv.prefix}",
                file=sys.stderr,
                flush=True,
            )
            review_web.serve(srv)
    except (ReviewError, ValueError) as e:
        parser.error(str(e))
    except OSError:
        parser.error("Cannot access the private folder or bind the requested address.")


if __name__ == "__main__":
    main()
