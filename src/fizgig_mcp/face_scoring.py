"""score_two_subjects: per-subject likeness of couple pictures, through Fizgig's own face models.

The MCP stays GPU-free and face-package-free: faces_helper.py runs under FIZGIG_PYTHON (Fizgig's
venv interpreter) with -I, on CPU, and returns only similarities keyed by opaque ids. The rules
(assignment, swap, blend, bleed) live in two_subject.py. Folders must sit inside the configured
roots (FIZGIG_LIBRARIES, FIZGIG_REFERENCES, FIZGIG_DATASETS, FIZGIG_RENDERS); replies carry ids,
counts and scores, never paths, file names or embeddings.
"""

import fnmatch
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalog import Handle, configured_paths
from .client import Problem
from .datasets import image_id, is_mask
from .jobs import check
from .preview_quality import preview_quality
from .render_scoring import (
    ROLE_PATTERN,
    ROLES,
    hard_part,
    incomplete_note,
    render_groups,
    render_items,
)
from .review_files import safe_folder
from .training import EXTENSIONS, sample_prompts
from .two_subject import (
    THRESHOLDS,
    Tested,
    aggregate,
    findings,
    hard_scenes,
    parse_preview,
    prompt_role,
    score_image,
    score_solo,
)

HELPER = Path(__file__).with_name("faces_helper.py")
MAX_IMAGES = 400
MAX_REFERENCES = 300
MAX_FLAGGED = 50
TIMEOUT_BASE = 120  # seconds: model load and references
TIMEOUT_PER_IMAGE = 4
TIMEOUT_MAX = 3600
REPLY_LIMIT = 8 * 1024**2
PAD = 0.15  # 0.6 caught the partner's head when faces touch (9 false swaps, 2026-12-19)
MIN_FACE = 40  # pixels; smaller detections are background faces

Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,32}$")]
Folder = Annotated[str, Field(min_length=1, max_length=4096)]
Pattern = Annotated[str, Field(pattern=r"^[^/\\\x00]{1,64}$")]


class Subject(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Label
    references: Folder


class ImageSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Label
    folder: Folder
    pattern: Pattern = "*"
    role: Literal["both", "none"]


def scoring_roots(libraries, photos):
    """Every folder score_two_subjects may read: libraries, FIZGIG_REFERENCES entries that are
    folders (a listed photo never opens its folder), datasets and renders."""
    roots = list(libraries.values())
    roots += [p for p in photos if p.is_dir()]
    roots += configured_paths("FIZGIG_DATASETS", list)
    roots += configured_paths("FIZGIG_RENDERS", list)
    return roots


def allowed_folder(value, roots):
    path = Path(value)
    check(
        path.is_absolute() and ".." not in path.parts and "\0" not in value,
        "Give absolute folders without '..'.",
    )
    check(
        any(path.is_relative_to(r) for r in roots),
        "A folder is outside FIZGIG_LIBRARIES, FIZGIG_REFERENCES, FIZGIG_DATASETS and "
        "FIZGIG_RENDERS. Nothing was scored.",
    )
    check(
        safe_folder(path),
        "A folder is missing, a link, inside a link or not a plain folder.",
    )
    return path


def pictures(folder, pattern="*"):
    """Regular, non-link pictures directly in the folder, masks excluded, sorted by name."""
    found = []
    for entry in sorted(folder.iterdir(), key=lambda p: p.name):
        if (
            entry.suffix.lower() in EXTENSIONS
            and not is_mask(entry.name)
            and fnmatch.fnmatch(entry.name, pattern)
            and not entry.is_symlink()
            and entry.is_file()
        ):
            found.append(entry)
    return found


def is_program(path, windows=os.name == "nt"):
    """Whether this file can be started. Windows calls every file executable, so there it must
    be an .exe, as every Python is."""
    return (
        path.is_file()
        and os.access(path, os.X_OK)
        and (not windows or path.suffix.lower() == ".exe")
    )


def helper_python(what="Face scoring is"):
    value = os.getenv("FIZGIG_PYTHON", "").strip()
    check(
        value,
        f"{what} off: set FIZGIG_PYTHON to Fizgig's own Python (for example "
        "<Fizgig>/venv/bin/python), then restart the MCP.",
    )
    path = Path(value).expanduser()
    check(
        path.is_absolute() and is_program(path),
        "FIZGIG_PYTHON is not an executable file.",
    )
    return path


def fizgig_source(python):
    """Fizgig's src folder: FIZGIG_SOURCE, else <venv>/../src next to FIZGIG_PYTHON."""
    value = os.getenv("FIZGIG_SOURCE", "").strip()
    source = Path(value).expanduser() if value else python.parent.parent.parent / "src"
    check(
        source.is_absolute() and (source / "fizgig" / "face_utils.py").is_file(),
        "Fizgig's source folder was not found next to FIZGIG_PYTHON. Set FIZGIG_SOURCE "
        "to Fizgig's src folder.",
    )
    return source


HELPER_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "XDG_CACHE_HOME")
# Windows' own names for the same: Python cannot start or find its home without them.
HELPER_ENV += ("SYSTEMROOT", "USERPROFILE", "LOCALAPPDATA", "TEMP", "TMP")


def helper_env():
    """The minimal environment of a helper process: no secrets, no GPU."""
    env = {k: v for k, v in os.environ.items() if k in HELPER_ENV}
    return env | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")


def timeout_for(count):
    return min(TIMEOUT_MAX, TIMEOUT_BASE + TIMEOUT_PER_IMAGE * count)


HELPER_ERRORS = {
    "bad_request": "The face helper rejected the request.",
    "fizgig_import": "The face helper could not load Fizgig's face tools from FIZGIG_PYTHON.",
    "embedder_unavailable": "Fizgig's AdaFace embedder is unavailable in that environment.",
    "no_reference_faces": "No face was found in one subject's reference photos.",
}


def run_helper(request, count):
    """The helper's reply for the request, validated. Raises Problem on every failure."""
    python = helper_python()
    request = dict(request, source=str(fizgig_source(python)))
    try:
        done = subprocess.run(
            [str(python), "-I", str(HELPER)],
            input=json.dumps(request),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_for(count),
            env=helper_env(),
            cwd=request["source"],
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise Problem(
            f"Face scoring took longer than {timeout_for(count)} s and was stopped. "
            "Score fewer images."
        ) from None
    except OSError:
        raise Problem("FIZGIG_PYTHON could not be started.") from None
    return parse_reply(done.returncode, done.stdout, count)


def parse_reply(code, stdout, count):
    def no_constants(name):
        raise ValueError(name)

    def whole_int(value):
        if type(value) is not int:
            raise ValueError
        return value

    def finite_score(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError
        return round(float(value), 4)

    try:
        if len(stdout) > REPLY_LIMIT:
            raise ValueError
        reply = json.loads(stdout, parse_constant=no_constants)
        if not isinstance(reply, dict):
            raise ValueError
    except ValueError:
        raise Problem(
            f"The face helper failed (exit {code}) without a readable reply."
        ) from None
    if not reply.get("ok"):
        error = str(reply.get("error"))
        raise Problem(
            HELPER_ERRORS.get(error, f"The face helper failed (exit {code}).")
        )
    try:
        thresholds = {k: finite_score(reply["thresholds"][k]) for k in THRESHOLDS}
        subjects = [
            dict(
                references=whole_int(s["references"]),
                reference_faces=whole_int(s["reference_faces"]),
                own_median=None
                if s["own_median"] is None
                else finite_score(s["own_median"]),
            )
            for s in reply["subjects"]
        ]
        images = reply["images"]
        if (
            code != 0
            or len(subjects) != 2
            or not isinstance(images, dict)
            or len(images) > count
            or not all(0 < v < 1 for v in thresholds.values())
        ):
            raise ValueError
        cross = finite_score(reply["cross_similarity"])
    except (KeyError, TypeError, ValueError):
        raise Problem("The face helper's reply was malformed.") from None
    return dict(thresholds=thresholds, subjects=subjects, cross=cross, images=images)


RESERVED_NAMES = frozenset({"images", "flags", "faces"})  # keys of a score reply


def check_names(subjects):
    check(
        len({s.name for s in subjects}) == 2, "Give the two subjects different names."
    )
    check(
        not {s.name for s in subjects} & RESERVED_NAMES,
        "Subject names cannot be images, flags or faces.",
    )


def reference_photos(subjects, roots):
    """Each subject's reference pictures, from an allowed folder."""
    refs = []
    for s in subjects:
        found = pictures(allowed_folder(s.references, roots))
        check(found, f"No pictures in {s.name}'s reference folder.")
        check(
            len(found) <= MAX_REFERENCES,
            f"{s.name}'s reference folder holds more than {MAX_REFERENCES} pictures.",
        )
        refs.append(found)
    return refs


def helper_request(refs, pictures_by_key):
    return dict(
        pad=PAD,
        min_face=MIN_FACE,
        subjects=[dict(references=[str(p) for p in r]) for r in refs],
        images=[dict(key=k, path=str(p)) for k, p in pictures_by_key],
    )


def picture_row(role, names, faces, thresholds):
    """score_image for both or none, score_solo for the name of the one person expected."""
    if role in ROLES:
        return score_image(role, faces, thresholds)
    return score_solo(role, names, faces, thresholds)


def scored_row(role, names, data, thresholds):
    """One picture's row from the helper's reply, None when it could not be read."""
    if not isinstance(data, dict) or "faces" not in data:
        return None
    try:
        return picture_row(role, names, data["faces"], thresholds)
    except ValueError:
        raise Problem("The face helper's reply was malformed.") from None


def set_coverage(group):
    return Tested(
        scenes=frozenset(hard_scenes(group["id"]) if group["both"] else ()),
    )


def preview_coverage(previews, indices):
    """What a run's scored previews already test, over all their epochs. indices: the prompts
    that have a scored preview."""
    roles = {r for r in ("both", "none") if any(e[r] for e in previews["epochs"])}
    return Tested(
        scenes=frozenset(
            s
            for p in previews["prompts"]
            if p["role"] == "both" and p["index"] in indices
            for s in p.get("hard_scenes", ())
        ),
        roles=frozenset(roles),
        epochs=frozenset(e["epoch"] for e in previews["epochs"]),
    )


class FaceScoring:
    """Workbench mixin: two-subject likeness through Fizgig's face models (read-only)."""

    def score_two_subjects(
        self,
        subjects: Annotated[list[Subject], Field(min_length=2, max_length=2)],
        images: Annotated[list[ImageSet], Field(max_length=20)] | None = None,
        run: Handle | None = None,
        epochs: Annotated[
            list[Annotated[int, Field(ge=0, le=100000)]], Field(max_length=200)
        ]
        | None = None,
        preview_roles: Annotated[
            list[Literal["both", "none", "skip"]], Field(max_length=32)
        ]
        | None = None,
        experiment_id: Handle | None = None,
        render_roles: Annotated[
            list[Annotated[str, Field(pattern=ROLE_PATTERN)]], Field(max_length=16)
        ]
        | None = None,
        per_image: bool = False,
        max_images: Annotated[int, Field(ge=1, le=MAX_IMAGES)] = MAX_IMAGES,
    ):
        """Score each of two people in couple pictures with Fizgig's AdaFace embedder (CPU, run by FIZGIG_PYTHON). subjects: two {name, references} with a folder of each person's training photos; each reference centroid also gets its leave-one-out own-set median (the ceiling) and the cross-subject similarity. images: sets {id, folder, pattern, role}: role both = both triggers (best distinct face assignment; flags swap and blend), none = no trigger (bleed: highest similarity of any face to each person). run: a run handle to score its own full-strength previews by epoch (optionally only epochs), with roles from its two DOP triggers or preview_roles by prompt index, plus preview_quality (Turbo previews are not conclusive). experiment_id: a full-quality test, whose finished pictures are scored from the local store and averaged by_lora (epoch), by_scene (prompt), by_seed and per LoRA within each scene (cells); roles are the ones planned with the test, else read from the prompt labels (couple = both, no-trigger = none, solo = skipped); render_roles by prompt position replaces them (both, none, skip or a subject's name: only that person is expected). Folders must be inside FIZGIG_LIBRARIES, FIZGIG_REFERENCES, FIZGIG_DATASETS or FIZGIG_RENDERS. Read-only; ids, counts and scores only."""
        # The server passes model_dump() output: nested models arrive as plain dicts.
        subjects = [
            Subject.model_validate(s) if isinstance(s, dict) else s for s in subjects
        ]
        images = [
            ImageSet.model_validate(i) if isinstance(i, dict) else i
            for i in images or []
        ]
        check(
            images or run or experiment_id,
            "Give image sets, a run or a full-quality experiment_id.",
        )
        check(
            epochs is None and preview_roles is None or run is not None,
            "epochs and preview_roles need a run.",
        )
        check(
            render_roles is None or experiment_id is not None,
            "render_roles need an experiment_id.",
        )
        check_names(subjects)
        ids = [s.id for s in images or []]
        check(len(set(ids)) == len(ids), "Give every image set its own id.")
        roots = scoring_roots(self.libraries, self.photos)
        refs = reference_photos(subjects, roots)
        items = []  # (key, path, role, group)
        for spec in images or []:
            folder = allowed_folder(spec.folder, roots)
            for p in pictures(folder, spec.pattern):
                items.append(
                    (f"{spec.id}:{image_id(p.name)}", p, spec.role, ("set", spec.id))
                )
        previews = None
        if run is not None:
            previews, preview_items = self.preview_items(run, epochs, preview_roles)
            items += preview_items
        renders = None
        if experiment_id is not None:
            renders, finished = render_items(
                self.store,
                experiment_id,
                self.get_experiment(experiment_id),
                render_roles,
                [s.name for s in subjects],
            )
            items += finished
        check(items, "No pictures matched.")
        check(
            len(items) <= max_images,
            f"{len(items)} pictures matched, more than max_images ({max_images}). "
            "Narrow the pattern or the epochs, or skip prompts with render_roles.",
        )
        reply = run_helper(
            helper_request(refs, [(k, p) for k, p, _, _ in items]), len(items)
        )
        return self.two_subject_report(
            subjects, items, reply, previews, renders, per_image
        )

    def preview_items(self, run, epochs, roles):
        record, _ = self.signal_record(run)
        values = record.get("values") if isinstance(record.get("values"), dict) else {}
        lora, output = record.get("lora"), record.get("output_dir")
        check(
            isinstance(lora, str) and Path(lora).name == lora and lora,
            "The run lacks a name.",
        )
        sample = Path(str(output or "")) / "sample"
        check(
            safe_folder(sample),
            "The run's preview folder is missing, a link or not a plain folder.",
        )
        prompts = sample_prompts(values)
        triggers = [
            str(values.get("FAMILY_DOP_TRIGGER") or ""),
            str(values.get("FAMILY_DOP_TRIGGER2") or ""),
        ]
        if roles is None:
            detected = [prompt_role(p, triggers) for p in prompts]
            check(
                None not in detected,
                "The run does not record two subject triggers. Give preview_roles by prompt index.",
            )
            roles = ["skip" if r == "one" else r for r in detected]
        check(
            len(roles) == len(prompts),
            f"preview_roles needs one role for each of the run's {len(prompts)} preview prompts.",
        )
        wanted = set(epochs) if epochs is not None else None
        newest = {}  # a resumed run can hold several files per cell: keep the latest by name
        for p in pictures(sample):
            parsed = parse_preview(p.name, lora)
            if not parsed:
                continue
            epoch, index, seed = parsed
            if (
                index >= len(roles)
                or roles[index] == "skip"
                or (wanted is not None and epoch not in wanted)
            ):
                continue
            key = f"e{epoch}-p{index}-s{seed}"
            newest[key] = (key, p, roles[index], ("epoch", epoch, index))
        items = list(newest.values())
        info = dict(
            run=run,
            preview_quality=preview_quality(record),
            prompts=[
                dict(index=i, role=r, **hard_part(dict(text=p)))
                for i, (r, p) in enumerate(zip(roles, prompts, strict=True))
            ],
        )
        return info, items

    @staticmethod
    def two_subject_report(subjects, items, reply, previews, renders, per_image):
        names = [s.name for s in subjects]
        thresholds = reply["thresholds"]
        rows, unreadable = [], 0
        for key, _, role, origin in items:
            row = scored_row(role, names, reply["images"].get(key), thresholds)
            if row is None:
                unreadable += 1
                continue
            rows.append((key, origin, row))
        result = dict(
            embedder="adaface",
            thresholds=thresholds,
            subjects=[
                dict(name=n, **s, ceiling_note="own-set median, leave-one-out")
                for n, s in zip(names, reply["subjects"], strict=True)
            ],
            cross_similarity=reply["cross"],
            scored=len(rows),
            unreadable=unreadable,
        )
        ceilings = [s["own_median"] for s in reply["subjects"]]
        set_ids = dict.fromkeys(o[1] for _, _, _, o in items if o[0] == "set")
        result["sets"] = [
            dict(
                id=i,
                **aggregate(
                    [r for _, o, r in rows if o == ("set", i)], names, thresholds
                ),
            )
            for i in set_ids
        ]
        for group in result["sets"]:
            group["findings"] = findings(
                [(None, group)],
                names,
                ceilings,
                thresholds,
                tested=set_coverage(group),
            )
        if previews is not None:
            epochs = sorted({o[1] for _, o, _ in rows if o[0] == "epoch"})
            previews["epochs"] = [
                dict(
                    epoch=e,
                    **aggregate(
                        [r for _, o, r in rows if o[:2] == ("epoch", e)],
                        names,
                        thresholds,
                    ),
                )
                for e in epochs
            ]
            previews["findings"] = findings(
                [(e["epoch"], e) for e in previews["epochs"]],
                names,
                ceilings,
                thresholds,
                conclusive=previews["preview_quality"]["conclusive"],
                tested=preview_coverage(
                    previews, {o[2] for _, o, _ in rows if o[0] == "epoch"}
                ),
            )
            result["previews"] = previews
        if renders is not None:
            scored = [(o[1], r) for _, o, r in rows if o[0] == "render"]
            result["renders"] = render_groups(
                renders, scored, names, ceilings, thresholds
            )
        flagged = [
            dict(
                image=k,
                **{x: r[x] for x in ("role", "faces", "flags")},
                **({"scores": r["scores"]} if "scores" in r else {"bleed": r["bleed"]}),
            )
            for k, _, r in rows
            if r["flags"]
        ]
        result["flagged"] = flagged[:MAX_FLAGGED]
        result["flagged_total"] = len(flagged)
        if per_image:
            result["per_image"] = [dict(image=k, **r) for k, _, r in rows]
        notes = [
            f"Scores are cosine similarities to each person's reference centroid; "
            f"{thresholds['match']} is Fizgig's match line, {thresholds['borderline']} borderline. "
            "Compare with each person's own-set median, not across embedders.",
            "swap: the face given to one person resembles the other more; blend: one face "
            "matches both; bleed: a face in a no-trigger picture matches a person. Findings "
            "quote the median likeness and the highest bleed; the tables also list the mean.",
        ]
        if previews is not None and not previews["preview_quality"]["conclusive"]:
            notes.append(previews["preview_quality"]["note"])
        if renders is not None:
            notes += incomplete_note(renders, len(scored))
        result["interpretation"] = " ".join(notes)
        return result
