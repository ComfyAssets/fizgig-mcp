"""Ask a person about a test's images: a private packet out, verified answers back.

The packet is rebuilt from the saved experiment on every read, so nothing in the folder is
trusted: an edited question or image makes it invalid. Images are shuffled and carry no hint
of trigger, variant or base. No path and no free text ever reaches a tool result.

The report-only group scene has its own packet, so nothing that happens to its images can
touch the answers that count.
"""

import hashlib
import json
import os
import shutil
from dataclasses import dataclass

from .client import Problem, digest
from .feedback import MANIFEST, MAX_JSON, Feedback, Packet
from .flexibility import FLEXIBLE
from .review_files import (
    ReviewError,
    Unsupported,
    need_private_folders,
    read_private,
    save_private,
)

NOTHING = "Nothing: it follows the description"
CANT_TELL = "Can't tell"
WRONG = [
    "Clothing is wrong",
    "Hair is wrong",
    "Setting is wrong",
    "Lighting or pose is wrong",
    "Style is wrong",
    "Visible image defect",
]
FOLLOWING = [NOTHING, *WRONG, CANT_TELL]
HOW_MANY = ["None", "One", "Two", "Three", "Wrong number of people", CANT_TELL]
MAX_BYTES = 120 * 1024 * 1024


@dataclass(frozen=True)
class Item:
    """One image to judge. The same image under the same prompt is asked about once."""

    kind: str  # "following" or "group"
    sha256: str
    prompt: str  # never includes the trigger


def packet_folder(root, experiment_id, group=False):
    name = experiment_id + ("-group" if group else "")
    return root.resolve() / "packets" / name


def shuffled(experiment_id, items):
    return sorted(
        set(items), key=lambda i: digest([experiment_id, i.kind, i.sha256, i.prompt])
    )


def look_for(prompt):
    for text, look, _ in FLEXIBLE.values():
        head, _, tail = text.partition("{who}")
        if prompt.startswith(head) and prompt.endswith(tail):
            return look
    return ""


def question(number, item):
    group = item.kind == "group"
    return dict(
        id=f"q{number:02d}",
        prompt="How many people here look like your subject?"
        if group
        else "What is wrong with this picture?",
        detail=(
            "Count every face that could be mistaken for the subject."
            if group
            else f"Asked for: {item.prompt[:1200]}. Check: {look_for(item.prompt)}."
        ),
        kind="single" if group else "multiple",
        options=HOW_MANY if group else FOLLOWING,
        artifacts=[dict(label="Picture", image=f"img-{number:02d}.png")],
    )


def manifest(items):
    packet = dict(
        version=1,
        title="Judge the test pictures",
        description="Pictures are in random order. Judge each one on its own.",
        questions=[question(n, i) for n, i in enumerate(items, 1)],
    )
    Packet.model_validate(packet)
    return json.dumps(packet, indent=2, ensure_ascii=False).encode() + b"\n"


def create(store, folder, items, text):
    """Build beside the final name and rename, so a half-written packet is never served."""
    need_private_folders()
    images = [store.read_image(i.sha256) for i in items]
    if sum(map(len, images)) > MAX_BYTES:
        raise ReviewError("The pictures are too large for one packet.")
    store.space(sum(map(len, images)))
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    temp = folder.with_name(f".{folder.name}-{os.urandom(6).hex()}")
    temp.mkdir(mode=0o700)
    try:
        for n, body in enumerate(images, 1):
            save_private(temp, f"img-{n:02d}.png", body)
        save_private(temp, MANIFEST, text)
        os.rename(temp, folder)
    except OSError:
        if not folder.is_dir():  # another reader may have finished first
            raise
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def read_answers(folder, items, text):
    """(answered, {question id: options}, notes) of the untouched packet; answers None until submitted."""
    if read_private(folder / MANIFEST, MAX_JSON) != text:
        raise ReviewError("The packet changed.")
    page = Feedback(folder)
    expected = {f"img-{n:02d}.png": i.sha256 for n, i in enumerate(items, 1)}
    if {name: key for name, (key, _) in page.images.items()} != expected:
        raise ReviewError("The packet changed.")
    found = page.responses()
    if found is None:
        return len(page.results().answers), None, 0
    notes = sum(bool(a["note"]) for a in found.values())
    return len(found), {k: a["selected"] for k, a in found.items()}, notes


def ask(store, experiment_id, items, group=False):
    """(public status, {Item: chosen options}). Answers count once submitted, then are kept."""
    items = shuffled(experiment_id, items)
    if not items:
        return dict(status="not_needed"), {}
    text = manifest(items)
    folder = packet_folder(store.root, experiment_id, group)
    key = "answers-" + folder.name.removeprefix("exp-")
    bound = hashlib.sha256(
        text + digest([i.sha256 for i in items]).encode()
    ).hexdigest()
    status = dict(
        questions=len(items),
        open_with=f"uv run --locked fizgig-feedback --experiment {experiment_id}"
        + (" --group" if group else ""),
    )
    try:
        if not folder.exists():
            saved = store.get("answers", key, optional=True)
            if saved and saved.get("bound") == bound:
                return outcome(status, items, saved["answers"], saved["notes"])
            create(store, folder, items, text)
        answered, found, notes = read_answers(folder, items, text)
    except Unsupported as e:
        return dict(status="unavailable", detail=str(e)), {}
    except ReviewError:
        present = folder.exists()
        return dict(
            status="invalid" if present else "unavailable",
            detail="The packet or its answers changed. Move the folder away and score again."
            if present
            else "The feedback packet could not be written.",
        ), {}
    except (OSError, Problem):
        return dict(
            status="unavailable", detail="The feedback packet could not be written."
        ), {}
    if found is None:
        return dict(status, status="waiting", answered=answered), {}
    store.put(key, dict(bound=bound, answers=found, notes=notes))
    return outcome(status, items, found, notes)


def outcome(status, items, answers, notes):
    by_item = {i: answers[f"q{n:02d}"] for n, i in enumerate(items, 1)}
    return dict(status, status="submitted", notes=notes), by_item


def following_verdict(selected):
    if selected == [NOTHING]:
        return "follows"
    if CANT_TELL in selected or NOTHING in selected:
        return "unclear"
    return "misses"
