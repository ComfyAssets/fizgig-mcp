"""plan_comfy_loras: copy chosen epochs into ComfyUI's loras folder and set their triggers.

Files go only into a subfolder of a FIZGIG_COMFY_LORAS root, never through a link. Each copy is
written under a temporary name, checked by size and SHA-256, then linked to its final name:
linking fails when the name is taken, so an existing file is never overwritten, not even one
that appears after the last check. Trigger words go through LoRA Manager's HTTP API: scan, read,
save once, read back (see comfy_client.py for why). Words someone else set are kept.

Copying uses no GPU, so it is allowed while a run trains. Paths stay in the local store under a
clp- key; a lcp- record per file lets plan_full_quality_test find the copy of a checkpoint.
"""

import logging
import os
import re
import shutil
import uuid
from typing import Annotated

from pydantic import Field

from .catalog import Handle, sha
from .client import Problem, Uncertain, digest
from .comfy_render import lora_roots, shown_words
from .jobs import check
from .review_files import is_link, safe_folder

OPERATION = "comfy_loras"
MAX_FILES = 20
MAX_DEPTH = 4
MARGIN = 256 * 1024**2  # bytes left free on the drive
FOLDER = re.compile(r"[A-Za-z0-9_][\w. +-]{0,99}")

Word = Annotated[str, Field(pattern=r"^\S(?:[^\r\n]{0,98}\S)?$")]


def free_bytes(path):
    return shutil.disk_usage(path).free


def subfolder_parts(value):
    parts = value.split("/")
    check(
        len(parts) <= MAX_DEPTH
        and all(FOLDER.fullmatch(p) and not p.endswith((".", " ")) for p in parts),
        "Give a plain relative subfolder, at most four levels, such as Krea2/subject-v1.",
    )
    return parts


def walk(root, parts, create=False):
    """The subfolder, refusing links and files on the way; made only when create is set."""
    check(
        safe_folder(root), "A FIZGIG_COMFY_LORAS entry is not an existing plain folder."
    )
    folder = root
    for part in parts:
        folder = folder / part
        if create:
            folder.mkdir(exist_ok=True)
        check(
            not is_link(folder) and (folder.is_dir() or not folder.exists()),
            "The subfolder is a link or a file. Nothing was written through it.",
        )
    return folder


def already_there(target, source_sha, size):
    """True for an identical file, False for a free name; anything else is a refusal."""
    if not os.path.lexists(target):
        return False
    check(
        not target.is_symlink()
        and target.is_file()
        and target.stat().st_size == size
        and sha(target) == source_sha,
        "A different file already has one of these names in that subfolder. It is never "
        "overwritten: choose another subfolder.",
    )
    return True


def copy_verified(source, target, source_sha, size):
    """Copy under a temporary name, verify, then take the final name only if it is free."""
    temp = target.with_name(f".fizmcp-{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temp)
        with temp.open("rb+") as f:
            os.fsync(f.fileno())
        check(
            temp.stat().st_size == size and sha(temp) == source_sha,
            "A copy did not match its checkpoint and was removed.",
        )
        os.link(temp, target)
    except FileExistsError:
        raise Problem(
            "A file with that name appeared during the copy. It was not overwritten."
        ) from None
    except OSError as e:
        raise Problem(
            f"A copy could not be written ({type(e).__name__}). Check the drive's space, "
            "permissions and hard-link support."
        ) from None
    finally:
        temp.unlink(missing_ok=True)


class ComfyLoras:
    """Workbench mixin: put epochs where ComfyUI finds them."""

    def plan_comfy_loras(
        self,
        checkpoints: Annotated[list[Handle], Field(min_length=1, max_length=MAX_FILES)],
        subfolder: Annotated[str, Field(min_length=1, max_length=400)],
        trigger_words: Annotated[list[Word], Field(min_length=1, max_length=10)]
        | None = None,
        root: Annotated[int, Field(ge=0, le=20)] = 0,
    ):
        """Preview copying up to 20 LoRA checkpoints into a subfolder of ComfyUI's loras folder (the FIZGIG_COMFY_LORAS entry at position root), optionally setting the same LoRA Manager trigger_words on each. Every copy is checked by size and SHA-256; an identical file is kept and a different one is never overwritten. Trigger words already set to something else are kept. Writes nothing; run the plan_id with run_experiment under the comfy grant. Afterwards plan_full_quality_test accepts the same checkpoint handles."""
        check(len(set(checkpoints)) == len(checkpoints), "List each checkpoint once.")
        args = dict(
            operation=OPERATION,
            checkpoints=checkpoints,
            subfolder=subfolder,
            trigger_words=trigger_words,
            root=root,
        )
        return self.register(args, *self.prepare_comfy_loras(args)[:3])

    def prepare_comfy_loras(self, args):
        roots = lora_roots()
        check(args["root"] < len(roots), "Unknown root position in FIZGIG_COMFY_LORAS.")
        root = roots[args["root"]]
        parts = subfolder_parts(args["subfolder"])
        folder = walk(root, parts)
        files = []
        for key in args["checkpoints"]:
            source = self.resolve(key)
            size, source_sha = source.stat().st_size, sha(source)
            files.append(
                dict(
                    checkpoint=key,
                    name=source.name,
                    sha256=source_sha,
                    bytes=size,
                    present=already_there(folder / source.name, source_sha, size),
                )
            )
        check(
            len({f["name"].casefold() for f in files}) == len(files),
            "Two checkpoints have the same file name. Copy them into separate subfolders.",
        )
        need = sum(f["bytes"] for f in files if not f["present"])
        check(
            need + MARGIN <= free_bytes(root) or not need,
            "Not enough free space on ComfyUI's LoRA drive. Nothing was written.",
        )
        words = args["trigger_words"]
        plan = dict(
            operation=OPERATION,
            gpu=False,
            files=len(files),
            to_copy=sum(not f["present"] for f in files),
            already_there=sum(f["present"] for f in files),
            bytes=need,
            trigger_words=words,
            loras=[
                {k: f[k] for k in ("checkpoint", "name", "sha256", "bytes", "present")}
                for f in files
            ],
            cases=[f["checkpoint"] for f in files],
            effects=[
                "Copies LoRA files into ComfyUI's loras folder. Existing files are never "
                "overwritten and the originals are untouched."
            ]
            + (
                [
                    "Lets LoRA Manager scan the subfolder, then saves the trigger words "
                    "of each file that has none."
                ]
                if words
                else []
            ),
        )
        secret = dict(root=str(root), parts=parts, files=files)
        binding = digest([plan, secret])
        guard = "clp-" + binding[:24]
        self.store.put(guard, secret)
        return plan, binding, [], guard

    # -- executing

    def comfy_loras_work(self, r, guard):
        """Copy, then set triggers; sets the record's final state itself."""
        r.update(copied=0, already_there=0)
        words = r["plan"]["trigger_words"]
        if words:
            r.update(triggers_set=0, triggers_kept=0, trigger_words_read=[])
        try:
            secret = self.store.get("clp", guard)
            paths = self.copy_loras(r, secret)
            if words:
                self.set_triggers(r, "/".join(secret["parts"]), paths, words)
            r["state"] = "complete"
        except Problem as e:
            r.update(state="partial" if r["completed"] else "failed", detail=str(e))
        except Exception as e:
            logging.getLogger(__name__).error(
                "LoRA copy worker failed (%s)", type(e).__name__
            )
            r.update(
                state="partial" if r["completed"] else "unknown",
                detail="Unexpected local error. Check ComfyUI's loras folder.",
            )

    def copy_loras(self, r, secret):
        root = next(x for x in lora_roots() if str(x) == secret["root"])
        folder = walk(root, secret["parts"], create=True)
        paths = []
        for f in secret["files"]:
            source, target = self.resolve(f["checkpoint"]), folder / f["name"]
            walk(root, secret["parts"])
            if already_there(target, f["sha256"], f["bytes"]):
                r["already_there"] += 1
            else:
                copy_verified(source, target, f["sha256"], f["bytes"])
                r["copied"] += 1
            self.store.put(
                "lcp-" + f["sha256"][:24],
                dict(root=secret["root"], name="/".join([*secret["parts"], f["name"]])),
            )
            paths.append(target.as_posix())
            r["completed"] += 1
            self.save(r)
        return paths

    def set_triggers(self, r, folder, paths, words):
        try:
            self.comfy.scan_loras(folder)
            for path in paths:
                current = self.comfy.lora_words(path)
                missing = not current
                if missing:
                    self.comfy.save_words(path, words)
                    current = self.comfy.lora_words(path)
                r["trigger_words_read"].append(
                    dict(
                        name=path.rpartition("/")[2],
                        trigger_words=shown_words(current),
                    )
                )
                if not missing and current != words:
                    r["triggers_kept"] += 1
                    continue
                if missing:
                    check(
                        current == words,
                        "LoRA Manager answered success but did not store them.",
                    )
                r["triggers_set"] += 1
                self.save(r)
        except Problem as e:
            lost = " Nothing was sent again." if isinstance(e, Uncertain) else ""
            raise Problem(
                f"The files are copied and verified, but trigger words were set on only "
                f"{r['triggers_set']} of {len(paths)}. {e}{lost}"
            ) from None
        check(
            not r["triggers_kept"],
            f"{r['triggers_kept']} file(s) already had other trigger words, which were "
            "kept. Change them in LoRA Manager if they are wrong.",
        )
