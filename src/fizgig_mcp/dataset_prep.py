"""plan_masks and plan_image_prep: Fizgig's Make masks and Image Prep, previewed and verified.

Upstream facts (Fizgig 56dfb585): POST /api/masks/make {folder, kind | sam, include, exclude,
subject_only, overwrite} and POST /api/prep/run {folder, mode, mp, face, padding, replace,
crops_only, min_face} start the one shared prep job (web/prep_jobs.py) and answer ok: true; GET
/api/prep/status follows it to done or failed. Masks end their log with "Done: N mask(s)
written, K already there kept, P picture(s) with nothing to mask, S skipped." (or "Stopped
after i of n pictures: ..."). Prep without replace moves each original into originals/ (or
originals_2, ...) and writes its output beside it; Detail Crops writes fizgig_detail_crops/ and,
with crops_only, moves the pictures into detail_masters/. Face Crop Only replaces each photo
with its crop, so it is refused here, as is replace.
"""

import os
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .client import Problem
from .dataset_crops import CROPS_DIR, crop_changes, crop_files, crop_text_files
from .datasets import DatasetRef, file_sha, is_mask, snapshot
from .jobs import check
from .review_files import is_link

MaskWord = Annotated[
    str, Field(min_length=1, max_length=40, pattern=r"^[^,\n]*\S[^,\n]*$")
]
MaskWords = Annotated[list[MaskWord], Field(min_length=1, max_length=4)]
MaskKind = Literal["person", "no_clothes", "head", "body_clothes", "body", "clothes"]
PrepMode = Literal[
    "Auto Prep (Face Crops)", "Resize Only", "Face Crop Only", "Detail Crops (Style)"
]
Megapixels = Literal[0.25, 0.37, 0.5, 0.75, 1.0, 1.5, 2.0, 2.4, 3.0, 4.2]
FaceTarget = Literal["Largest Face", "Largest Male Face", "Largest Female Face"]
FACE_MODES = ("Auto Prep (Face Crops)", "Face Crop Only")
DETAIL = "Detail Crops (Style)"
DONE = re.compile(
    r"(?:Done|Stopped after \d+ of \d+ pictures): (\d+) mask\(s\) written"
    r"(?:, (\d+) already there kept)?(?:, (\d+) picture\(s\) with nothing to mask)?"
    r"(?:, (\d+) skipped)?"
)
PRIVATE_LINE = re.compile(r"(?:^|[\s\"'(=])(?:/\S|[A-Za-z]:[/\\]|\\\\\S)")
PREP_DIRS = re.compile(r"^(?:originals(?:_\d+)?|detail_masters)$", re.I)


def refuse_mask_links(folder):
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if is_mask(entry.name) and is_link(Path(entry.path)):
                    raise Problem(
                        "A -masklabel entry is a link. Fizgig would write through it; "
                        "fix it in the folder first."
                    )
    except OSError:
        raise Problem("The dataset folder cannot be read.") from None


def refuse_prep_links(folder):
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if PREP_DIRS.fullmatch(entry.name) and is_link(Path(entry.path)):
                    raise Problem(
                        f"{entry.name} is a link: Fizgig would move original photos "
                        "out of the dataset through it. Fix it in the folder first."
                    )
    except OSError:
        raise Problem("The dataset folder cannot be read.") from None


def mask_counts(log):
    """Counts from the job's last result line, or None. The line itself is never kept."""
    found = list(DONE.finditer(log))
    if not found:
        return None
    m = found[-1]
    made, kept, nothing, skipped = (int(x or 0) for x in m.groups())
    return dict(
        made=made,
        kept=kept,
        nothing_to_mask=nothing,
        skipped=skipped,
        stopped=m.group(0).startswith("Stopped"),
    )


def clean_lines(lines, folder):
    out = []
    for line in (lines or [])[:20]:
        if (
            not isinstance(line, str)
            or str(folder) in line
            or PRIVATE_LINE.search(line)
        ):
            continue
        out.append(line[:500])
    return out


def tree_shas(folder, sizes, depth=3):
    """(SHA-256 counts anywhere within depth levels, top-level {name: sha}) for matching sizes."""
    found = Counter()
    top = {}
    base = len(folder.parts)
    for root, dirs, files in os.walk(folder):
        rel_depth = len(Path(root).parts) - base
        if rel_depth >= depth:
            dirs.clear()
        for name in files:
            p = Path(root) / name
            try:
                if not p.is_symlink() and p.stat().st_size in sizes:
                    digest_hex = file_sha(p)
                    found[digest_hex] += 1
                    if rel_depth == 0:
                        top[name] = digest_hex
            except OSError:
                continue
    return found, top


class DatasetPrep:
    def plan_masks(
        self,
        dataset: DatasetRef,
        kind: MaskKind | None = None,
        sam_include: MaskWords | None = None,
        sam_exclude: MaskWords | None = None,
        subject_only: bool = False,
        overwrite: bool = False,
    ):
        """Preview making masks (-masklabel files beside the pictures) for masked training: a Fizgig kind on the CPU, or SAM 3.1 from words (sam_include, on the GPU, refused while a run is active, paused or queued or anything else in Fizgig or ComfyUI uses the GPU). Masks already there are kept unless overwrite, which backs them up locally first. Returns counts to make, keep and replace; submit the plan_id with run_experiment under the masks grant."""
        check(
            (kind is None) != (sam_include is None),
            "Choose exactly one: a mask kind or SAM words (sam_include).",
        )
        check(not (sam_exclude and not sam_include), "sam_exclude needs sam_include.")
        handle, _ = self.dataset(dataset)
        return self.preview_dataset(
            dict(
                operation="masks",
                dataset=handle,
                kind=kind,
                sam_include=sam_include,
                sam_exclude=sam_exclude or [],
                subject_only=subject_only,
                overwrite=overwrite,
            )
        )

    def draft_masks(self, args, folder, snap):
        refuse_mask_links(folder)
        info = self.api("masks/info", folder=str(folder))
        check(
            info.get("pictures") == len(snap.pictures),
            "Fizgig counts a different picture list than this folder. Check the folder.",
        )
        sam = bool(args["sam_include"])
        if sam:
            check(
                (info.get("sam") or {}).get("path"),
                "SAM 3.1 is not downloaded. Download it in Fizgig first (1.75 GB).",
            )
        else:
            check(
                info.get("available"), "Fizgig lacks its mask model package (litert)."
            )
            check(
                args["kind"] in (info.get("kinds") or {}),
                "Fizgig offers no such mask kind.",
            )
        if args["subject_only"]:
            check(
                info.get("baselines") and info.get("faces"),
                "subject_only needs the Look Filter's 3 baselines and face tools.",
            )
        have = sum(1 for p in snap.pictures if p.mask)
        plan = dict(
            kind=args["kind"],
            sam=sam,
            sam_include=args["sam_include"],
            sam_exclude=args["sam_exclude"],
            subject_only=args["subject_only"],
            overwrite=args["overwrite"],
            gpu=sam,
            pictures=len(snap.pictures),
            would_make=len(snap.pictures) - have,
            would_keep=0 if args["overwrite"] else have,
            would_replace=have if args["overwrite"] else 0,
        )
        if args["overwrite"]:
            plan["backup_mb"] = self.backup_mb(
                folder, [pic.mask for pic in snap.pictures if pic.mask]
            )
        check(
            plan["would_make"] or plan["would_replace"],
            "Every picture has a mask already. Nothing to do; use overwrite to remake them.",
        )
        plan["effects"] = [
            "Writes a -masklabel file beside each picture without one"
            + (
                " and replaces the existing masks after a local backup."
                if args["overwrite"]
                else "; existing masks are kept."
            ),
            "Loads SAM 3.1 on the GPU."
            if sam
            else "Runs Fizgig's mask model on the CPU.",
        ]
        return plan, dict(bound=snap.mask_shas())

    def execute_masks(self, r, p, private, folder):
        before = self.recheck(p, private, folder, gpu=p["sam"])
        refuse_mask_links(folder)
        shas = before.mask_shas()
        if p["overwrite"] and shas:
            self.backup(r, folder, [pic.mask for pic in before.pictures if pic.mask])
        # The backup took time: the same checks again, right before the POST.
        self.recheck(p, private, folder, gpu=p["sam"])
        refuse_mask_links(folder)
        self.send(
            r,
            "masks/make",
            dict(
                folder=str(folder),
                kind=p["kind"] or "",
                sam=p["sam"],
                # The page sends the words as one comma-separated string (app.js);
                # Fizgig splits it with sammask.split_words.
                include=", ".join(p["sam_include"] or []),
                exclude=", ".join(p["sam_exclude"]),
                subject_only=p["subject_only"],
                overwrite=p["overwrite"],
            ),
        )
        state = self.wait_prep(r, folder)
        counts = mask_counts(self.prep_log())
        self.verify_masks(r, p, folder, before, shas, state, counts)

    def verify_masks(self, r, p, folder, before, shas, state, counts):
        after = snapshot(folder, before.ext)
        now = after.mask_shas()
        made = sum(1 for name in now if name not in shas)
        changed = sum(1 for name, sha in shas.items() if now.get(name) != sha)
        r["result"] = dict(
            made=made,
            replaced=changed if p["overwrite"] else 0,
            kept=sum(1 for name, sha in shas.items() if now.get(name) == sha),
            nothing_to_mask=counts["nothing_to_mask"] if counts else None,
            skipped=counts["skipped"] if counts else None,
            backup=bool(r.get("backup", {}).get("files")),
            coverage_after=f"{len(now)}/{len(after.pictures)}",
        )
        if not p["overwrite"] and changed:
            r["masks_modified_unexpectedly"] = changed
            raise Problem(
                f"{changed} existing mask(s) changed although overwrite was off."
            )
        if state != "done":
            r["partial"] = bool(made or changed)
            raise Problem("Fizgig's mask job failed. See its log in Fizgig.")
        # Fizgig's "written" counts new masks and, with overwrite, the ones it replaced.
        # Fizgig counts every mask it writes; with overwrite a remade mask can be
        # byte-identical, so its count lies between the new masks and new plus remade.
        most = made + (len(shas) if p["overwrite"] else 0)
        if counts is None or counts["stopped"] or not made <= counts["made"] <= most:
            r.update(
                state="partial",
                detail="The mask job stopped, or its counts differ from the files.",
            )

    # -- Image Prep

    def plan_image_prep(
        self,
        dataset: DatasetRef,
        mode: PrepMode,
        megapixels: Megapixels = 1.0,
        face: FaceTarget = "Largest Face",
        padding: Annotated[int, Field(ge=0, le=100)] = 20,
        min_face: Annotated[int, Field(ge=64, le=2048)] = 400,
        crops_only: bool = False,
    ):
        """Preview Fizgig's Image Prep on a dataset: resize, face close-ups (Auto Prep) or detail crops. Originals are never replaced: Fizgig moves them into originals/ (and detail_masters/ with crops_only), and every original's bytes are verified afterwards. Face Crop Only is refused because it replaces the photos. Submit the plan_id with run_experiment under the prep grant."""
        check(
            mode != "Face Crop Only",
            "Face Crop Only replaces each photo with its crop, so it is refused here. "
            "Use Auto Prep (Face Crops), which keeps the photos.",
        )
        check(
            not crops_only or mode == "Detail Crops (Style)",
            "crops_only applies to Detail Crops only.",
        )
        handle, _ = self.dataset(dataset)
        return self.preview_dataset(
            dict(
                operation="prep",
                dataset=handle,
                mode=mode,
                megapixels=megapixels,
                face=face,
                padding=padding,
                min_face=min_face,
                crops_only=crops_only,
            )
        )

    def draft_prep(self, args, folder, snap):
        check(snap.pictures, "The dataset has no pictures.")
        refuse_prep_links(folder)
        if args["mode"] in FACE_MODES:
            check(
                self.api("prep/options").get("face_tools"),
                "Face detection is not installed in Fizgig.",
            )
        s = self.api(
            "prep/summary",
            folder=str(folder),
            mode=args["mode"],
            mp=f"{args['megapixels']:g}",
            replace="0",
            crops_only="1" if args["crops_only"] else "",
            min_face=str(args["min_face"]),
        )
        plan = {
            k: args[k]
            for k in ("mode", "megapixels", "face", "padding", "min_face", "crops_only")
        }
        plan.update(
            gpu=False,
            pictures=len(snap.pictures),
            fizgig_count=s.get("count"),
            warn=bool(s.get("warn")),
            summary=clean_lines(s.get("lines"), folder),
            effects=prep_effects(args),
        )
        if args["mode"] == DETAIL:
            texts = crop_text_files(folder)
            plan.update(
                detail_crop_files=len(crop_files(folder)),
                detail_crop_backup_files=len(texts),
                backup_mb=self.backup_mb(folder, texts),
            )
            plan["effects"].append(
                f"Fizgig deletes a crop's caption when its crop moves (the picture or its mask "
                f"changed), removes the crops of pictures that left the folder or are smaller "
                f"than the size, and copies captions between sizes. The "
                f"{len(texts)} caption and manifest file(s) in {CROPS_DIR}/ "
                f"({plan['backup_mb']} MB) are backed up locally first; crop pictures and "
                f"mask crops are not, as Detail Crops cuts them again. Removed files and "
                f"changed crop captions are reported."
            )
        return plan, {}

    def execute_prep(self, r, p, private, folder):
        before = self.recheck(p, private, folder)
        refuse_prep_links(folder)
        originals = {
            pic.name: (file_sha(folder / pic.name), pic.stamp[0])
            for pic in before.pictures
        }
        check(
            all(sha for sha, _ in originals.values()),
            "An original picture cannot be read. Nothing was written.",
        )
        detail = p["mode"] == DETAIL
        crops = crop_files(folder) if detail else []
        texts = crop_text_files(folder) if detail else []
        shas = self.backup(r, folder, texts) if texts else {}
        # Hashing and backup took time: recheck right before the POST.
        self.recheck(p, private, folder)
        refuse_prep_links(folder)
        if (
            detail
        ):  # the snapshot leaves the crops folder out; crop_files refuses its links
            check(
                crop_files(folder) == crops
                and all(file_sha(folder / n) == sha for n, sha in shas.items()),
                "The detail crops changed during the backup. Nothing was written.",
            )
        self.send(
            r,
            "prep/run",
            dict(
                folder=str(folder),
                mode=p["mode"],
                mp=p["megapixels"],
                face=p["face"],
                padding=p["padding"],
                replace=False,
                crops_only=p["crops_only"],
                min_face=p["min_face"],
            ),
        )
        state = self.wait_prep(r, folder)
        after = snapshot(folder, before.ext)
        found, top_shas = tree_shas(folder, {size for _, size in originals.values()})
        wanted = Counter(sha for sha, _ in originals.values())
        # Each original needs its own surviving copy: identical originals count twice.
        lost = (
            sum(max(0, n - found[sha]) for sha, n in wanted.items() if sha)
            + wanted[None]
        )
        in_place = sum(
            1
            for pic in after.pictures
            if pic.name in originals
            and top_shas.get(pic.name) == originals[pic.name][0]
        )
        r["result"] = dict(
            pictures_before=len(before.pictures),
            pictures_after=len(after.pictures),
            originals_verified=len(originals) - lost,
            originals_moved=len(originals) - lost - in_place,
            crop_folder=(folder / CROPS_DIR).is_dir(),
            new_files=len(
                {x.name for x in after.pictures} - {x.name for x in before.pictures}
            ),
        )
        if detail:
            r["result"]["crop_files_removed"] = sum(
                1 for rel in crops if not os.path.lexists(folder / rel)
            )
            self.verify_detail_captions(r, folder, texts, shas)
        if lost:
            r["originals_changed"] = lost
            raise Problem(f"{lost} original picture(s) were not found unchanged.")
        if state != "done":
            r["partial"] = bool(r["result"]["new_files"])
            raise Problem("Fizgig's prep job failed. See its log in Fizgig.")
        problems = []
        if removed := r["result"].get("crop_files_removed"):
            problems.append(
                f"Fizgig removed {removed} file(s) under {CROPS_DIR}/. Removed captions "
                "and manifests are in the local backup; Detail Crops can regenerate the "
                "crop pictures and mask crops."
            )
        if other := r["result"].get("crop_captions_other"):
            problems.append(
                f"{other} detail-crop caption(s) changed outside a copy between sizes. "
                "The earlier versions are in the local backup."
            )
        if problems:
            r.update(state="partial", detail=" ".join(problems))

    def verify_detail_captions(self, r, folder, texts, shas):
        """share_captions' copies (mirrored) and any other crop caption change."""
        before = {
            rel: shas.get(rel) for rel in texts if rel.casefold().endswith(".txt")
        }
        counts = crop_changes(folder, ".txt", before, set())
        r["result"].update(
            crop_captions_mirrored=counts["mirrored"],
            crop_captions_other=counts["other"],
        )
        if counts["mirrored"]:
            r["note"] = (
                f"Fizgig mirrored {counts['mirrored']} detail-crop caption(s) from the "
                "largest size to the other sizes; the earlier versions are in the local backup."
            )


def prep_effects(args):
    if args["mode"] != DETAIL:
        where = "Fizgig moves each original into originals/ (never deletes it)"
    elif args["crops_only"]:
        where = "Fizgig moves the pictures into detail_masters/ (never deletes them)"
    else:
        where = "the pictures stay where they are"
    return [
        f"Writes new pictures into the dataset; {where}. Each original's SHA-256 is "
        "checked afterwards.",
        "Uses face detection on the CPU."
        if args["mode"] in FACE_MODES
        else "CPU only.",
    ]
