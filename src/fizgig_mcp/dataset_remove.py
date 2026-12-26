"""plan_picture_removal and plan_picture_restore: out of the training set and back.

Upstream facts (Fizgig 56dfb585, web/server.py remove_from_dataset and restore_to_dataset): POST
/api/captions/remove {folder, name, ext} moves one picture, <stem><ext>, <stem>.txt and the first
<stem>-masklabel.* into <folder>/removed/, gives a taken name a number ("a (2).png") and answers
{moved: [[original, name in removed]]}. POST /api/captions/restore {folder, moved} moves those
back and answers {restored: [original, ...]}: a file whose old name is taken, or that is gone, is
left out without an error. Nothing is deleted and neither answers ok: true. Two pictures with one
stem share their caption and mask, which would leave with the first, so they are refused.

The moved pairs hold file names, so they stay in the local store under a dsr- key.
"""

import os
from pathlib import Path
from typing import Annotated

from pydantic import Field

from .client import Problem, Uncertain
from .dataset_crops import CROPS_DIR
from .dataset_screen import ExperimentHandle
from .datasets import (
    MASK_EXTS,
    MASK_SUFFIX,
    CaptionExt,
    DatasetRef,
    ImageId,
    chosen_pictures,
    file_sha,
)
from .jobs import check
from .review_files import is_link

REMOVED_DIR = "removed"  # web/server.py REMOVED_DIR
Images = Annotated[list[ImageId], Field(min_length=1, max_length=50)]


def check_removed_dir(folder):
    dest = folder / REMOVED_DIR
    check(
        not is_link(dest) and (dest.is_dir() or not os.path.lexists(dest)),
        "removed is a link or not a folder: Fizgig would move the pictures out of the "
        "dataset through it. Fix it in the folder first.",
    )


def companions(folder, picture, ext):
    """The file names Fizgig moves with a picture, itself first.

    Refused when a link is among them, or when a mask would stay behind: Fizgig takes one
    mask, matched by the exact stem. Refused too when ext and .txt name one file on this disk:
    Fizgig lists it twice and fails at the second move, with the mask left behind."""
    stem = Path(picture.name).stem
    own, plain = folder / (stem + ext), folder / (stem + ".txt")
    check(
        ext == ".txt"
        or ext.casefold() != ".txt"
        or not (own.exists() and plain.exists() and os.path.samefile(own, plain)),
        "This disk ignores case, so Fizgig would move one caption twice and fail midway. "
        "Use caption_ext .txt.",
    )
    names = [stem + e for e in dict.fromkeys((ext, ".txt"))]
    masks = [stem + MASK_SUFFIX + e for e in MASK_EXTS]
    present = [n for n in names + masks if os.path.lexists(folder / n)]
    check(
        all((folder / n).is_file() and not (folder / n).is_symlink() for n in present)
        and sum(1 for n in present if n in masks) <= 1
        and (picture.mask is None or picture.mask in present),
        "A picture's caption or mask is a link, or it has a mask that Fizgig would leave "
        "behind (a second one, or one named in another case). Fix it in the folder first.",
    )
    return [picture.name, *present]


def file_shas(folder, names):
    shas = {n: file_sha(folder / n) for n in names}
    check(None not in shas.values(), "A file cannot be read. It was not moved.")
    return shas


class DatasetRemove:
    def plan_picture_removal(
        self, dataset: DatasetRef, images: Images, caption_ext: CaptionExt = ".txt"
    ):
        """Preview taking up to 50 pictures (img- ids) out of a dataset: Fizgig moves each with its caption and mask into the folder's removed/. Nothing is deleted; plan_picture_restore undoes it. Refused for pictures that share a file name with another picture, clip or song. Execution moves one picture at a time, checks each file by SHA-256 and stops at the first problem. Submit the plan_id with run_experiment under the remove grant."""
        check(len(set(images)) == len(images), "List each picture once.")
        handle, _ = self.dataset(dataset)
        return self.preview_dataset(
            dict(
                operation="picture_removal",
                dataset=handle,
                images=images,
                caption_ext=caption_ext,
            )
        )

    def draft_picture_removal(self, args, folder, snap):
        check_removed_dir(folder)
        ext = args["caption_ext"]
        pictures = chosen_pictures(snap, args["images"])
        items = [
            dict(image=p.id, name=p.name, files=companions(folder, p, ext))
            for p in pictures
        ]
        files = sum(len(i["files"]) for i in items)
        effects = [
            f"Moves {len(items)} picture(s) with their captions and masks ({files} files) "
            f"into {REMOVED_DIR}/ inside the dataset, one at a time. Nothing is deleted; "
            "plan_picture_restore moves them back."
        ]
        if (folder / CROPS_DIR).exists():
            effects.append(
                f"Their detail crops under {CROPS_DIR}/ stay until Image Prep's Detail "
                "Crops runs again."
            )
        plan = dict(
            images=args["images"],
            caption_ext=ext,
            moves=len(items),
            files=files,
            pictures_left=len(snap.pictures) - len(items),
            destination=REMOVED_DIR,
            gpu=False,
            effects=effects,
        )
        return plan, dict(items=items, bound=items)

    def execute_picture_removal(self, r, p, private, folder):
        self.recheck(p, private, folder)
        items = private["items"]
        shas = [file_shas(folder, i["files"]) for i in items]
        key = "dsr-" + r["experiment_id"]
        moved = dict(dataset=p["dataset"], caption_ext=p["caption_ext"], items=[])
        ids = [i["image"] for i in items]
        r.update(done=[], remaining=ids)
        r["result"] = dict(removed=0, files_moved=0, verified=0)
        for n, (item, before) in enumerate(zip(items, shas, strict=True)):
            r["partial"] = n > 0
            if n:
                self.still_allowed(p, private, folder)
            check_removed_dir(folder)
            check(
                file_shas(folder, item["files"]) == before,
                "A picture, caption or mask changed during the plan. It and the rest "
                "were not moved.",
            )
            self.remove_one(r, p, folder, item, before, moved, key)
            r.update(done=ids[: n + 1], remaining=ids[n + 1 :])
            self.save(r)
        r["partial"] = False

    def remove_one(self, r, p, folder, item, before, moved, key):
        dest = folder / REMOVED_DIR
        earlier = set(os.listdir(dest)) if dest.is_dir() else set()
        body = dict(folder=str(folder), name=item["name"], ext=p["caption_ext"])
        try:
            reply = self.send(r, "captions/remove", body)
        except Uncertain:
            r["partial"] = False  # the outcome is unknown, whatever moved before it
            r["after_lost_reply"] = dict(
                image=item["image"],
                still_in_dataset=os.path.lexists(folder / item["name"]),
            )
            raise Uncertain(
                "A move was sent but its reply was lost. Not retried; the rest were not "
                f"sent. Look for that picture in {REMOVED_DIR}/; the ones in done can be "
                "restored."
            ) from None
        pairs = reply["moved"]
        # Kept before any check: these names are the only way back.
        moved["items"].append(
            dict(
                image=item["image"],
                pairs=pairs,
                shas={there: before.get(orig) for orig, there in pairs},
            )
        )
        self.store.put(key, moved)
        verified = sum(
            1
            for orig, there in pairs
            if orig in before
            and there not in earlier
            and not os.path.lexists(folder / orig)
            and file_sha(dest / there) == before[orig]
        )
        result = r["result"]
        result["removed"] += 1
        result["files_moved"] += len(pairs)
        result["verified"] += verified
        if sorted(o for o, _ in pairs) != sorted(before) or verified != len(before):
            r["partial"] = True
            raise Problem(
                "A picture, caption or mask was not moved intact. The rest were not "
                f"sent. Check {REMOVED_DIR}/ in the dataset."
            )
        # Every move adds one entry, unless it replaced a file, which on a case-insensitive
        # disk may have had its name in another case.
        if len(os.listdir(dest)) < len(earlier) + len(pairs):
            r["partial"] = True
            raise Problem(
                f"A file already in {REMOVED_DIR}/ was replaced or removed during the move. "
                f"The rest were not sent. Check {REMOVED_DIR}/ in the dataset."
            )

    # -- restore

    def plan_picture_restore(
        self, removal_experiment: ExperimentHandle, images: Images | None = None
    ):
        """Preview moving pictures removed by plan_picture_removal back into the dataset with their captions and masks: all still in removed/, or the img- ids in images. Refused when an old name is taken in the dataset. Afterwards Fizgig's list and each file's SHA-256 are compared with the request, because Fizgig skips a file silently. Submit the plan_id with run_experiment under the remove grant."""
        check(not images or len(set(images)) == len(images), "List each picture once.")
        moved = self.removal(removal_experiment)
        return self.preview_dataset(
            dict(
                operation="picture_restore",
                dataset=moved["dataset"],
                removal_experiment=removal_experiment,
                images=images,
                caption_ext=moved["caption_ext"],
            )
        )

    def removal(self, experiment):
        record = self.get_experiment(experiment)
        check(
            record["plan"]["operation"] == "picture_removal"
            and record["state"] not in ("submitted", "running"),
            "Choose a finished picture removal.",
        )
        moved = self.store.get("dsr", "dsr-" + experiment, True)
        check(
            moved,
            "No move of that experiment is recorded, but its result is unknown, so a picture "
            f"may have moved. Look in {REMOVED_DIR}/ and move it back by hand."
            if record["state"] == "unknown"
            else "Nothing was moved by that experiment.",
        )
        return moved

    def draft_picture_restore(self, args, folder, snap):
        check_removed_dir(folder)
        source = folder / REMOVED_DIR
        items = self.removal(args["removal_experiment"])["items"]
        # Restored already, or changed or taken away by someone since.
        available = [
            i
            for i in items
            if all(sha and file_sha(source / n) == sha for n, sha in i["shas"].items())
        ]
        if args["images"]:
            wanted = set(args["images"])
            check(
                wanted <= {i["image"] for i in available},
                "A chosen picture cannot be restored: it is not part of that removal, is "
                f"back already, or changed in {REMOVED_DIR}/.",
            )
            available = [i for i in available if i["image"] in wanted]
        check(available, "Nothing of that removal is left unchanged to restore.")
        taken = [
            i["image"]
            for i in available
            if any(os.path.lexists(folder / orig) for orig, _ in i["pairs"])
        ]
        check(
            not taken,
            f"The old name of {len(taken)} picture(s), or of a caption or mask, is taken "
            f"in the dataset ({', '.join(taken[:5])}), and Fizgig would skip it. Move that "
            "file, or leave the picture out with images.",
        )
        pairs = [pair for i in available for pair in i["pairs"]]
        shas = {orig: i["shas"][there] for i in available for orig, there in i["pairs"]}
        check(len(shas) == len(pairs), "Two files share one old name. Choose fewer.")
        plan = dict(
            removal_experiment=args["removal_experiment"],
            images=[i["image"] for i in available],
            caption_ext=args["caption_ext"],
            pictures=len(available),
            files=len(pairs),
            not_available=0 if args["images"] else len(items) - len(available),
            gpu=False,
            effects=[
                f"Moves {len(pairs)} file(s) from {REMOVED_DIR}/ back to their old names. "
                "No file is overwritten."
            ],
        )
        return plan, dict(pairs=pairs, shas=shas, bound=[pairs, shas])

    def execute_picture_restore(self, r, p, private, folder):
        self.recheck(p, private, folder)
        check_removed_dir(folder)
        pairs, shas = private["pairs"], private["shas"]

        def back():
            return sum(1 for orig in shas if file_sha(folder / orig) == shas[orig])

        check(
            all(file_sha(folder / REMOVED_DIR / t) == shas[o] for o, t in pairs)
            and not any(os.path.lexists(folder / o) for o in shas),
            "The files changed since the preview. Nothing was moved; preview again.",
        )
        try:
            reply = self.send(
                r, "captions/restore", dict(folder=str(folder), moved=pairs)
            )
        except Uncertain:
            r["after_lost_reply"] = dict(back=back())
            raise
        restored = set(reply["restored"])
        verified = back()
        r["result"] = dict(
            requested=len(pairs),
            restored=len(restored & set(shas)),
            verified=verified,
        )
        if restored != set(shas) or verified != len(pairs):
            r["partial"] = verified > 0
            left = len(pairs) - verified
            raise Problem(
                f"{left} file(s) were not restored intact. Fizgig skips a file whose old "
                f"name is taken; it stays in {REMOVED_DIR}/."
            )
