"""plan_caption_edit: find/replace, add text, or set captions, with a verified after-state.

Upstream facts (Fizgig 56dfb585, web/captions.py): POST /api/captions/replace {folder, find,
replace, apply, ext} and /api/captions/add {folder, start, end, trigger, apply, ext, each_line}
return {changes: [{name, old[:300], new[:300]}], applied}; apply false is a dry run. Both read a
caption with read_text (UTF-16 with BOM, else UTF-8 with any BOM dropped, else cp1252), skip
*.lyrics.txt, cover the folder's top-level captions and its largest detail crops' (named "x.txt
(detail crop)") and write UTF-8 without newline translation. POST /api/captions/save {folder,
name, text, ext} writes <stem><ext> as given and, when a run trains on that folder, queues the
edit into the run, so any active run on the folder refuses this tool. The functions below repeat
upstream's text rules so that each planned file's after-SHA is known before the write; Fizgig's
own dry run must agree with them or nothing is planned.

read_text and added are adapted from Fizgig's web/captions.py, Copyright 2026 Peter Neill, Apache
License 2.0, and changed to work on bytes and text. See THIRD_PARTY_NOTICES.md.
"""

import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .caption_files import read_bounded
from .client import Problem, Uncertain
from .dataset_crops import CROPS_DIR, crop_changes, crop_files
from .dataset_writes import check_folder, folder_id
from .datasets import CaptionExt, DatasetRef, ImageId, file_sha, image_id
from .jobs import check
from .review_files import is_link

CaptionText = Annotated[str, Field(max_length=2048)]
Phrase = Annotated[str, Field(min_length=1, max_length=300)]
SHOWN = 300  # upstream truncates old and new in a change list
ROUTES = {"replace": "captions/replace", "add": "captions/add"}


def read_text(raw):
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def replaced(old, find, replace):
    pat = re.compile(re.escape(find), re.IGNORECASE)
    return pat.sub(lambda _m: replace, old) if pat.search(old) else None


def added(old, start, end, trigger, each_line):
    start, end, trigger = (
        str(x or "").strip().strip(",").strip() for x in (start, end, trigger)
    )

    def has(cap, t):
        return re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", cap, re.IGNORECASE)

    def one(new):
        if start and not has(new, start):
            m = (
                re.match(
                    r"\s*" + re.escape(trigger) + r"(?!\w)\s*,?\s*", new, re.IGNORECASE
                )
                if trigger
                else None
            )
            if m:
                rest = new[m.end() :]
                new = (
                    new[: m.end()].rstrip(" ,")
                    + ", "
                    + start
                    + (", " + rest if rest else "")
                )
            else:
                new = start + (", " + new if new else "")
        if end and not has(new, end):
            new = (new.rstrip(" .,") + ", " if new else "") + end
        return new

    lines = [ln.strip() for ln in old.splitlines() if ln.strip()]
    multi = each_line and len(lines) > 1
    new = "\n".join(one(ln) for ln in lines) if multi else one(old.strip())
    return None if new == ("\n".join(lines) if multi else old.strip()) else new


def has_trigger(text, trigger):
    return bool(
        trigger
        and re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", text, re.IGNORECASE)
    )


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha_bytes(raw):
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def written(text):
    """The bytes captions/save writes: UTF-8 in text mode, newlines the platform's."""
    return text.replace("\n", os.linesep).encode("utf-8")


def caption_files(folder, ext):
    """The caption files, their extension in any case: a disk that ignores case lets Fizgig
    write over those too. A link matching the extension is refused, because Fizgig writes through it."""
    found = []
    for p in folder.iterdir():
        if not p.name.casefold().endswith(ext.casefold()) or p.name.lower().endswith(
            ".lyrics.txt"
        ):
            continue
        check(
            not is_link(p),
            "A caption is a link, not a regular file or over 64 KiB. Fix it in the folder first.",
        )
        if p.is_file():
            found.append(p)
    return sorted(found)


def found_by_fizgig(path, ext):
    """Whether its replace and add read this file: glob.glob ignores case on Windows only."""
    return os.path.normcase(path.name).endswith(os.path.normcase(ext))


def caption_shas(folder, ext):
    """Every caption-extension file Fizgig could write, by name and SHA."""
    return sorted([p.name, file_sha(p)] for p in caption_files(folder, ext))


def crop_shas(folder, ext):
    """Every detail-crop caption, by relative path and SHA."""
    return [[rel, file_sha(folder / rel)] for rel in crop_files(folder, ext)]


def caption_bytes(path):
    """A caption's bytes, None when there is none. A link, a non-regular file or an
    oversized one is refused: Fizgig would write through it."""
    status, raw = read_bounded(path)
    if status == "missing" and not os.path.lexists(path):
        return None
    check(
        status == "ok",
        "A caption is a link, not a regular file or over 64 KiB. Fix it in the folder first.",
    )
    return raw


def put_back(source, path, sha, identity, unchanged):
    """Give a caption its backup's exact bytes, replacing the file in one step.

    It keeps the current file's permissions, or gets the backup's when there is none.
    unchanged() raises when the folder or the caption changed; it runs last. A folder that no
    longer has this identity is not cleaned up either: the files there are someone else's."""
    raw = caption_bytes(source)
    check(sha_bytes(raw) == sha, "The local backup of a caption is missing or damaged.")
    temp = None
    try:
        # Named so that nothing takes it for a caption.
        fd, temp = tempfile.mkstemp(".fizgig-mcp", ".", path.parent)
        with open(fd, "wb") as f:
            f.write(raw)
            model = path if os.path.lexists(path) else source
            mode = stat.S_IMODE(os.lstat(model).st_mode)
            os.chmod(fd if os.chmod in os.supports_fd else temp, mode)
        unchanged()
        os.replace(temp, path)
        temp = None
    except OSError:
        raise Problem("A caption's earlier file could not be put back.") from None
    finally:
        if temp and folder_id(path.parent) == identity:
            try:
                os.chmod(temp, 0o600)
            except OSError:
                pass
            try:
                Path(temp).unlink(missing_ok=True)
            except OSError:
                pass


def add_note(r, text):
    r["note"] = f"{r['note']} {text}" if r.get("note") else text


class DatasetCaptions:
    def plan_caption_edit(
        self,
        dataset: DatasetRef,
        operation: Literal["replace", "add", "set"],
        find: Phrase | None = None,
        replace: Annotated[str, Field(max_length=300)] | None = None,
        start: Phrase | None = None,
        end: Phrase | None = None,
        each_line: bool = False,
        images: Annotated[list[ImageId], Field(min_length=1, max_length=20)]
        | None = None,
        texts: Annotated[list[CaptionText], Field(min_length=1, max_length=20)]
        | None = None,
        allow_trigger_removal: bool = False,
        include_text: bool = False,
        caption_ext: CaptionExt = ".txt",
    ):
        """Preview caption edits: replace (case-insensitive find/replace across the folder, Fizgig's own dry run), add (start and/or end text, after the trigger word) or set (images: img- ids with texts, up to 20). Shows counts, img- ids and SHA-256 prefixes; caption text only with include_text. Refused while any run is starting, training or paused on the folder or an AI caption job is busy; removing the trigger word needs allow_trigger_removal. Execution backs the captions up locally, then verifies every file's SHA. Submit the plan_id with run_experiment under the captions grant."""
        inputs = dict(
            find=find, replace=replace, start=start, end=end, images=images, texts=texts
        )
        allowed = dict(
            replace={"find", "replace"}, add={"start", "end"}, set={"images", "texts"}
        )[operation]
        check(
            {k for k, v in inputs.items() if v is not None} <= allowed,
            "Give only the inputs of this operation.",
        )
        needed = allowed if operation != "add" else set()
        check(
            all(inputs[k] is not None for k in needed)
            and (operation != "add" or start or end),
            "Give the inputs this operation needs.",
        )
        if operation == "set":
            check(len(images) == len(texts), "Give one text per image.")
            check(len(set(images)) == len(images), "List each image once.")
        handle, _ = self.dataset(dataset)
        args = dict(
            operation="captions",
            dataset=handle,
            edit=operation,
            find=find,
            replace=replace,
            start=start,
            end=end,
            each_line=each_line,
            images=images,
            texts=texts,
            allow_trigger_removal=allow_trigger_removal,
            caption_ext=caption_ext,
        )
        return self.preview_dataset(args, text=include_text)

    def draft_captions(self, args, folder, snap):
        trigger = self.api("trigger", folder=str(folder)).get("word") or ""
        edit = args["edit"]
        if edit == "set":
            changes, crop_names, body = self.set_changes(args, folder, snap), [], None
        else:
            changes, crop_names, body = self.bulk_changes(args, folder, snap, trigger)
        crops = len(crop_names)
        check(changes, "This edit would change nothing.")
        removed = sum(
            1
            for c in changes
            if has_trigger(c["before"], trigger)
            and not has_trigger(c["after"], trigger)
        )
        check(
            not removed or args["allow_trigger_removal"],
            f"This edit removes the trigger word from {removed} caption(s). Set "
            "allow_trigger_removal to plan it anyway.",
        )
        planned = {c["file"] for c in changes}
        every = caption_shas(folder, args["caption_ext"])
        untouched = {name: sha for name, sha in every if name not in planned}
        crop_captions = crop_shas(folder, args["caption_ext"]) if edit != "set" else []
        mirror = bool(crop_captions)
        plan = dict(
            edit=edit,
            caption_ext=args["caption_ext"],
            changes=len(changes),
            images=[
                dict(
                    image=c["image"],
                    before_sha256=c["before_sha"][:12] if c["before_sha"] else None,
                    after_sha256=c["after_sha"][:12],
                )
                for c in changes[:200]
            ],
            detail_crop_changes=crops,
            trigger_removed=removed,
            backup_mb=self.backup_mb(
                folder, sorted(planned) + [rel for rel, _ in crop_captions]
            ),
            gpu=False,
            effects=[
                f"Rewrites {len(changes)} caption file(s) after a local backup"
                + (
                    f"; Fizgig also rewrites {crops} detail-crop caption(s)."
                    if crops
                    else "."
                )
            ],
        )
        if mirror:
            plan["effects"].append(
                f"Fizgig then copies each detail crop's caption from its largest size over "
                f"the other sizes, which can overwrite a caption edited at a smaller size. "
                f"Every caption under {CROPS_DIR}/ is backed up locally first, and each "
                "change there is reported."
            )
        texts = [
            dict(image=c["image"], before=c["before"], after=c["after"])
            for c in changes
        ]
        private = dict(
            changes=[
                {
                    k: c[k]
                    for k in (
                        "image",
                        "file",
                        "picture",
                        "before_sha",
                        "after",
                        "after_sha",
                    )
                }
                for c in changes
            ],
            untouched=untouched,
            body=body,
            crop_changes=crop_names,
            crops=crop_captions,
            texts=texts,
            # Fizgig rewrites every caption-extension file that matches, so all are bound.
            bound=[
                [[c["file"], c["before_sha"]] for c in changes],
                every,
                crop_captions,
            ],
        )
        return plan, private

    def set_changes(self, args, folder, snap):
        by_id = snap.by_id
        check(
            all(i in by_id for i in args["images"]), "An image is not in this dataset."
        )
        paths = [snap.caption_path(by_id[i]) for i in args["images"]]
        check(
            len({path.name.casefold() for path in paths}) == len(paths),
            "Two pictures share the same caption file (one stem, two extensions), or would "
            "on a disk that ignores case. Set one of them only.",
        )
        changes = []
        for image, text in zip(args["images"], args["texts"], strict=True):
            check(image in by_id, "An image is not in this dataset.")
            pic = by_id[image]
            path = snap.caption_path(pic)
            raw = caption_bytes(path)
            before = read_text(raw) if raw is not None else ""
            if raw is not None and raw == written(text):
                continue
            changes.append(
                dict(
                    image=image,
                    file=path.name,
                    picture=pic.name,
                    before=before,
                    before_sha=hashlib.sha256(raw).hexdigest()
                    if raw is not None
                    else None,
                    after=text,
                    after_sha=sha_bytes(written(text)),
                )
            )
        return changes

    def bulk_changes(self, args, folder, snap, trigger):
        """Local changes for replace or add, checked against Fizgig's own dry run."""
        ext = args["caption_ext"]
        if args["edit"] == "replace":
            body = dict(find=args["find"], replace=args["replace"])
        else:
            body = dict(
                start=args["start"],
                end=args["end"],
                trigger=trigger,
                each_line=args["each_line"],
            )
        body.update(folder=str(folder), ext=ext)
        dry = self.api(ROUTES[args["edit"]], dict(body, apply=False))
        by_caption = {pic.caption: pic.name for pic in snap.pictures if pic.caption}
        pictures = {Path(pic.name).stem: pic.name for pic in snap.pictures}
        changes = []
        for path in caption_files(folder, ext):
            if not found_by_fizgig(path, ext):
                continue
            raw = caption_bytes(path)
            check(raw is not None, "A caption file cannot be read.")
            old = read_text(raw)
            if args["edit"] == "replace":
                new = replaced(old, args["find"], args["replace"])
            else:
                new = added(old, args["start"], args["end"], trigger, args["each_line"])
            if new is None:
                continue
            picture = by_caption.get(
                path.name, pictures.get(path.name[: -len(ext)], path.name)
            )
            changes.append(
                dict(
                    image=image_id(picture),
                    file=path.name,
                    picture=picture,
                    before=old,
                    before_sha=hashlib.sha256(raw).hexdigest(),
                    after=new,
                    after_sha=sha_text(new),
                )
            )
        upstream = [c for c in dry.get("changes") or [] if isinstance(c, dict)]
        top, names = {}, []
        suffix = " (detail crop)"
        for c in upstream:
            cname = c.get("name")
            if isinstance(cname, str) and cname.endswith(suffix):
                names.append(cname[: -len(suffix)])
            elif isinstance(cname, str) and cname.endswith("(detail crop)"):
                names.append(cname[: -len("(detail crop)")].rstrip())
            else:
                top[cname] = c.get("new")
        check(
            dry.get("applied") is False
            and top == {c["file"]: c["after"][:SHOWN] for c in changes},
            "Fizgig's dry run and the local preview disagree. Nothing was planned.",
        )
        return changes, names, body

    def unchanged_captions(self, p, private, folder):
        """recheck, and every caption file and planned crop caption as in the preview."""
        self.recheck(p, private, folder)
        for c in private["changes"]:
            check(
                sha_bytes(caption_bytes(folder / c["file"])) == c["before_sha"],
                "A caption changed since the preview. Nothing was written; preview again.",
            )
        planned = {c["file"]: c["before_sha"] for c in private["changes"]}
        ext = p["caption_ext"]
        check(
            dict(caption_shas(folder, ext))
            == {**private["untouched"], **{n: s for n, s in planned.items() if s}}
            and (p["edit"] not in ROUTES or crop_shas(folder, ext) == private["crops"]),
            "A caption file appeared or changed since the preview. Nothing was written; "
            "preview again.",
        )

    def execute_captions(self, r, p, private, folder):
        self.unchanged_captions(p, private, folder)
        planned = {c["file"]: c["before_sha"] for c in private["changes"]}
        crops = [rel for rel, _ in private.get("crops", [])]
        shas = self.backup(r, folder, list(planned) + crops)
        if p["edit"] not in ROUTES:  # set, and restore from a recaption's backup
            self.still_allowed(p, private, folder)
            self.save_each(r, p, private, folder)
            self.verify_captions(r, p, private, folder)
            return
        # The backup took time: the same checks again, right before the POST.
        self.unchanged_captions(p, private, folder)
        check(
            shas == {**planned, **dict(private["crops"])},
            "A caption changed since the preview. Nothing was written; preview again.",
        )
        before = {c: shas.get(c) for c in crops}
        try:
            self.apply_bulk(r, p, private, folder)
            self.verify_captions(r, p, private, folder)
        except Exception:
            # The crop check must not replace the error in flight; its own problem
            # becomes a note.
            if crops:
                try:
                    self.verify_crops(r, p, private, folder, before)
                except Problem as e:
                    add_note(r, f"The detail-crop captions could not be checked: {e}")
            raise
        if crops:
            self.verify_crops(r, p, private, folder, before)

    def verify_crops(self, r, p, private, folder, before):
        counts = crop_changes(
            folder, p["caption_ext"], before, set(private.get("crop_changes", []))
        )
        r.setdefault("result", {}).update(
            crop_captions_planned=counts["planned"],
            crop_captions_mirrored=counts["mirrored"],
            crop_captions_other=counts["other"],
        )
        if counts["mirrored"]:
            add_note(
                r,
                f"Fizgig mirrored {counts['mirrored']} detail-crop caption(s) from the "
                "largest size to the other sizes; the earlier versions are in the local backup.",
            )
        if counts["other"]:
            r.update(
                state="partial",
                detail=f"{counts['other']} detail-crop caption(s) changed outside the plan. "
                "Restore from the local backup if needed.",
            )

    def apply_bulk(self, r, p, private, folder):
        self.send(r, ROUTES[p["edit"]], dict(private["body"], apply=True))

    def save_each(self, r, p, private, folder):
        """One write per image, in order; stops at the first failure, never retries.

        A caption is saved by Fizgig, except one it could only save in another encoding:
        that file comes back from the recaption's backup."""
        done = r.setdefault("done", [])
        ids = [c["image"] for c in private["changes"]]
        for c in private["changes"]:
            path = folder / c["file"]

            def unchanged(path=path, c=c):
                check_folder(private, folder)
                check(
                    sha_bytes(caption_bytes(path)) == c["before_sha"],
                    "A caption changed during the plan. It and the rest were not written.",
                )

            try:
                if done:
                    self.still_allowed(p, private, folder)
                unchanged()
                if c.get("direct"):
                    backup = self.store.root / "backups" / p["recaption_experiment"]
                    put_back(
                        backup / c["file"],
                        path,
                        c["after_sha"],
                        private["folder_id"],
                        unchanged,
                    )
            except Problem:
                self.stopped(r, private, folder, ids)
                raise
            if c.get("direct"):
                r["write"] = "acknowledged"
                done.append(c["image"])
                self.save(r)
                continue
            body = dict(
                folder=str(folder),
                name=c["picture"],
                text=c["after"],
                ext=p["caption_ext"],
            )
            try:
                self.send(r, "captions/save", body)
            except Problem as e:
                self.stopped(r, private, folder, ids)
                lost = isinstance(e, Uncertain)
                if lost:
                    r["after_lost_reply"] = dict(
                        image=c["image"], as_planned=file_sha(path) == c["after_sha"]
                    )
                raise (Uncertain if lost else Problem)(
                    f"Caption {len(done) + 1} of {len(ids)} was "
                    + ("sent but its reply was lost" if lost else "refused by Fizgig")
                    + ". Not retried; the rest were not sent."
                ) from None
            done.append(c["image"])
            self.save(r)

    def stopped(self, r, private, folder, ids):
        """What a set of saves that stopped early did: the acknowledged ones are checked."""
        done = r["done"]
        r.update(remaining=ids[len(done) :], partial=bool(done))
        self.count_captions(r, private, folder, private["changes"][: len(done)])

    def count_captions(self, r, private, folder, changes):
        wrong = sum(
            1 for c in changes if file_sha(folder / c["file"]) != c["after_sha"]
        )
        others = sum(
            1
            for name, sha in private["untouched"].items()
            if file_sha(folder / name) != sha
        )
        r["result"] = dict(
            changed=len(changes) - wrong,
            mismatched=wrong,
            others_changed=others,
            backup=bool(r.get("backup", {}).get("files")),
        )
        return wrong, others

    def verify_captions(self, r, p, private, folder):
        wrong, others = self.count_captions(r, private, folder, private["changes"])
        if wrong or others:
            r["partial"] = False
            raise Problem(
                f"{wrong} caption(s) differ from the plan and {others} other caption(s) "
                "changed. Restore from the local backup if needed."
            )
