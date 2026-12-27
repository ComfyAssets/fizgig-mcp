"""plan_dataset_screen: the Look Filter and duplicate scans, and their reversible move-outs.

Upstream facts (Fizgig 56dfb585): POST /api/look/scan {folder, baselines: 3 paths} scores every
picture against the baselines on the CPU and writes <folder>/fizgig_look_scores.json (training's
"Warm up look outliers" reads it); GET /api/look/status holds one global scan (rows with path,
score, verdict, suggest, baseline). POST /api/dupes/scan {folder} starts an in-memory scan (at
most 3 folders kept); POST /api/dupes/status {folder, strictness, offset} pages its groups, 24 at
a time. POST /api/look/move {folder, paths, ext} accepts only paths in the current scan; POST
/api/dupes/move {folder, paths, ext, strictness} only pictures in a group at that strictness.
Both move pictures with their captions and masks into excluded_by_look/ or excluded_duplicates/
and never delete; they answer {moved, errors}.
"""

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .catalog import Handle
from .client import Problem, Uncertain, digest
from .dataset_writes import job_polls
from .datasets import (
    MASK_EXTS,
    MASK_SUFFIX,
    CaptionExt,
    DatasetRef,
    ImageId,
    file_sha,
    image_id,
    same_path,
)
from .jobs import check
from .review_files import ReviewError, is_link, read_private
from .training_status import safe_text

SCORES = "fizgig_look_scores.json"
DEST = {"look": "excluded_by_look", "duplicates": "excluded_duplicates"}
MOVE = {"look": "look/move", "duplicates": "dupes/move"}
MAX_PAGES = 50
Check = Literal["look", "duplicates"]
ExperimentHandle = Annotated[str, Field(pattern=r"^exp-[a-f0-9]{24,32}$")]


def look_digest(rows):
    def key(row):
        name, score = row
        return (name, score is None, 0 if score is None else score)

    return digest(
        sorted(
            ([Path(r.get("path") or "").name, r.get("score")] for r in rows),
            key=key,
        )
    )


def group_digest(groups):
    return digest(
        sorted(
            sorted(Path(i.get("path") or "").name for i in g.get("items") or [])
            for g in groups
        )
    )


def dest_shas(dest):
    if not dest.is_dir() or is_link(dest):
        return Counter()
    return Counter(
        file_sha(x) for x in dest.iterdir() if x.is_file() and not x.is_symlink()
    )


def taken_names(folder, dest, pictures, caption_ext):
    """How many names upstream's move_out (dataset/prep.py) would overwrite in dest.

    It gives each picture a free name there (stem_2, ...) but moves its captions (.txt and the
    caption extension) and mask to that name's stem without looking: an existing file is
    replaced. A caption or mask that an earlier picture of the batch already took along (a.png
    and a.jpg share a.txt) is no longer there for the next one, which takes the next mask of
    that stem instead: upstream asks the disk afresh for <stem>-masklabel.<ext>, in MASK_EXTS
    order, so the disk's own case rule decides which masks it finds.

    Counted as a case-sensitive disk and as a case-insensitive one would have it, the larger
    count wins: the disk's rule is not known without a write. Ignoring case alone is not
    enough, because the free name upstream picks for a picture depends on the rule too."""
    there = os.listdir(dest) if dest.is_dir() and not is_link(dest) else []
    return max(
        count_clashes(folder, there, pictures, caption_ext, same)
        for same in (str, str.casefold)
    )


def count_clashes(folder, there, pictures, caption_ext, same):
    """taken_names under one rule: same(name) is equal for names the disk holds as one."""
    taken = {same(name) for name in there}
    consumed = set()
    clashes = 0
    for pic in pictures:
        stem, ext = os.path.splitext(pic.name)
        target, n = pic.name, 2
        while same(target) in taken:
            target, n = f"{stem}_{n}{ext}", n + 1
        taken.add(same(target))
        new = os.path.splitext(target)[0]
        sources = [
            (stem + e, new + e)
            for e in dict.fromkeys((".txt", caption_ext))
            if os.path.lexists(folder / (stem + e))
        ]
        for e in MASK_EXTS:
            mask = stem + MASK_SUFFIX + e
            if same(mask) not in consumed and (folder / mask).is_file():
                sources.append((mask, new + MASK_SUFFIX + e))
                break
        for source, name in sources:
            if same(source) in consumed:
                continue
            consumed.add(same(source))
            clashes += same(name) in taken
            taken.add(same(name))
    return clashes


class DatasetScreen:
    def plan_dataset_screen(
        self,
        dataset: DatasetRef,
        action: Literal["scan", "exclude"],
        checks: Annotated[list[Check], Field(min_length=1, max_length=2)] | None = None,
        baselines: Annotated[list[Handle | ImageId], Field(min_length=3, max_length=3)]
        | None = None,
        exclude: Annotated[list[ImageId], Field(min_length=1, max_length=50)]
        | None = None,
        scan_experiment: ExperimentHandle | None = None,
        strictness: Annotated[int, Field(ge=0, le=16)] = 4,
        caption_ext: CaptionExt = ".txt",
    ):
        """Preview a dataset screen. checks defaults to both. action="scan" runs the Look Filter (3 baselines: img- ids of this dataset or reference handles; default the folder's saved ones; writes fizgig_look_scores.json, which training reads) and/or the duplicate finder, and records each picture's verdict, score and duplicate group. action="exclude" moves up to 50 img- ids from a finished scan (scan_experiment, one check) into excluded_by_look/ or excluded_duplicates/ with their captions and masks: reversible, never deleted. Submit the plan_id with run_experiment under the screen grant."""
        checks = checks or ["look", "duplicates"]
        check(len(set(checks)) == len(checks), "List each check once.")
        handle, _ = self.dataset(dataset)
        args = dict(
            operation="screen",
            dataset=handle,
            action=action,
            checks=checks,
            strictness=strictness,
            caption_ext=caption_ext,
        )
        if action == "scan":
            check(not exclude and not scan_experiment, "A scan takes no exclude list.")
            args["baselines"] = baselines
        else:
            check(
                exclude and scan_experiment and len(checks) == 1,
                "Exclude needs scan_experiment, an exclude list and exactly one check.",
            )
            check(len(set(exclude)) == len(exclude), "List each picture once.")
            args.update(exclude=exclude, scan_experiment=scan_experiment)
        return self.preview_dataset(args)

    def draft_screen(self, args, folder, snap):
        if args["action"] == "scan":
            return self.draft_scan(args, folder, snap)
        return self.draft_exclude(args, folder, snap)

    # -- scan

    def draft_scan(self, args, folder, snap):
        plan = dict(
            action="scan",
            caption_ext=args["caption_ext"],
            checks=args["checks"],
            strictness=args["strictness"],
            gpu=False,
        )
        private = {}
        effects = []
        if "look" in args["checks"]:
            check(
                self.api("prep/options").get("face_tools"),
                "Face detection is not installed in Fizgig.",
            )
            paths = self.look_baselines(args["baselines"], folder, snap)
            private["baselines"] = paths
            plan["baselines"] = (
                "given" if args["baselines"] else "saved with the folder"
            )
            scores = folder / SCORES
            check(
                not scores.is_symlink() and (not scores.exists() or scores.is_file()),
                "fizgig_look_scores.json is a link or not a file. Fix it first.",
            )
            plan["scores_file_exists"] = scores.exists()
            plan["backup_mb"] = self.backup_mb(folder, [SCORES])
            effects.append(
                "Look Filter: scores every face on the CPU and writes fizgig_look_scores.json "
                "into the dataset (training's Warm up look outliers reads it)"
                + (
                    "; the existing file is backed up locally first."
                    if plan["scores_file_exists"]
                    else "."
                )
            )
        if "duplicates" in args["checks"]:
            check(len(snap.pictures) >= 2, "Duplicates need at least two pictures.")
            effects.append(
                "Duplicates: an in-memory scan in Fizgig; nothing is written."
            )
        plan.update(pictures=len(snap.pictures), effects=effects)
        return plan, dict(private, bound=private.get("baselines"))

    def look_baselines(self, given, folder, snap):
        if not given:
            try:
                data = read_private(folder / SCORES, 2**20)
                names = json.loads(data or b"{}").get("baselines") or []
            except (ReviewError, ValueError, AttributeError):
                names = []
            valid = {p.name for p in snap.pictures}
            paths = [
                str(folder / n) for n in names if isinstance(n, str) and n in valid
            ]
            check(
                len(paths) == 3 and len(set(paths)) == 3,
                "No saved baselines for this folder: give 3 baselines (img- ids or references).",
            )
            return paths
        by_id = snap.by_id
        paths = []
        for key in given:
            if key.startswith("img-"):
                check(key in by_id, "A baseline is not a picture of this dataset.")
                paths.append(str(folder / by_id[key].name))
            else:
                paths.append(str(self.resolve(key, True)))
        check(len(set(paths)) == 3, "Choose 3 different baselines.")
        return paths

    def execute_screen(self, r, p, private, folder):
        snap = self.recheck(p, private, folder)
        if p["action"] == "exclude":
            return self.execute_exclude(r, p, private, folder, snap)
        started_at = time.time()
        if "look" in p["checks"]:
            if (folder / SCORES).exists():
                self.backup(r, folder, [SCORES])
            # The scan would end a caption job that began since the recheck.
            self.refuse_busy(folder, captions=True)
            self.send(
                r, "look/scan", dict(folder=str(folder), baselines=private["baselines"])
            )
            r["look"] = self.look_result(folder, private["baselines"])
            r["partial"] = True
            self.save(r)
        if "duplicates" in p["checks"]:
            if "look" in p["checks"]:
                self.still_allowed(p, private, folder)
            self.send(r, "dupes/scan", dict(folder=str(folder)))
            r["duplicates"] = self.dupes_result(folder, p["strictness"])
        r["scanned_at"] = started_at
        r["pictures"] = len(snap.pictures)
        r["partial"] = False

    def look_result(self, folder, baselines):
        for _ in job_polls("The Look Filter scan"):
            s = self.api("look/status")
            if s.get("state") != "running":
                break
        if not same_path(s.get("folder"), folder):
            raise Uncertain("Fizgig's Look Filter now shows another folder. Check it.")
        check(s.get("state") == "done", "The Look Filter scan failed. See Fizgig.")
        rows = [x for x in s.get("rows") or [] if isinstance(x, dict)]
        images = [
            dict(
                image=image_id(Path(x.get("path") or "").name),
                score=x.get("score"),
                verdict=safe_text(x.get("verdict")),
                suggest=bool(x.get("suggest")),
                baseline=bool(x.get("baseline")),
            )
            for x in rows
        ]
        verdicts = {}
        for i in images:
            verdicts[i["verdict"]] = verdicts.get(i["verdict"], 0) + 1
        return dict(
            median=s.get("median"),
            cutoff=s.get("cutoff"),
            embedder=safe_text(s.get("embedder")),
            verdicts=verdicts,
            suggested=[i["image"] for i in images if i["suggest"]],
            images=images,
            digest=look_digest(rows),
        )

    def dupes_status(self, folder, strictness, offset=0):
        return self.api(
            "dupes/status",
            dict(folder=str(folder), strictness=strictness, offset=offset),
        )

    def dupes_groups(self, folder, strictness):
        """(overview, every group), reading all pages of a finished scan."""
        first = self.dupes_status(folder, strictness)
        if first.get("stage") != "done":
            return first, []
        groups, s, prev = list(first.get("groups") or []), first, 0
        truncated = bool(first.get("truncated"))
        for _ in range(MAX_PAGES):
            nxt = s.get("next_offset")
            if type(nxt) is not int or nxt <= prev:
                break
            prev = nxt
            s = self.dupes_status(folder, strictness, nxt)
            groups += s.get("groups") or []
        else:
            if type(s.get("next_offset")) is int:
                truncated = True
        if truncated and not first.get("truncated"):
            first = dict(first, truncated=True)
        return first, [g for g in groups if isinstance(g, dict)]

    def dupes_result(self, folder, strictness):
        for _ in job_polls("The duplicate scan"):
            s, groups = self.dupes_groups(folder, strictness)
            if s.get("stage") not in ("scanning", "matching"):
                break
        check(s.get("stage") == "done", "The duplicate scan failed. See Fizgig.")
        return dict(
            strictness=strictness,
            group_count=len(groups),
            groups=[
                dict(
                    group=digest(g.get("id"))[:12],
                    distance=g.get("distance"),
                    identical=bool(g.get("identical")),
                    images=[
                        image_id(Path(i.get("path") or "").name)
                        for i in g.get("items") or []
                    ],
                )
                for g in groups
            ],
            digest=group_digest(groups),
        )

    # -- exclude

    def draft_exclude(self, args, folder, snap):
        kind = args["checks"][0]
        scan = self.store.get("exp", args["scan_experiment"])
        sp = scan.get("plan") or {}
        check(
            sp.get("operation") == "screen"
            and sp.get("action") == "scan"
            and scan.get("state") == "complete",
            "Choose a complete scan experiment.",
        )
        check(sp.get("dataset") == args["dataset"], "That scan is of another dataset.")
        check(kind in sp.get("checks", []), f"That scan has no {kind} results.")
        by_id = snap.by_id
        check(
            all(i in by_id for i in args["exclude"]),
            "A picture is no longer in the dataset.",
        )
        limit = int(scan["scanned_at"] * 1e9)
        check(
            all(by_id[i].stamp[1] <= limit for i in args["exclude"]),
            "A picture changed after the scan. Scan again.",
        )
        if kind == "look":
            look = scan["look"]
            known = {i["image"]: i for i in look["images"]}
            check(
                all(i in known for i in args["exclude"]),
                "A picture is not in that scan.",
            )
            check(
                not any(known[i]["baseline"] for i in args["exclude"]),
                "A baseline cannot be excluded.",
            )
            now = self.api("look/status")
            check(
                now.get("state") == "done"
                and same_path(now.get("folder"), folder)
                and look_digest(
                    [x for x in now.get("rows") or [] if isinstance(x, dict)]
                )
                == look["digest"],
                "Fizgig's Look Filter scan changed since that scan. Scan again.",
            )
            paths = [os.path.normpath(folder / by_id[i].name) for i in args["exclude"]]
            strictness = None
        else:
            dupes = scan["duplicates"]
            known = {x for g in dupes["groups"] for x in g["images"]}
            check(
                all(i in known for i in args["exclude"]),
                "A picture is in no duplicate group of that scan.",
            )
            strictness = dupes["strictness"]
            _, groups = self.dupes_groups(folder, strictness)
            check(
                groups and group_digest(groups) == dupes["digest"],
                "Fizgig's duplicate scan changed since that scan. Scan again.",
            )
            paths = [os.path.realpath(folder / by_id[i].name) for i in args["exclude"]]
        plan = dict(
            action="exclude",
            caption_ext=args["caption_ext"],
            checks=[kind],
            scan_experiment=args["scan_experiment"],
            exclude=args["exclude"],
            moves=len(paths),
            destination=DEST[kind],
            gpu=False,
            effects=[
                f"Moves {len(paths)} picture(s) with their captions and masks into {DEST[kind]}/ "
                "inside the dataset. Nothing is deleted; move them back by hand to undo."
            ],
        )
        names = [by_id[i].name for i in args["exclude"]]
        self.refuse_taken(folder, kind, snap, names, args["caption_ext"])
        return plan, dict(paths=paths, names=names, strictness=strictness, bound=names)

    def refuse_taken(self, folder, kind, snap, names, caption_ext):
        check(
            not is_link(folder / DEST[kind]),
            f"{DEST[kind]} is a link: Fizgig would move the pictures out of the dataset "
            "through it. Fix it in the folder first.",
        )
        pictures = {pic.name: pic for pic in snap.pictures}
        clashes = taken_names(
            folder, folder / DEST[kind], [pictures[n] for n in names], caption_ext
        )
        check(
            not clashes,
            f"{clashes} caption or mask name(s) are already taken in {DEST[kind]}/ (upper "
            "and lower case count as the same name), and Fizgig could overwrite them. Move "
            "or rename those files first.",
        )

    def execute_exclude(self, r, p, private, folder, snap):
        kind = p["checks"][0]
        names = private["names"]
        shas = {n: file_sha(folder / n) for n in names}
        check(None not in shas.values(), "A picture cannot be read. Nothing was moved.")
        self.refuse_taken(folder, kind, snap, names, p["caption_ext"])
        dest = folder / DEST[kind]
        before = dest_shas(dest)
        body = dict(folder=str(folder), paths=private["paths"], ext=p["caption_ext"])
        if kind == "duplicates":
            body["strictness"] = private["strictness"]
        try:
            reply = self.send(r, MOVE[kind], body)
        except Uncertain:
            r["after_lost_reply"] = dict(
                absent=sum(1 for n in names if not (folder / n).exists())
            )
            raise
        # Each moved picture needs its own new copy in the destination.
        after = dest_shas(dest)
        arrived = after - before
        verified = 0
        for n in names:
            if not (folder / n).exists() and arrived[shas[n]] > 0:
                arrived[shas[n]] -= 1
                verified += 1
        lost = sum((before - after).values())
        r["result"] = dict(
            moved=reply["moved"],
            errors=len(reply["errors"]),
            verified=verified,
            destination=DEST[kind],
            destination_lost=lost,
        )
        if lost:
            r["partial"] = verified > 0
            raise Problem(
                f"{lost} file(s) already in the destination were overwritten or removed."
            )
        if verified != len(names):
            r["partial"] = verified > 0
            raise Problem(f"{len(names) - verified} picture(s) were not moved intact.")
