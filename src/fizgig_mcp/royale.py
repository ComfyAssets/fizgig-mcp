"""Fizgig LoRA Royale. The upstream worker owns a single mutable render list."""

import io
import re
import time
from pathlib import Path
from statistics import mean
from typing import Annotated

from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from .analysis import normalize
from .catalog import Handle, sha, stamp
from .client import Problem, Uncertain, digest
from .explain import explain
from .gpu_busy import with_warnings
from .jobs import Dimension, Prompt, Seed, check, poll
from .review import (
    Reviews,
    SaveReview,
    StaleReview,
    recalled,
    remember,
    review_targets,
    stale,
    target,
)
from .studio import identity, png, shared_embedder
from .suites import (
    SUITES,
    SuiteTools,
    cases_for,
    paired_results,
    snapshots,
    trigger_for,
)
from .training import (
    TrainingEvidence,
    cached_epochs,
    comparable_epochs,
    finite,
    read_cache,
)

Epoch = Annotated[int, Field(ge=1, le=999999)]
MAX_SEEDS = 2
Count = Annotated[int, Field(ge=2, le=12)]


def epoch_cases(trigger_prompt, class_prompt, seeds):
    """The renders of one epoch. A search checks its benchmark here before it trains."""
    check(len(set(seeds)) == len(seeds), "Choose distinct seeds.")
    check(len(seeds) <= MAX_SEEDS, f"compare_epochs takes at most {MAX_SEEDS} seeds.")
    return [
        dict(seed=seed, role=role, prompt=prompt.strip())
        for seed in seeds
        for role, prompt in (("trigger", trigger_prompt), ("class", class_prompt))
    ]


def check_pairs(trigger, cases):
    """Each trigger prompt must be its class prompt plus the trigger word, once."""
    pattern = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
    for idx in range(0, len(cases), 2):
        a, b = [x["prompt"] for x in cases[idx : idx + 2]]
        check(
            len(pattern.findall(a)) == 1
            and not pattern.search(b)
            and normalize(pattern.sub("", a)) == normalize(b)
            and normalize(b)
            and not re.search(r"\b(of|a|an|the)\s*(?:[,.;]|$)", b, re.I),
            "Use the trigger exactly once and keep the same complete class description in both prompts.",
        )


def selection(rows, first, last, starred, limit):
    """Mirror royale.pick on a strictly ascending, all-numeric run."""
    if first and last:
        check(first <= last, "First epoch must precede the last.")
    chosen = [
        x
        for x in rows
        if (not first or x["epoch"] >= first)
        and (not last or x["epoch"] <= last)
        and (not starred or x["starred"])
    ]
    if len(chosen) > limit:
        check(not starred, "Too many stars. Narrow the epoch range.")
        chosen = [
            chosen[round(i * (len(chosen) - 1) / (limit - 1))] for i in range(limit)
        ]
    return chosen


def sheet(rows):
    """One labeled tile per verified render, at most twelve tiles."""
    cols = min(len(rows), 4)
    check(cols, "No verified renders available.")
    tile = 320
    canvas = Image.new(
        "RGB", (cols * tile, ((len(rows) + cols - 1) // cols) * (tile + 36)), "#111823"
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for i, (label, data) in enumerate(rows):
        x, y = (i % cols) * tile, (i // cols) * (tile + 36)
        draw.text((x + 8, y + 7), label, font=font, fill="#b9dffc")
        if data:
            with Image.open(io.BytesIO(data)) as im:
                im.thumbnail((tile - 6, tile - 6))
                canvas.paste(
                    im, (x + (tile - im.width) // 2, y + 36 + (tile - im.height) // 2)
                )
    out = io.BytesIO()
    canvas.save(out, "PNG")
    return out.getvalue()


def summary(record, reviewed_pairs=None, damaged=0):
    """Scores need a complete record, one embedder and every snapshot intact."""
    p = record["plan"]
    batches = record.get("batches", [])
    model = shared_embedder(batches)
    valid = record["state"] == "complete" and model is not None and not damaged
    distribution = p["baseline"]
    calibrated = (
        valid
        and distribution.get("embedder") == model
        and distribution["training_range"]
    )
    scenes = paired_results(record)
    reviewed = None
    if reviewed_pairs is not None:
        check(not damaged, "Snapshot missing or corrupt. Re-run before reviewing.")
        check(valid, "Review requires a complete comparison with one embedder.")
        available = {s["pair"] for s in scenes if s["scene"] != "company"}
        check(
            reviewed_pairs
            and len(set(reviewed_pairs)) == len(reviewed_pairs)
            and set(reviewed_pairs) <= available,
            "Choose distinct available single-person pair numbers.",
        )
        chosen = [
            b for index, b in enumerate(batches) if index // 2 + 1 in reviewed_pairs
        ]
        reviewed = dict(
            pairs=sorted(reviewed_pairs), scores=aggregate(p, chosen, valid, calibrated)
        )
    scores = aggregate(p, batches, valid, calibrated)
    return dict(
        state=record["state"],
        scores=scores,
        frontier=frontier(scores),
        reviewed=reviewed,
        training_range=calibrated or None,
        batches=batches,
        suite=p.get("suite", "custom"),
        scenes=scenes,
        screening_id=p.get("screening_id"),
        detail=record.get("detail"),
        damaged_snapshots=damaged,
        interpretation="Scores and frontier use all single-person pairs. Reviewed scores use only explicitly selected pairs. Inspect both grids for cropping and other faces. A drop of 30+ points vs the median of at least two other scenes for that epoch and role flags review only. Similarity is not detection confidence. Prefer higher trigger and lower class. Compare training medians only with matching embedders and datasets.",
    )


def aggregate(p, batches, valid, calibrated):
    scores = []
    for i, candidate in enumerate(p["candidates"]):
        row = dict(epoch=candidate["epoch"], checkpoint=candidate["checkpoint"])
        for role in ("trigger", "class"):
            vals = [
                b["images"][i]["points"]
                for b in batches
                if b["role"] == role and b.get("scene") != "company"
            ]
            row[role] = (
                round(mean(vals), 3) if valid and vals and None not in vals else None
            )
        row["separation"] = (
            round(row["trigger"] - row["class"], 3)
            if None not in (row["trigger"], row["class"])
            else None
        )
        row["vs_training_median"] = (
            round(row["trigger"] - calibrated["median"], 3)
            if calibrated and row["trigger"] is not None
            else None
        )
        scores.append(row)
    return scores


def explain_epoch(row, suite):
    """What one epoch's raw means say; suite tells a confirmation run from a screening one."""
    if row["separation"] is None:
        return explain("royale:unscored")
    facts = dict(triggered=row["trigger"], plain=row["class"])
    if row["separation"] <= 0:
        return explain("royale:not_separated", **facts)
    if suite == "confirmation-v1":
        return explain("royale:separated_on_new_scenes", **facts)
    return explain("royale:separated", **facts)


def frontier(scores):
    eligible = [x for x in scores if x["separation"] is not None]
    # Pareto frontier avoids hiding identity loss behind a single composite score.
    return [
        x["epoch"]
        for x in eligible
        if not any(
            y["trigger"] >= x["trigger"]
            and y["class"] <= x["class"]
            and (y["trigger"] > x["trigger"] or y["class"] < x["class"])
            for y in eligible
        )
    ]


class Royale(SuiteTools, TrainingEvidence):
    def inspect_royale(self, previews: bool = False):
        """Inspect the current shared Royale display. Optionally share a grid of up to 12 images. Source and reference provenance unverified."""
        st = self.api("royale/status")
        session = self.client.session
        entries = st["items"]
        meta = st.get("meta") or {}
        data = dict(
            state=st["state"],
            generation=st["gen"],
            total=st["total"],
            returned=len(entries),
            family=meta.get("family"),
            seed=meta.get("seed"),
            epochs=[
                int(x["label"]) if str(x["label"]).isdigit() else None
                for x in entries[:100]
            ],
            provenance="Current display only. No verified training scores.",
        )
        if not previews:
            return data
        check(
            st["state"] == "done" and 0 < len(entries) <= 12,
            "Only completed displays with up to 12 items can be shared.",
        )
        rows = []
        for x, epoch in zip(entries, data["epochs"], strict=True):
            label = f"Epoch {epoch}" if epoch else f"Item {x['i']}"
            rows.append(
                (
                    label,
                    png(self.api("royale/image", i=x["i"])) if x.get("png") else None,
                )
            )
        if self.api("royale/status") != st or self.client.session != session:
            raise Uncertain("Royale display changed during capture.")
        return data, [sheet(rows)]

    def inventory(self, run):
        root, owner = self.history(run)
        scan = self.api("royale/scan", folder=str(root))
        check(
            scan["run"] == owner["lora"],
            "Royale selected a different run. Use a dedicated run folder.",
        )
        files = {
            x["path"]: x
            for x in self.api("checkpoints", dir=str(root), run=owner["lora"])["items"]
        }
        rows = []
        stars = set(map(str, scan["starred"]))
        for label, path in scan["items"]:
            item = files.get(path)
            p = Path(path)
            check(
                str(label).isdigit()
                and int(label) > 0
                and (not rows or int(label) > rows[-1]["epoch"]),
                "Only ordered numbered epochs are supported. Mixed snapshots or filename sets require UI review.",
            )
            check(
                item
                and item["kind"] == "lora"
                and item["run"] == owner["lora"]
                and p.parent == root
                and p.resolve() == p
                and p.is_file()
                and p.suffix.lower() == ".safetensors",
                "Unstable or unrelated checkpoint in Royale scan.",
            )
            rows.append(
                dict(
                    epoch=int(label),
                    path=path,
                    starred=str(label) in stars,
                    stamp=stamp(p),
                )
            )
        check(rows, "No eligible checkpoints.")
        return root, owner, rows

    def handles(self, run, rows):
        return [
            dict(
                epoch=x["epoch"],
                starred=x["starred"],
                checkpoint=self.store.handle(
                    "ckpt",
                    dict(
                        run=run,
                        library=None,
                        path=x["path"],
                        stamp=x["stamp"],
                        kind="lora",
                    ),
                ),
            )
            for x in rows
        ]

    def scan_epochs(
        self,
        run: Handle,
        first: Epoch | None = None,
        last: Epoch | None = None,
        starred: bool = False,
        limit: Count = 6,
    ):
        """Select evenly spaced epochs or stars from one numbered run. Inspect cached triggered sample evidence without GPU use."""
        root, owner, rows = self.inventory(run)
        chosen = self.handles(run, selection(rows, first, last, starred, limit))
        anchor = self.handles(run, rows[:1])[0]["checkpoint"]
        baseline = self.training_baseline(anchor)
        cached = []
        if baseline["reference_count"] == 3:
            try:
                cache = read_cache(root, owner, list(self.gallery(anchor).values()))
                if cache:
                    cached = cached_epochs(cache, root, owner)
            except (ValueError, TypeError, KeyError, OSError, AttributeError):
                pass
        lookup = {x["epoch"]: x for x in cached}
        for x in chosen:
            x["cached_sample"] = lookup.get(x["epoch"])
        eligible = {x["epoch"] for x in rows}
        valid = comparable_epochs(x for x in cached if x["epoch"] in eligible)
        valid.sort(key=lambda x: -x["likeness"])
        return dict(
            run=run,
            family=owner["family"],
            count=len(rows),
            first=rows[0]["epoch"],
            last=rows[-1]["epoch"],
            starred_count=sum(x["starred"] for x in rows),
            selected=chosen,
            baseline=baseline,
            cached_leaders=valid[:5],
            comparable_epochs=len(valid),
            caution="Cached full-strength trigger scores only. Conditions are prompt index and seed. File history cannot prove original checkpoint identity. Confirm bleed on new matched renders.",
        )

    def compare_epochs(
        self,
        run: Handle,
        trigger_prompt: Prompt,
        class_prompt: Prompt,
        seeds: Annotated[list[Seed], Field(min_length=1, max_length=MAX_SEEDS)],
        first: Epoch | None = None,
        last: Epoch | None = None,
        starred: bool = False,
        limit: Count = 6,
        width: Dimension = 768,
        height: Dimension = 768,
    ):
        """Preview 2–12 epochs on matched trigger and class prompts. Requires three training gallery references. Maximum 24 renders."""
        return self.preview(
            dict(
                operation="royale",
                run=run,
                first=first,
                last=last,
                starred=starred,
                limit=limit,
                width=width,
                height=height,
                cases=epoch_cases(trigger_prompt, class_prompt, seeds),
            )
        )

    def prepare_royale(self, args):
        run = args["run"]
        _, owner, rows = self.inventory(run)
        selected = self.handles(
            run,
            selection(
                rows, args["first"], args["last"], args["starred"], args["limit"]
            ),
        )
        check(len(selected) >= 2, "Select at least two numbered epochs.")
        anchor = selected[0]["checkpoint"]
        trigger = trigger_for(self.api, self.resolve(anchor), owner)
        if "suite" in args:
            args = dict(
                args,
                cases=cases_for(args["suite"], trigger),
                revision=digest(SUITES[args["suite"]]),
            )
        n = len(selected) * len(args["cases"])
        check(
            len(selected) >= 2 and n <= 24,
            "Choose at least two epochs and at most 24 total renders.",
        )
        family = owner["family"]
        info = self.api("royale/info", family=family)
        check(
            any(x["key"] == family and not x["video"] for x in info["families"]),
            "Only Royale still-image runs are supported.",
        )
        layout = self.layout(family)
        check(
            layout["kind"] == "stills"
            and all(str(args[k]) in layout["sizes"] for k in ("width", "height")),
            "Unsupported image size or family.",
        )
        for x in selected:
            path = self.resolve(x["checkpoint"])
            check(
                self.api("studio/lorafamily", path=str(path))["key"] == family,
                "Unexpected LoRA family.",
            )
            x["sha256"] = sha(path)
        refs = self.scoring_refs(anchor, None, True)
        check_pairs(trigger, args["cases"])
        self.store.space(n * args["width"] * args["height"] * 4)
        prefs = self.api("prefs")
        current = self.api("royale/status")
        result = dict(
            **args,
            family=family,
            checkpoint=anchor,
            source_sha256=selected[0]["sha256"],
            references=refs,
            baseline=self.training_baseline(anchor),
            gpu=True,
            renders=n,
            candidates=selected,
            replaces_generation=current["gen"],
            render_settings=digest([layout, prefs["models"]]),
            has_layout=True,
            model_choices=self.model_choices(family, prefs),
            effects=[
                "Ends the current Studio session and can unload captions. Replaces Royale renders and scores.",
                "Saves PNGs locally. Scores each against all three training photos. Images shared only on request.",
            ],
        )
        if "screening_id" in args:
            self.validate_screening(result)
        if "minutes" in args:
            result["effects"].append(
                "Time budget is checked between batches. A submitted batch may finish beyond the limit."
            )
        s, busy, warnings = self.studio_use()
        guard = digest([self.client.session, identity(s), s["shown"]])
        return (
            with_warnings(result, warnings),
            digest([result, guard, layout, prefs["models"], rows]),
            busy,
            guard,
        )

    def verify_batch(self, p, case, gen, folder, paths, token):
        st = self.api("royale/status")
        meta = dict(
            family=p["family"],
            folder=str(folder),
            seed=case["seed"],
            prompt=case["prompt"],
            width=p["width"],
            height=p["height"],
        )
        if (
            self.client.session != token
            or st["gen"] != gen
            or st["total"] != len(paths)
            or any(st["meta"].get(k) != v for k, v in meta.items())
        ):
            raise Uncertain("Royale session or generation changed.")
        if st["state"] == "failed":
            raise Problem("Royale rendering failed. Check Fizgig.")
        for i, x in enumerate(st["items"]):
            if (
                i >= len(paths)
                or x["i"] != i
                or x["path"] != paths[i]
                or str(x["label"]) != str(p["candidates"][i]["epoch"])
            ):
                raise Uncertain("Unexpected Royale candidate or order.")
        return st

    def run_royale(self, r, refs, token, guard):
        p = r["plan"]
        paths = [str(self.resolve(x["checkpoint"])) for x in p["candidates"]]
        previous = p["replaces_generation"]
        r["batches"] = []
        started = time.monotonic()
        for idx, case in enumerate(p["cases"]):
            root, owner, rows = self.inventory(p["run"])
            current = selection(rows, p["first"], p["last"], p["starred"], p["limit"])
            check(
                self.handles(p["run"], current)
                == [
                    {k: v for k, v in x.items() if k != "sha256"}
                    for x in p["candidates"]
                ],
                "Epoch selection changed.",
            )
            self.resolve_refs(p)
            check(
                self.api("royale/status")["gen"] == previous,
                "Another Royale session took over.",
            )
            self.idle(token, guard)
            elapsed = time.monotonic() - started
            if p.get("minutes"):
                expected = (elapsed / idx if idx else 0) * (
                    2 if case["role"] == "trigger" else 1
                )
                check(
                    elapsed + expected < p["minutes"] * 60,
                    "Budget reached or next comparison unlikely to fit. No further batch started.",
                )
            body = dict(
                folder=str(root),
                family=p["family"],
                seed=case["seed"],
                prompt=case["prompt"],
                width=p["width"],
                height=p["height"],
                max="starred" if p["starred"] else str(p["limit"]),
                to=p["last"],
            )
            body["from"] = p["first"]
            self.check_load_settings(p, token)
            ack = self.api("royale/render", body)
            gen = ack.get("gen")
            if (
                gen != previous + 1
                or ack.get("total") != len(paths)
                or ack.get("family") != p["family"]
            ):
                raise Uncertain("Unexpected Royale launch acknowledgement.")

            def status(generation=gen, inputs=case, folder=root):
                return self.verify_batch(p, inputs, generation, folder, paths, token)

            for _ in poll():
                st = status()
                if st["state"] != "rendering":
                    break
                r["progress"] = [len(st["items"]), len(paths)]
                self.save(r)
            check(
                st["state"] == "done"
                and not st.get("error")
                and len(st["items"]) == len(paths)
                and all(x["png"] and not x.get("error") for x in st["items"]),
                "Incomplete Royale batch. See Fizgig.",
            )

            def stable(expected=st, read=status):
                if read() != expected:
                    raise Uncertain("Royale display changed during capture.")

            images = [
                png(self.api("royale/image", i=i), (p["width"], p["height"]))
                for i in range(len(paths))
            ]
            stable()
            scores = []
            for ref in refs:
                raw = self.api("royale/score", {"refs": [ref]})
                stable()
                scores.append(raw)
            # Restore Fizgig's three-photo display after checking individual detections.
            combined = self.api("royale/score", {"refs": refs})
            stable()
            check(
                shared_embedder([*scores, combined]),
                "Reference embedders missing or different.",
            )
            self.resolve_refs(p)
            saved = []
            for i, candidate in enumerate(p["candidates"]):
                self.resolve(candidate["checkpoint"])
                vals = [x["scores"].get(str(candidate["epoch"])) for x in scores]
                points = round(100 * mean(vals), 4) if all(map(finite, vals)) else None
                if points is not None:
                    reported = combined["scores"].get(str(candidate["epoch"]))
                    check(
                        finite(reported) and abs(points - 100 * reported) < 0.01,
                        "Training reference scores disagree.",
                    )
                saved.append(
                    dict(
                        epoch=candidate["epoch"],
                        points=points,
                        sha256=self.store.image(images[i]),
                    )
                )
            r["batches"].append(
                dict(
                    **case, generation=gen, images=saved, embedder=scores[0]["embedder"]
                )
            )
            r.update(
                completed=len(r["batches"]),
                progress=[len(paths), len(paths)],
                elapsed_seconds=round(time.monotonic() - started, 2),
            )
            self.save(r)
            previous = gen
            s = self.api("studio/status")
            check(
                s["state"] == "idle" and self.client.session == token,
                "Studio was reloaded.",
            )
            guard = digest([token, identity(s), s["shown"]])
        for x in p["candidates"]:
            check(
                sha(self.resolve(x["checkpoint"])) == x["sha256"], "Epoch file changed."
            )

    def get_epoch_results(
        self,
        experiment_id: Handle,
        preview_batch: Annotated[int, Field(ge=1, le=6)] | None = None,
        reviewed_pairs: Annotated[
            list[Annotated[int, Field(ge=1, le=3)]], Field(min_length=1, max_length=3)
        ]
        | None = None,
        visual_reviews: Reviews | None = None,
        save_review: SaveReview | None = None,
    ):
        """Inspect raw scores and both preview_batch grids for each scene. Pass visual_reviews using visual_review.targets evidence IDs for whole scene pairs, or legacy reviewed_pairs, for a separate mean. Saved decisions replay automatically. Supply save_review="new" or the last review_memory.revision to persist the full visual_reviews set locally. Never infer a defect from similarity alone."""
        record = self.get_experiment(experiment_id)
        check(record["plan"]["operation"] == "royale", "Choose a Royale experiment.")
        check(
            visual_reviews is None or reviewed_pairs is None,
            "Choose visual_reviews or reviewed_pairs.",
        )
        check(
            save_review is None or visual_reviews is not None,
            "Saving requires visual_reviews.",
        )
        check(record["experiment_id"] == experiment_id, "Experiment ID mismatch.")
        result, _, memory = self.replayed(record, visual_reviews, reviewed_pairs)
        if save_review is not None:
            check(preview_batch is None, "Save separately from image previews.")
            memory = remember(self.store, record, result["visual_review"], save_review)
        for row in result["scores"]:
            row.update(explain_epoch(row, result["suite"]))
        result["review_memory"] = memory
        if preview_batch is None:
            return result
        check(preview_batch <= len(result["batches"]), "Batch is not available.")
        b = result["batches"][preview_batch - 1]
        rows = [
            (
                f"{b['role']} · {b['seed']} · Epoch {x['epoch']}",
                self.store.read_image(x["sha256"]),
            )
            for x in b["images"]
        ]
        return result, [sheet(rows)]

    def replayed(self, record, visual_reviews=None, reviewed_pairs=None):
        """(summary, the decisions it applies or None, review memory): saved decisions are used
        unless others are given, the pictures are damaged or the decisions no longer fit."""
        damaged = self.store.damaged(snapshots(record))
        votes, memory = (
            recalled(self.store, record, visual_reviews)
            if reviewed_pairs is None
            else (None, dict(status="legacy"))
        )
        if memory["status"] == "saved" and damaged:
            votes, memory = None, dict(memory, status="unavailable")
        try:
            result = reviewed_summary(record, damaged, votes, reviewed_pairs)
        except StaleReview:
            if memory["status"] != "saved":
                raise
            votes, memory = stale(memory)
            result = reviewed_summary(record, damaged, votes, reviewed_pairs)
        return result, votes, memory


def reviewed_summary(record, damaged, visual_reviews=None, reviewed_pairs=None):
    experiment_id = record["experiment_id"]
    result = summary(record, reviewed_pairs, damaged)
    batches = result["batches"]
    targets = [
        target(
            experiment_id,
            [record["plan"], [batches[i - 1] for i in scene["batches"]]],
            scene["review_flags"],
            pair=scene["pair"],
            scene=scene["scene"],
            batches=scene["batches"],
        )
        for scene in result["scenes"]
    ]
    available = bool(
        targets
        and record["state"] == "complete"
        and not damaged
        and len(batches)
        == 2 * len(targets)
        == record.get("total")
        == record.get("completed")
        and shared_embedder(batches)
    )
    audit = review_targets(targets, visual_reviews, available)
    accepted = [t["pair"] for t in targets if t["eligible"]]
    if accepted:
        result["reviewed"] = summary(record, accepted, damaged)["reviewed"]
        result["reviewed"]["frontier"] = frontier(result["reviewed"]["scores"])
    result["visual_review"] = audit
    return result
