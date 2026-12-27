"""Read Fizgig gallery caches without resuming the gallery scoring worker."""

import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from .catalog import Handle
from .client import Problem
from .preview_quality import preview_quality
from .review import ReviewMap
from .settings_form import HIDDEN_PATH

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PLACEHOLDER = re.compile(r"\{trigger\}", re.I)


def signature(folder, anchors):
    """Mirror gallery_likeness._dataset_sig and prep.look_files."""
    entries = []
    for photo in sorted(folder.iterdir()):
        if (
            photo.name in anchors
            or photo.suffix.lower() not in EXTENSIONS
            or photo.stem.lower().endswith("-masklabel")
            or not photo.is_file()
        ):
            continue
        if photo.is_symlink():
            raise ValueError
        stat = photo.stat()
        entries.append(f"{photo.name}:{stat.st_size}:{int(stat.st_mtime)}")
    return "|".join(entries), len(entries)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value) and -1 <= value <= 1


def read_cache(root, run, refs):
    name = run["lora"]
    if Path(name).name != name:
        raise Problem("Invalid run name.")
    cache = root / "sample" / f"likeness_{name}.json"
    if not cache.is_file():
        return None
    if cache.resolve() != cache or cache.stat().st_size > 16 * 1024**2:
        raise ValueError
    data = json.loads(cache.read_bytes())
    names = {p.name for p in refs}
    if (
        len(names) != 3
        or sorted(data["baselines"]) != sorted(names)
        or any(p.stat().st_mtime > cache.stat().st_mtime for p in refs)
        or str(data.get("status", "")).startswith(("error", "cleared"))
    ):
        raise ValueError
    return data


def training_range(data, folder):
    if not data or not data.get("real"):
        return None
    sig, count = signature(folder, data["baselines"])
    stats = data["real"]
    keys = ("p25", "median", "p75", "best")
    values = [stats[k] for k in keys]
    if (
        sig != data.get("real_sig")
        or not all(map(finite, values))
        or values != sorted(values)
        or type(stats["n"]) is not int
        or not 0 < stats["n"] <= count
    ):
        return None
    return dict(
        eligible=count,
        scored=stats["n"],
        unscored=count - stats["n"],
        **{k: round(stats[k] * 100, 3) for k in keys},
    )


def trigger_word(value):
    """A recorded trigger without its trailing comma; empty for none or Fizgig's placeholder."""
    trigger = str(value or "").strip().rstrip(",").strip()
    return "" if trigger.lower() == "trigger_word" else trigger


def with_trigger(line, trigger):
    """Mirror upstream families/sample_prompts.py with_trigger (Fizgig 56dfb585): {trigger} becomes
    the trigger word. Without one the placeholder goes, with the comma and spaces after it."""
    line = str(line or "")
    if not PLACEHOLDER.search(line):
        return line
    if trigger := trigger_word(trigger):
        return PLACEHOLDER.sub(lambda _: trigger, line)
    plain = re.sub(PLACEHOLDER.pattern + r"\s*,?\s*", "", line, flags=re.I)
    return re.sub(r"\s{2,}", " ", plain).strip()


def prompt_line(line, trigger):
    """One Samples-tab line as Fizgig's launcher writes it: comments and inline flags go, then
    {trigger} is filled. Empty when Fizgig skips the line."""
    line = line.strip()
    if line.startswith("#"):
        return ""
    return with_trigger(line.split(" --")[0].strip(), trigger)


def sample_prompts(values):
    """The preview prompts in the order Fizgig numbers its preview files (Fizgig 56dfb585).

    Mirrors families/launch.py, then the trainer's own read of the file it writes
    (families/train.py _read_prompts_file), which skips comment lines once more."""
    lines = str(values.get("SAMPLE_PROMPT") or "").splitlines()
    trigger = values.get("CAPTION_TRIGGER_WORD")
    filled = (prompt_line(line, trigger).strip() for line in lines)
    return [line for line in filled if line and not line.startswith("#")]


def prompt_records(run):
    values = run.get("values") or {}
    prompts = sample_prompts(values)
    trigger = trigger_word(values.get("CAPTION_TRIGGER_WORD"))
    if not trigger or not prompts:
        raise Problem("The history record lacks a trigger or sample prompts.")
    return (
        prompts,
        trigger,
        re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I),
    )


def samples(data, root, run):
    """Full-strength sample cells only. Duplicate or missing measurements stay unknown."""
    sample = re.compile(
        re.escape(run["lora"]) + r"_e(\d{6})_(\d{2})_(\d+)_(\d+)(?:_s(\d{3}))?\.\w+$"
    )
    cells = {}
    for name, v in data.get("scores", {}).items():
        m = sample.fullmatch(name)
        if not m or m[5] not in (None, "100"):
            continue
        path = root / "sample" / name
        if path.is_symlink() or not path.is_file():
            continue
        key = (int(m[1]), int(m[2]), int(m[4]))
        cells[key] = v if key not in cells and finite(v) else None
    return cells


def cached_epochs(data, root, run):
    try:
        prompts, _, pattern = prompt_records(run)
    except Problem:
        return []
    indices = {i for i, p in enumerate(prompts) if pattern.search(p)}
    epochs = {}
    for (epoch, idx, seed), value in samples(data, root, run).items():
        if idx in indices:
            epochs.setdefault(epoch, {})[(idx, seed)] = value
    rows = []
    for epoch, by_seed in sorted(epochs.items()):
        scores = list(by_seed.values())
        ok = None not in scores and {k[0] for k in by_seed} == indices
        rows.append(
            dict(
                epoch=epoch,
                conditions=[list(k) for k in sorted(by_seed)],
                likeness=round(100 * mean(scores), 3) if ok else None,
            )
        )
    return rows


def comparable_epochs(rows):
    """Largest cohort with identical triggered prompt indices and seeds."""
    valid = [x for x in rows if x["likeness"] is not None]
    if not valid:
        return []
    groups = Counter(tuple(map(tuple, x["conditions"])) for x in valid)
    common = groups.most_common(1)[0][0]
    return [x for x in valid if tuple(map(tuple, x["conditions"])) == common]


class TrainingEvidence:
    def history(self, run):
        root, name = self.root(run, None)
        record = self.store.get("run", run)
        current = next(
            (
                x
                for x in self.api("runs")["runs"]
                if x.get("lora") == name
                and isinstance(x.get("output_dir"), str)
                and x["output_dir"]
                and Path(x["output_dir"]).resolve() == root
            ),
            None,
        )
        if not current or any(current.get(k) != v for k, v in record.items()):
            raise Problem(
                "This folder belongs to a newer run or is no longer in history."
            )
        return root, current

    def _baseline(self, root, current, refs, data=None):
        result = dict(
            reference_count=len(refs), training_range=None, embedder=None, warnings=[]
        )
        if len(refs) != 3:
            result["warnings"].append(
                "Select three distinct training images in Fizgig's Samples gallery."
            )
            return result
        try:
            cache = read_cache(root, current, refs) if data is None else data
            if cache:
                result["training_range"] = training_range(
                    cache, Path(current["image_folder"]).resolve()
                )
                result["embedder"] = cache.get("embedder_label")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        if not result["training_range"]:
            result["warnings"].append(
                "No matching real-photo distribution. Check the gallery's completed scoring pass."
            )
        return result

    def training_baseline(self, checkpoint: Handle):
        """Check Fizgig's three selected training photos and the cached range across the remaining dataset. Returns scores only."""
        self.resolve(checkpoint)
        run = self.store.get("ckpt", checkpoint)["run"]
        if not run:
            raise Problem("Choose a training run checkpoint.")
        root, current = self.history(run)
        refs = list(self.gallery(checkpoint).values())
        return self._baseline(root, current, refs)

    def comparison_side(self, checkpoint, primary, saved_only, controls):
        """(advisor result, history record or None offline) for the second checkpoint."""
        from .advisor import advise, saved_advisor

        path = self.resolve(checkpoint)
        run = self.store.get("ckpt", checkpoint)["run"]
        if not run or path == primary:
            raise Problem("Choose a different training checkpoint.")
        if saved_only:
            return saved_advisor(self, checkpoint, run, path, None, controls), None
        root, record = self.history(run)
        return advise(self, checkpoint, run, root, record, controls=controls), record

    def review_sample_prompts(
        self,
        checkpoint: Handle,
        include_text: bool = False,
        advisor: bool = False,
        visual_reviews: ReviewMap | None = None,
        saved_only: bool = False,
        caption_reviews: bool = False,
        compare_to: Handle | None = None,
    ):
        """Review full-strength training previews by prompt and seed. Offer matched evaluation prompts for Royale. Optional text shares sample prompt content. Set advisor=true for a read-only training assessment instead, with aggregate caption coverage, a caption audit (visual accuracy stays unknown without review), matched trends, profile and saved evidence, uncertainties and one next check. Read experiment_summary for reviewed wins, failed tests, gaps and one next check. Set saved_only=true with advisor=true for local evidence without contacting Fizgig. Advisor replays saved reviews. Optionally provide visual_reviews keyed by experiment ID for a temporary replay. Set caption_reviews=true to verify locally configured human caption reviews for the primary run in connected advisor mode. Set compare_to to another checkpoint for a read-only side-by-side training comparison. Saved-only comparisons omit settings and captions. Cannot combine advisor and include_text. Replies carry preview_quality: whether previews used the Turbo LoRA (from saved settings); Turbo or unknown previews are not conclusive and preview-only findings say they need a full-quality check."""
        if compare_to is not None and (not advisor or compare_to == checkpoint):
            raise Problem(
                "Comparison requires advisor mode and a different training checkpoint."
            )
        if caption_reviews and (not advisor or saved_only):
            raise Problem("Caption reviews require connected advisor mode.")
        if saved_only and not advisor:
            raise Problem("Saved-only assessment requires advisor mode.")
        if visual_reviews is not None and not advisor:
            raise Problem("Temporary review replay requires advisor mode.")
        if advisor and include_text:
            raise Problem("Advisor responses are aggregate only. Omit include_text.")
        path = self.resolve(checkpoint)
        run = self.store.get("ckpt", checkpoint)["run"]
        if not run:
            raise Problem("Choose a training checkpoint.")
        if advisor:
            from .advisor import advise, saved_advisor
            from .training_compare import Controls, compare

            controls = Controls() if compare_to is not None else None

            current = None
            if saved_only:
                result = saved_advisor(
                    self, checkpoint, run, path, visual_reviews, controls
                )
            else:
                root, current = self.history(run)
                result = advise(
                    self,
                    checkpoint,
                    run,
                    root,
                    current,
                    visual_reviews,
                    caption_reviews,
                    controls,
                )
            if compare_to is not None:
                try:
                    reference, other = self.comparison_side(
                        compare_to, path, saved_only, controls
                    )
                except Problem as e:
                    raise Problem(f"Comparison checkpoint: {e}") from None
                result["training_comparison"] = compare(
                    result, reference, current, other, controls
                )
            return result
        root, current = self.history(run)
        prompts, trigger, pattern = prompt_records(current)
        refs = list(self.gallery(checkpoint).values())
        if len(refs) != 3:
            raise Problem("Select three training photos in the Samples gallery.")
        try:
            data = read_cache(root, current, refs)
            if not data:
                raise ValueError
            cells = samples(data, root, current)
        except (ValueError, TypeError, KeyError, AttributeError, OSError):
            raise Problem(
                "No matching gallery score cache. Check Fizgig Samples."
            ) from None
        by_prompt = {}
        for (e, j, s), v in cells.items():
            if e > 0:
                by_prompt.setdefault(j, {}).setdefault(s, []).append((e, v))
        result = []
        for i, prompt in enumerate(prompts[:32]):
            has = bool(pattern.search(prompt))
            row = dict(index=i, triggered=has, characters=len(prompt), measurements=[])
            seeds_map = by_prompt.get(i, {})
            for seed in sorted(seeds_map)[:8]:
                vals = seeds_map[seed]
                valid = sorted((e, v) for e, v in vals if v is not None)
                item = dict(
                    seed=seed, scored=len(valid), missing=len(vals) - len(valid)
                )
                if valid:
                    best = max(v for e, v in valid)
                    item.update(
                        median=round(100 * median(v for e, v in valid), 2),
                        highest=round(100 * best, 2),
                        highest_epochs=[e for e, v in valid if v == best][:10],
                        latest_scored_epoch=valid[-1][0],
                        latest=round(100 * valid[-1][1], 2),
                    )
                row["measurements"].append(item)
            if include_text and not HIDDEN_PATH.search(prompt):
                row["prompt"] = prompt[:2048]
                # Keep the same noun on both sides. Never produce a dangling “photo of,”.
                plain = pattern.sub("", prompt).strip(" ,")
                plain = re.sub(r"\bof\s*,", "of a person,", plain, flags=re.I)
                plain = " ".join(plain.split())
                test = f"{trigger}, {plain}"
                if (
                    plain
                    and len(test) <= 2048
                    and not re.search(r"\b(of|a|an|the)\s*(?:[,.;]|$)", plain, re.I)
                ):
                    row["suggested_test"] = {
                        "trigger_prompt": test,
                        "class_prompt": plain,
                    }
            result.append(row)
        return dict(
            prompts=result,
            total=len(prompts),
            baseline=self._baseline(root, current, refs, data),
            preview_quality=(quality := preview_quality(current)),
            interpretation=("" if quality["conclusive"] else quality["note"] + " ")
            + "Points by prompt and fixed seed. A high untriggered score can indicate bleed. Different prompts or seeds confound comparisons. Retest suggested pairs on new seeds. This measures preview behavior, not training caption quality.",
        )
