"""Preview one bounded test of likeness, bleed and overfitting for one or two checkpoints."""

import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from .caption_files import collect, eligible, safe_folder
from .catalog import Handle, sha
from .client import Problem, digest
from .flexibility import (
    ACCEPT_SEEDS,
    BLEED,
    DEFAULT_SCENES,
    DEFAULT_SEEDS,
    FLEXIBLE,
    GROUP,
    ORDER,
    PORTRAIT,
    REVISION,
    group_prompts,
    scene_text,
    seen_in_training,
    with_article,
)
from .jobs import Dimension, Prompt, Seed, check
from .studio_compare import required_blocks
from .suites import trigger_for
from .training_compare import settings
from .trigger_score import Stage, criteria

OPERATION = "trigger_test"
MAX_RENDERS = 64
MAX_REVIEWED = 40  # images one review set can hold
BASE = "base"
Scene = Literal[
    "person",
    "class",
    "clothing",
    "hair",
    "lighting",
    "style",
    "clothing_alt",
    "hair_alt",
    "lighting_alt",
    "style_alt",
    "group",
]
Purpose = Literal["screen", "accept"]
Strength = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]
Variant = Annotated[dict[str, Strength], Field(min_length=1, max_length=256)]
ClassWord = Annotated[str, Field(min_length=1, max_length=40)]


def clean_class(word):
    word = re.sub(r"^(?:an?|the)\s+", "", word.strip(), flags=re.I)
    check(
        re.fullmatch(r"[A-Za-z][A-Za-z -]{0,39}", word),
        "class_word must be a plain noun such as woman.",
    )
    return word


def epoch_of(path):
    found = re.search(r"-(\d{6})$", path.stem)
    return int(found[1]) if found else None


def build_cases(candidates, scenes, seeds, variants, class_word, portrait, group):
    cases = []
    for index, candidate in enumerate(candidates):
        trigger = candidate["trigger"]
        for scene in scenes:
            if scene == GROUP:
                prompts = group_prompts(trigger, class_word, group)
            else:
                plain = scene_text(scene, class_word, portrait)
                prompts = {"trigger": f"{trigger}, {plain}"}
                if scene in BLEED:
                    prompts["class"] = plain
            for text in prompts.values():
                check(len(text) <= 2048, "The scene text is too long.")
            plain = prompts.get("class") or prompts["trigger"].partition(", ")[2]
            check(
                not re.search(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", plain, re.I),
                "The trigger also appears in the plain scene text. Change class_word or the scene.",
            )
            cases += [
                dict(
                    candidate=index,
                    scene=scene,
                    seed=seed,
                    role=role,
                    variant=label,
                    prompt=text,
                )
                for seed in seeds
                for role, text in prompts.items()
                for label in variants
            ]
    return cases


def is_person(class_word):
    """The class scene would repeat the person scene."""
    return (class_word or "").casefold() == "person"


def chosen_scenes(scenes, class_word):
    check(len(set(scenes)) == len(scenes), "Choose each scene once.")
    skip = {"class"} if is_person(class_word) else set()
    return [s for s in ORDER if s in scenes and s not in skip]


class TriggerTest:
    def plan_trigger_test(
        self,
        checkpoints: Annotated[list[Handle], Field(min_length=1, max_length=2)]
        | None = None,
        class_word: ClassWord | None = None,
        scenes: Annotated[list[Scene], Field(min_length=1, max_length=11)]
        | None = None,
        seeds: Annotated[list[Seed], Field(min_length=2, max_length=3)] | None = None,
        variants: Annotated[list[Variant], Field(min_length=1, max_length=2)]
        | None = None,
        hypothesis: Handle | None = None,
        scene_from: Handle | None = None,
        group_scene: Prompt | None = None,
        purpose: Purpose = "screen",
        stage: Stage | None = None,
        width: Dimension = 768,
        height: Dimension = 768,
    ):
        """Preview one test of likeness, bleed and overfitting for one checkpoint or two to compare. Never renders. Bleed scenes pair the trigger with "a person" and the class word (the run's DOP class by default); flexibility scenes change clothing, hair, lighting and style. Each image also gets a base control with every block at 0. Default 32 renders per checkpoint, at most 64 per plan. Pass up to two block variants, or a hypothesis from recommend_adjustments for its cheapest confirming test. scene_from reuses the scene of a saved sweep. purpose="accept" judges one final candidate on fresh seeds, adds the likeness rule and needs a person's answers. The group scene is optional and report only. Show the render count, prompts and criteria, run it once with run_experiment after approval, then read score_experiment."""
        saved = None
        if hypothesis:
            check(
                not (checkpoints or variants) and purpose == "screen",
                "A hypothesis already names its checkpoint and blocks. Omit checkpoints, variants and purpose.",
            )
            saved = self.load_hypothesis(hypothesis)
            checkpoints = [saved["checkpoint"]]
            variants = [dict.fromkeys(saved["blocks"], saved["strength"])]
        check(checkpoints, "Choose one or two checkpoints, or a hypothesis.")
        check(
            len(set(checkpoints)) == len(checkpoints), "Choose different checkpoints."
        )
        seeds = seeds or (ACCEPT_SEEDS if purpose == "accept" else DEFAULT_SEEDS)
        check(len(set(seeds)) == len(seeds), "Use different seeds.")
        runs = [self.training_run(key) for key in checkpoints]
        class_word = self.class_word(class_word, runs)
        if saved and not scenes:
            scenes = ["person" if is_person(class_word or "person") else "class"]
        scenes = list(scenes or DEFAULT_SCENES)
        check(
            class_word or set(scenes) == {"person"},
            "No active DOP class in the run history. Pass class_word, such as woman.",
        )
        check(
            not group_scene or GROUP in scenes,
            "group_scene needs the group scene in scenes.",
        )
        scenes = chosen_scenes(scenes, class_word)
        check(
            scenes,
            "With the class word person, the class scene repeats the person scene. Choose the person scene.",
        )
        blocks = self.test_blocks(checkpoints[0])
        labels = self.test_variants(variants or [], blocks)
        candidates = [
            self.test_candidate(key, run, stage, purpose)
            for key, run in zip(checkpoints, runs, strict=True)
        ]
        check_acceptance(purpose, candidates, scenes, labels, class_word)
        cases = build_cases(
            candidates,
            scenes,
            seeds,
            labels,
            class_word,
            self.portrait(scene_from, class_word),
            group_scene,
        )
        check_size(cases, scenes)
        return self.preview(
            dict(
                operation=OPERATION,
                checkpoint=checkpoints[0],
                references=candidates[0]["references"],
                candidates=candidates,
                purpose=purpose,
                class_word=class_word,
                scenes=scenes,
                scene_revision=REVISION,
                scene_source=scene_from or "built-in",
                seeds=list(seeds),
                variants=labels,
                judged="A" if purpose == "accept" and "A" in labels else "original",
                hypothesis=saved,
                cases=cases,
                width=width,
                height=height,
                seen_in_training=self.trained_scenes(runs, scenes),
            )
        )

    def training_run(self, checkpoint):
        self.resolve(checkpoint)
        run = self.store.get("ckpt", checkpoint)["run"]
        check(run, "Choose a training run checkpoint with three training photos.")
        return self.history(run)[1]

    def class_word(self, given, runs):
        if given:
            return clean_class(given)
        words = [
            clean_class(run["values"]["FAMILY_DOP_CLASS"])
            if settings(run)["dop_setup"] == "configured"
            else None
            for run in runs
        ]
        return words[0] if len({(w or "").casefold() for w in words}) == 1 else None

    def test_blocks(self, checkpoint):
        info = self.inspect_lora(checkpoint)
        check(
            info["can_compare"],
            "Studio comparisons require a supported still-image LoRA.",
        )
        return [b["id"] for g in info["layout"]["groups"] for b in g["blocks"]]

    @staticmethod
    def test_variants(variants, blocks):
        changes = [{k: float(v) + 0.0 for k, v in row.items()} for row in variants]
        check(
            all(v != 1 for row in changes for v in row.values()),
            "Omit blocks that stay at strength 1.0.",
        )
        check(len(set(map(digest, changes))) == len(changes), "Use distinct variants.")
        check(
            all(set(row) <= set(blocks) for row in changes),
            "Unknown block ID. Check inspect_lora.",
        )
        base = dict.fromkeys(blocks, 0.0)
        check(base not in changes, "The base control is always included.")
        return {BASE: base, **dict(zip("AB", changes, strict=False))}

    def test_candidate(self, key, run, stage, purpose):
        path = self.resolve(key)
        references = list(self.gallery(key))
        check(
            len(references) == 3,
            "Select three training photos in Fizgig's Samples gallery first.",
        )
        epoch = epoch_of(path)
        return dict(
            checkpoint=key,
            references=references,
            run=self.store.get("ckpt", key)["run"],
            epoch=epoch,
            trigger=trigger_for(self.api, path, run),
            criteria=criteria(stage or self.stage_of(key, epoch), purpose),
        )

    def stage_of(self, checkpoint, epoch):
        """Early means the first half of the epochs this run has saved. A final file is late."""
        run = self.store.get("ckpt", checkpoint)["run"]
        root, name = self.root(run, None)
        items = self.api("checkpoints", dir=str(root), run=name)["items"]
        known = [
            e
            for x in items
            if x.get("kind") == "lora"
            and (not name or x.get("run") == name)
            and Path(x["path"]).parent == root
            and (e := epoch_of(Path(x["path"]))) is not None
        ]
        early = epoch is not None and known and epoch <= max(known) / 2
        return "early" if early else "late"

    def portrait(self, scene_from, class_word):
        """The bleed scene with {who} in place of its subject."""
        if not scene_from:
            return PORTRAIT
        plan = self.get_experiment(scene_from)["plan"]
        text = plan.get("class_prompt") or ""
        subjects = ["a person"] + ([with_article(class_word)] if class_word else [])
        for who in subjects:
            found = re.match(re.escape(who) + r"(?=[ ,])", text, re.I)
            if plan["operation"] == "sweep" and found:
                return "{who}" + text[found.end() :]
        raise Problem(
            'scene_from must be a sweep whose plain prompt starts with "a person" or the class word.'
        )

    def trained_scenes(self, runs, scenes):
        """Flexibility scenes whose feature a training caption already names. Counts only."""
        texts = []
        for folder in {str(run.get("image_folder") or "") for run in runs}:
            if not folder or not safe_folder(Path(folder)):
                continue
            try:
                texts += collect(eligible(Path(folder)), False)[2]
            except (OSError, ValueError):
                continue
        return seen_in_training(scenes, texts)

    def prepare_trigger(self, args):
        """Check every checkpoint and reference again. Runs at preview and before launch."""
        candidates, infos = [], []
        for c in args["candidates"]:
            path = self.resolve(c["checkpoint"])
            self.resolve_refs(c)
            infos.append(self.inspect_lora(c["checkpoint"]))
            candidates.append(
                dict(
                    c,
                    source_sha256=sha(path),
                    training_references=True,
                    training_baseline=self.training_baseline(c["checkpoint"]),
                )
            )
        family, layout = infos[0]["family"], infos[0]["layout"]
        check(
            all(i["family"] == family for i in infos),
            "Compare checkpoints of one model family.",
        )
        ids = [b["id"] for g in layout["groups"] for b in g["blocks"]]
        check(
            required_blocks(args) <= set(ids)
            and set(args["variants"][BASE]) == set(ids),
            "Studio's blocks changed. Preview again.",
        )
        check(
            all(str(args[k]) in layout["sizes"] for k in ("width", "height")),
            "Unsupported Studio dimensions.",
        )
        prefs = self.api("prefs")
        renders = 2 * len(args["cases"])
        self.store.space(renders * args["width"] * args["height"] * 4)
        result = dict(
            args,
            candidates=candidates,
            source_sha256=candidates[0]["source_sha256"],
            training_baseline=candidates[0]["training_baseline"],
            training_references=True,
            family=family,
            gpu=True,
            images_sent=False,
            base="Fizgig preferences",
            sampler="upstream default",
            block_ids=ids,
            renders=renders,
            baseline="Original LoRA at 1.0",
            variant="Unspecified blocks at 1.0, donor off",
            fast=True,
            turbo=False,
            has_layout=True,
            settings={k: v for k, v in layout.items() if k not in ("groups", "sizes")},
            render_settings=digest([layout, prefs["models"]]),
            model_choices=self.model_choices(family, prefs),
            effects=effects(args, renders, prefs["studio_autosave"].get(family)),
        )
        return self.bound(result, layout, prefs)


def check_size(cases, scenes):
    renders = 2 * len(cases)
    check(
        renders <= MAX_RENDERS,
        f"This test needs {renders} renders and a plan may use {MAX_RENDERS}. Use fewer checkpoints, scenes, seeds or variants.",
    )
    panes = {
        (c["candidate"], c["scene"], c["seed"], v)
        for c in cases
        if c["scene"] in FLEXIBLE
        for v in (c["variant"], "original")
    }
    check(
        len(panes) <= MAX_REVIEWED,
        f"More than {MAX_REVIEWED} flexibility images to review. Use fewer scenes or seeds.",
    )


def check_acceptance(purpose, candidates, scenes, variants, class_word):
    if purpose != "accept":
        return
    check(len(candidates) == 1, "Accept one checkpoint at a time.")
    check(len(variants) <= 2, "Accept one block variant at a time.")
    needed = chosen_scenes(list(BLEED), class_word)
    check(
        set(needed) <= set(scenes) and sum(s in FLEXIBLE for s in scenes) >= 4,
        "Acceptance needs both bleed scenes and at least four flexibility scenes.",
    )


def effects(args, renders, autosave):
    found = [
        f"Renders {renders} images: {len(args['cases'])} pairs, original against changed blocks.",
        "Loads Studio once per checkpoint, replaces the shared display and can unload captions.",
        "Saves every image locally and scores it against the three training photos. Nothing is retried.",
        "The base control sets every block to 0. It is not proof of an unloaded LoRA.",
        "Scoring writes a private feedback packet when the test has images to judge.",
    ]
    if GROUP in args["scenes"]:
        found.append("The group scene is report only. The scorer reads one face.")
    if autosave:
        found.append("Fizgig Save every render is enabled and writes additional files.")
    return found
