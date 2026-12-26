"""Frozen prompt sets. A revision changes if any scene, role, or seed changes."""

import re
from statistics import median
from typing import Annotated, Literal

from pydantic import Field

from .catalog import Handle
from .client import digest
from .jobs import Dimension, check
from .studio import shared_embedder

SceneSet = Literal["portrait-v1", "control-v1", "confirmation-v1"]
EpochNumber = Annotated[int, Field(ge=1, le=999999)]
Minutes = Annotated[int, Field(ge=1, le=120)]

# Every row has a fresh seed and exactly one plain and triggered version.
SUITES = {
    "portrait-v1": [
        (
            "neutral",
            8123,
            "a person facing the camera in soft window light against a plain wall",
            "Face detail, natural skin and frontal pose",
        ),
        (
            "wardrobe",
            9157,
            "a person wearing a yellow raincoat on a rainy street, head and shoulders",
            "Yellow coat, outdoor setting and identity preservation",
        ),
    ],
    "control-v1": [
        (
            "hair",
            4889,
            "a person with short silver curls wearing a navy shirt, studio portrait",
            "Requested hair and clothing versus training appearance",
        ),
        (
            "expression",
            6101,
            "a person laughing in three-quarter view at sunset, warm side lighting",
            "Expression, head angle and face artifacts",
        ),
        (
            "company",
            7213,
            "a person in a green jacket in the foreground, a second adult wearing red in the background",
            "Two distinct faces, correct clothing and any identity leakage",
        ),
    ],
    "confirmation-v1": [
        (
            "novel-scene",
            16381,
            "a person wearing a white linen jacket at a seaside cafe, candid chest-up photo",
            "Identity, jacket, setting and texture",
        ),
        (
            "motion",
            28703,
            "a person turning toward the camera while walking through a bookstore, smiling",
            "Pose, expression, surroundings and facial detail",
        ),
        (
            "low-light",
            49331,
            "a person in a blue scarf at a train station at night, neon rim lighting, close portrait",
            "Scarf, lighting, highlights and facial artifacts",
        ),
    ],
}


def snapshots(record):
    return [x["sha256"] for b in record.get("batches", []) for x in b["images"]]


def cases_for(suite, trigger):
    return [
        dict(
            scene=name,
            seed=seed,
            role=role,
            prompt=f"{trigger}, {plain}" if role == "trigger" else plain,
            review=review,
        )
        for name, seed, plain, review in SUITES[suite]
        for role in ("trigger", "class")
    ]


def trigger_for(api, path, owner):
    return recorded_trigger(api("metadata", path=str(path))["meta"] or {}, owner)


def recorded_trigger(metadata, owner):
    """The word a LoRA answers to: its own record first, else its run's form. A search asks this
    before it trains, with the phrase the launch would record."""
    trigger = (
        str(
            metadata.get("modelspec.trigger_phrase")
            or metadata.get("ss_trigger_word")
            or (owner.get("values") or {}).get("CAPTION_TRIGGER_WORD")
            or ""
        )
        .strip()
        .strip(",")
        .strip()
    )
    check(
        trigger
        and trigger.lower() != "trigger_word"
        and len(trigger) <= 256
        and not re.search(r"[\r\n/\\]", trigger),
        "No usable trigger for this identity comparison.",
    )
    return trigger


def paired_results(record):
    """Keep the per-scene deltas, including missing values and reversals."""
    batches = record.get("batches", [])
    scenes = []
    for idx in range(0, len(batches) - 1, 2):
        on, off = batches[idx : idx + 2]
        check(
            on["role"] == "trigger"
            and off["role"] == "class"
            and on["seed"] == off["seed"],
            "Inconsistent pair.",
        )
        values = []
        for a, b in zip(on["images"], off["images"], strict=True):
            check(a["epoch"] == b["epoch"], "Epoch mismatch.")
            delta = None
            if shared_embedder((on, off)) and None not in (
                a["points"],
                b["points"],
            ):
                delta = round(a["points"] - b["points"], 3)
            values.append(
                dict(
                    epoch=a["epoch"],
                    trigger=a["points"],
                    plain=b["points"],
                    separation=delta,
                )
            )
        scenes.append(
            dict(
                scene=on.get("scene", "custom"),
                seed=on["seed"],
                review=on.get("review", "Review prompt adherence and artifacts"),
                scores=values,
            )
        )
    # Similarity is not detector confidence. A large drop can be genuine
    # prompt control or a different face. Never discard a pair on this signal.
    for number, scene in enumerate(scenes, 1):
        scene["pair"] = number
        scene["batches"] = [2 * number - 1, 2 * number]
        flags = scene["review_flags"] = []
        if scene["scene"] == "company":
            flags.append("multiple_subjects")
            continue
        for i, row in enumerate(scene["scores"]):
            if row["separation"] is None:
                flags.append(f"epoch_{row['epoch']}_unscored")
                continue
            for role in ("trigger", "plain"):
                peers = [
                    other["scores"][i][role]
                    for other in scenes
                    if other is not scene
                    and other["scene"] != "company"
                    and other["scores"][i]["separation"] is not None
                ]
                if len(peers) >= 2 and median(peers) - row[role] >= 30:
                    flags.append(f"epoch_{row['epoch']}_{role}_drop")
    return scenes


def trigger_tests():
    """What plan_trigger_test renders and the rules it judges by."""
    from .flexibility import DEFAULT_SCENES, DEFAULT_SEEDS, FLEXIBLE, REVISION
    from .trigger_score import criteria
    from .trigger_test import MAX_RENDERS

    return dict(
        tool="plan_trigger_test",
        revision=REVISION,
        default_scenes=DEFAULT_SCENES,
        default_seeds=DEFAULT_SEEDS,
        flexibility={
            name: dict(prompt=text, review=look)
            for name, (text, look, _) in FLEXIBLE.items()
        },
        maximum_renders=MAX_RENDERS,
        criteria={stage: criteria(stage, "screen") for stage in ("early", "late")},
        acceptance=criteria("late", "accept"),
    )


class SuiteTools:
    def list_evaluation_suites(self):
        """List versioned prompt pairs, frozen seeds and visual review criteria, plus the scenes and pass rules of plan_trigger_test. Does not contact Fizgig."""
        return {
            "suites": [
                dict(
                    suite=name,
                    revision=digest(rows),
                    cases=cases_for(name, "[trigger]"),
                    renders_per_epoch=len(rows) * 2,
                    maximum_epochs=24 // (len(rows) * 2),
                )
                for name, rows in SUITES.items()
            ],
            "trigger_tests": trigger_tests(),
        }

    def plan_evaluation(
        self,
        run: Handle,
        suite: SceneSet = "portrait-v1",
        first: EpochNumber | None = None,
        last: EpochNumber | None = None,
        limit: Annotated[int, Field(ge=2, le=6)] = 4,
        starred: bool = False,
        width: Dimension = 768,
        height: Dimension = 768,
        minutes: Minutes = 30,
    ):
        """Preview a repeatable Royale suite. Keep confirmation-v1 for finalist retests. Minutes limits new batch starts."""
        return self.preview(
            dict(
                operation="royale",
                run=run,
                suite=suite,
                first=first,
                last=last,
                limit=limit,
                starred=starred,
                width=width,
                height=height,
                minutes=minutes,
            )
        )

    def plan_finalists(
        self,
        experiment_id: Handle,
        epochs: Annotated[list[EpochNumber], Field(min_length=2, max_length=2)]
        | None = None,
        minutes: Minutes = 30,
    ):
        """Preview 12 held-out renders on two original candidates. Defaults to the best worst-case separation and highest likeness among remaining candidates."""
        record = self.get_experiment(experiment_id)
        p = record["plan"]
        check(
            p["operation"] == "royale" and record["state"] == "complete",
            "Choose a completed Royale comparison.",
        )
        check(p.get("suite") != "confirmation-v1", "Use an independent screening run.")
        check(
            not self.store.damaged(snapshots(record)),
            "Snapshot missing or corrupt. Re-run before selecting finalists.",
        )
        scenes = paired_results(record)
        valid = []
        check(shared_embedder(record["batches"]), "Inconsistent face models.")
        for i, c in enumerate(p["candidates"]):
            rows = [s["scores"][i] for s in scenes if s["scene"] != "company"]
            if rows and all(x["separation"] is not None for x in rows):
                valid.append(
                    (
                        c["epoch"],
                        min(x["separation"] for x in rows),
                        sum(x["trigger"] for x in rows) / len(rows),
                    )
                )
        check(
            len(valid) >= 2, "Fewer than two comparable candidates. Review the images."
        )
        if epochs is None:
            first = max(valid, key=lambda x: (x[1], x[2]))
            other = max((x for x in valid if x != first), key=lambda x: (x[2], x[1]))
            chosen = [first[0], other[0]]
            reason = "Highest minimum separation across single-person tests, plus the highest triggered mean among the remaining epochs. Earlier epoch breaks exact ties."
        else:
            chosen = epochs
            reason = "Explicitly selected from the verified screening results."
        check(
            len(set(chosen)) == 2 and set(chosen) <= {x[0] for x in valid},
            "Choose two distinct measured candidates.",
        )
        return self.preview(
            dict(
                operation="royale",
                run=p["run"],
                suite="confirmation-v1",
                first=min(chosen),
                last=max(chosen),
                limit=2,
                starred=False,
                width=p["width"],
                height=p["height"],
                minutes=minutes,
                screening_id=experiment_id,
                selection_reason=reason,
            )
        )

    def validate_screening(self, plan):
        screening = self.get_experiment(plan["screening_id"])
        check(
            not self.store.damaged(snapshots(screening)),
            "Snapshot missing or corrupt. Re-run before selecting finalists.",
        )
        previous = screening["plan"]
        check(
            previous.get("render_settings", plan["render_settings"])
            == plan["render_settings"],
            "Screening settings changed.",
        )
        if "model_choices" in previous:
            check(
                previous["model_choices"] == plan["model_choices"],
                "Screening model choices changed.",
            )
        else:
            plan["effects"].append(
                "Legacy screening lacks recorded model choices and INT8. Historical parity is unverified."
            )
        original = {x["epoch"]: x["sha256"] for x in previous["candidates"]}
        check(
            all(original.get(x["epoch"]) == x["sha256"] for x in plan["candidates"]),
            "Finalist files changed.",
        )

        def anchors(record):
            return [self.store.get("ref", h)["stamp"] for h in record["references"]]

        check(anchors(previous) == anchors(plan), "Training reference set changed.")
        seeds = {x["seed"] for x in previous["cases"]}
        prompts = {x["prompt"].casefold().strip() for x in previous["cases"]}
        check(
            all(
                x["seed"] not in seeds and x["prompt"].casefold().strip() not in prompts
                for x in plan["cases"]
            ),
            "Confirmation inputs overlap the screening run.",
        )
