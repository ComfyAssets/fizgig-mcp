"""compare_runs: read two LoRAs' training records, datasets and saved test pictures, read-only.

The rules live in matched_evidence.py. This module only collects evidence that already exists:
the recipe in each LoRA file, the run's training folder as it is today, and the pictures of a
full-quality test (scored here with the face helper) or the saved scores of an epoch comparison.
LoRAs are recognised in a test by the SHA-256 the test recorded, never by name.
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field

from .catalog import Handle, sha
from .client import Problem, digest
from .face_scoring import (
    MIN_FACE,
    PAD,
    Subject,
    check_names,
    helper_request,
    reference_photos,
    run_helper,
    scored_row,
    scoring_roots,
)
from .jobs import check
from .matched_evidence import compare_evidence, pair_cells
from .render_scoring import (
    ROLE_PATTERN,
    ROLES,
    expected_role,
    person_name,
    role_problem,
)
from .run_training import filled, other_fields, read_dataset, recipe_fields
from .run_triggers import prompt_keys, run_triggers, trigger_fields
from .suites import paired_results

FULL_QUALITY, EPOCHS = "full_quality", "royale"
LIMITS = (
    "Only cells with the same prompt, seed and expected people are compared; every other one is "
    "listed in unmatched. Prompts are the same when their text is, after each run's own recorded "
    "trigger word is replaced at its place. Datasets are read as they are today, and removed files "
    "or edits that keep an old date cannot be seen. Model files are compared by name. "
    "Null and unknown mean the evidence is missing, never that it matches. Similarity scores "
    "do not judge skin, hair, age or prompt following."
)


# -- full-quality tests


def candidate(rows, source):
    found = next((x for x in rows if x.get("sha256") == source), None)
    check(found, "One LoRA was not rendered in the experiment given for it.")
    return found


def intact(store, name):
    try:
        store.read_image(name)
    except (Problem, TypeError):
        return False
    return True


def render_cells(store, plan, record_, source, key, given):
    """One LoRA's planned pictures. key digests a prompt; given maps a P label to its role."""
    lora = candidate(plan["loras"], source)["lora"]
    prompts = {p["prompt"]: p for p in plan["prompts"]}
    done = {r["render"]: r for r in record_.get("results", [])}
    cells = []
    for case in plan["cases"]:
        if case["lora"] != lora:
            continue
        row, prompt = done.get(case["render"], case), prompts[case["prompt"]]
        state = "not finished"
        if row.get("status") == "complete":
            state = "ok" if intact(store, row.get("sha256")) else "damaged"
        cells.append(
            dict(
                key=(key(prompt["text"]), case["seed"]),
                prompt=case["prompt"],
                label=prompt.get("label"),
                seed=case["seed"],
                role=given.get(case["prompt"], expected_role(prompt)),
                state=state,
                sha256=row.get("sha256"),
                metrics={},
                flags=[],
            )
        )
    return cells


def row_metrics(row, role, names):
    """A scored picture's metrics; an unreadable one keeps the metrics it should have had."""
    if role == "none":
        values = row["bleed"] if row else (None, None)
        return {("bleed", n): v for n, v in zip(names, values, strict=True)}
    values = row["scores"] if row else (None, None)
    metric = "likeness_together" if role == "both" else "likeness_alone"
    return {
        (metric, n): v
        for n, v in zip(names, values, strict=True)
        if role in ("both", n)
    }


def workflow(store, experiment_id):
    """A digest of the graph the test used, without the values a render fills in."""
    plan = store.get("plan", experiment_id.replace("exp-", "plan-", 1), True)
    binding = plan.get("binding") if plan else None
    secret = store.get("cfp", "cfp-" + binding[:24], True) if binding else None
    if not secret:
        return None
    slots = {tuple(v) for v in secret["profile"]["slots"].values()}
    graph = {
        key: [
            n["class_type"],
            {k: v for k, v in n["inputs"].items() if (key, k) not in slots},
        ]
        for key, n in secret["profile"]["graph"].items()
    }
    return digest([graph, secret["profile"]["slots"]])


def render_settings(store, experiment_id, plan):
    commit = plan.get("comfyui_commit")
    fields = {k: plan.get(k) for k in ("width", "height", "strength", "negative")}
    return fields | dict(
        workflow=workflow(store, experiment_id),
        comfyui_version=plan.get("comfyui_version"),
        comfyui_commit=None if commit == "unknown" else commit,
        # Uncommitted changes are only known to exist, not what they are.
        comfyui_changes="none" if plan.get("comfyui_dirty") is False else None,
    )


# -- epoch comparisons


def epoch_cells(store, plan, record_, source, key):
    """One epoch's saved scores, a cell per scene: its triggered and plain picture together."""
    epoch = candidate(plan["candidates"], source)["epoch"]
    index = [c["epoch"] for c in plan["candidates"]].index(epoch)
    batches = record_.get("batches", [])
    scored = paired_results(record_)
    cells = []
    for n in range(0, len(plan["cases"]) - 1, 2):
        case, plain = plan["cases"][n], plan["cases"][n + 1]
        state, metrics = "not finished", {}
        if len(batches) > n + 1:
            shas = [b["images"][index]["sha256"] for b in batches[n : n + 2]]
            state = "ok" if all(intact(store, x) for x in shas) else "damaged"
            row = scored[n // 2]["scores"][index]
            metrics = {
                ("triggered_likeness", None): row["trigger"],
                ("plain_likeness", None): row["plain"],
                ("separation", None): row["separation"],
            }
        company = case.get("scene") == "company"  # several faces: never scored
        cells.append(
            dict(
                key=(key(case["prompt"], plain["prompt"]), plain["seed"]),
                prompt=f"pair {n // 2 + 1}",
                label=case.get("scene", "custom"),
                seed=plain["seed"],
                role="skip" if company else "one person",
                state=state,
                metrics=metrics,
                flags=[],
            )
        )
    return cells


def epoch_settings(plan):
    choices = plan.get("model_choices")
    return dict(
        family=plan.get("family"),
        width=plan.get("width"),
        height=plan.get("height"),
        model_settings=plan.get("render_settings"),
        model_choices=None if choices is None else dict(digest=digest(choices)),
        fizgig_version=None,  # the saved test does not record it
    )


def epoch_scoring(store, plan, record_):
    labels = {b.get("embedder") for b in record_.get("batches", [])}
    refs = [store.get("ref", h, True) for h in plan.get("references", [])]
    known = refs and all(r and r.get("stamp") for r in refs)
    label = next(iter(labels)) if len(labels) == 1 else None
    return dict(
        face_model=label if isinstance(label, str) and label.strip() else None,
        scoring_photos=digest(sorted(r["stamp"] for r in refs)) if known else None,
        suite=plan.get("suite", "custom"),
        suite_revision=plan.get("revision", "custom"),
    )


class RunCompare:
    """Workbench mixin: two LoRAs on evidence that matches (read-only)."""

    def compare_runs(
        self,
        checkpoint: Handle,
        compare_to: Handle,
        experiment_id: Handle | None = None,
        compare_experiment: Handle | None = None,
        subjects: Annotated[list[Subject], Field(min_length=2, max_length=2)]
        | None = None,
        render_roles: Annotated[
            list[Annotated[str, Field(pattern=ROLE_PATTERN)]], Field(max_length=16)
        ]
        | None = None,
    ):
        """Compare two LoRA checkpoints, usually from two training runs, on matched evidence only. Read-only; nothing is rendered. Lists which effective training settings (from the LoRA files), dataset files, render settings and scoring settings match, differ or are unknown. experiment_id: a finished test that rendered checkpoint; compare_experiment: the one that rendered compare_to (default: the same test, the closest match). Both must be full-quality tests or both epoch comparisons (compare_epochs, plan_evaluation). Only pictures with the same prompt (each run's own recorded trigger word may differ; with two people, give subjects in the order of their triggers), seed and expected people are compared, with sample counts, mean, median, standard deviation, paired differences (current minus reference) and trade-offs; the rest are listed in unmatched. subjects: two {name, references} as in score_two_subjects, needed to score full-quality pictures (CPU); render_roles replaces the planned roles by prompt position of experiment_id. It reports an observed difference, never a cause."""
        return self._compare_runs(
            checkpoint,
            compare_to,
            experiment_id,
            compare_experiment,
            subjects,
            render_roles,
        )

    def _compare_runs(
        self,
        checkpoint,
        compare_to,
        experiment_id=None,
        compare_experiment=None,
        subjects=None,
        render_roles=None,
        *,
        cache=None,
    ):
        check(
            compare_experiment is None or experiment_id is not None,
            "compare_experiment needs an experiment_id.",
        )
        check(
            experiment_id is not None or (subjects is None and render_roles is None),
            "subjects and render_roles need an experiment_id.",
        )
        if cache is None:
            cache = dict(sha={}, trained={}, dataset={})

        def cached_sha(key):
            if key not in cache["sha"]:
                cache["sha"][key] = sha(self.resolve(key))
            return cache["sha"][key]

        def cached_trained(key):
            if key not in cache["trained"]:
                cache["trained"][key] = self.training_record(key)
            return cache["trained"][key]

        sources = [cached_sha(x) for x in (checkpoint, compare_to)]
        check(sources[0] != sources[1], "Choose two different LoRAs.")
        experiments = [experiment_id, compare_experiment or experiment_id]
        tests = dict(kind=None, sides=[self.no_test(), self.no_test()])
        trained = [cached_trained(x) for x in (checkpoint, compare_to)]
        if experiment_id is not None:
            words = [run_triggers(meta, values) for meta, values, _ in trained]
            keys = prompt_keys(*words, ordered=subjects is not None)
            tests = self.test_sides(experiments, sources, render_roles, keys)
        if subjects is not None:
            self.score_matched(tests, subjects)
        others = other_fields(*(meta for meta, _, _ in trained))
        sides = [
            dict(
                training=recipe_fields(meta) | trigger_fields(meta, values) | other,
                dataset=read_dataset(folder, values, meta, cached=cache["dataset"]),
                **test,
            )
            for (meta, values, folder), other, test in zip(
                trained, others, tests["sides"], strict=True
            )
        ]
        result = compare_evidence(*sides)
        return dict(
            current=dict(checkpoint=checkpoint, experiment_id=experiments[0]),
            reference=dict(checkpoint=compare_to, experiment_id=experiments[1]),
            test=tests["kind"],
            same_experiment=experiment_id is not None
            and experiments[0] == experiments[1],
            **result,
            units="Difference is current minus reference, over matched pairs only. "
            + (
                "Points, 100 times the similarity."
                if tests["kind"] == EPOCHS
                else "Cosine similarities."
            ),
            interpretation=LIMITS,
        )

    # -- training

    def training_record(self, checkpoint):
        """(the file's metadata, the run's saved settings or {}, its training folder or None)."""
        path = self.resolve(checkpoint)
        meta = self.api("metadata", path=str(path))["meta"] or {}
        run, values, folder = self.store.get("ckpt", checkpoint)["run"], {}, None
        if run:
            try:
                current = self.history(run)[1]
                values = current.get("values")
                values = values if isinstance(values, dict) else {}
                raw = current.get("image_folder")
                folder = Path(raw) if isinstance(raw, str) and raw.strip() else None
            except Problem:
                pass  # the folder now belongs to a newer run: unknown, not an error
        return meta, values, folder

    # -- tests

    @staticmethod
    def no_test():
        return dict(cells=[], render={}, evaluation={})

    def test_sides(self, experiments, sources, roles, keys):
        records = [self.get_experiment(x) for x in experiments]
        kinds = {r["plan"].get("operation") for r in records}
        check(
            kinds <= {FULL_QUALITY, EPOCHS},
            "Choose full-quality tests or epoch comparisons. Compare strength sweeps with "
            "score_experiment and its reference_experiment.",
        )
        check(len(kinds) == 1, "Both experiments must be of the same kind.")
        kind = kinds.pop()
        check(
            roles is None or kind == FULL_QUALITY,
            "render_roles need a full-quality test.",
        )
        given = [{}, {}]
        if roles:
            given = self.given_roles([r["plan"] for r in records], roles, keys)
            if experiments[0] == experiments[1]:
                given[1] = given[0]
        sides = []
        for n, (key, r, source) in enumerate(
            zip(experiments, records, sources, strict=True)
        ):
            plan = r["plan"]
            if kind == FULL_QUALITY:
                side = dict(
                    cells=render_cells(self.store, plan, r, source, keys[n], given[n]),
                    render=render_settings(self.store, key, plan),
                    evaluation=dict(face_model=None),
                )
            else:
                side = dict(
                    cells=epoch_cells(self.store, plan, r, source, keys[n]),
                    render=epoch_settings(plan),
                    evaluation=epoch_scoring(self.store, plan, r),
                )
            sides.append(side)
        if kind == FULL_QUALITY:
            fixed = [r["plan"].get("settings") for r in records]
            if all(isinstance(x, dict) for x in fixed):
                for side, extra in zip(sides, filled(*fixed), strict=True):
                    side["render"] |= extra
            else:
                for side in sides:
                    side["render"]["profile_settings"] = None
        return dict(kind=kind, sides=sides)

    @staticmethod
    def given_roles(plans, roles, keys):
        """The caller's roles by P label for each test: by position in the first, by the same
        prompt in the other."""
        prompts = plans[0]["prompts"]
        check(
            len(roles) == len(prompts),
            f"render_roles needs one role for each of the test's {len(prompts)} prompts.",
        )
        for role in roles:
            problem = role_problem(role)
            check(not problem, problem)
        by_text = {
            keys[0](p["text"]): role for p, role in zip(prompts, roles, strict=True)
        }
        return [
            {p["prompt"]: role for p, role in zip(prompts, roles, strict=True)},
            {
                p["prompt"]: by_text[keys[1](p["text"])]
                for p in plans[1]["prompts"]
                if keys[1](p["text"]) in by_text
            },
        ]

    def score_matched(self, tests, subjects):
        """Score the matched pictures of both sides in one helper run, so one face model, one
        set of reference photos and one crop apply to all of them."""
        check(tests["kind"] == FULL_QUALITY, "subjects need a full-quality test.")
        subjects = [
            Subject.model_validate(s) if isinstance(s, dict) else s for s in subjects
        ]
        check_names(subjects)
        names = [s.name for s in subjects]
        check(
            all(map(person_name, names)),
            "Subject names cannot be role words such as both, none or skip.",
        )
        matched, _ = pair_cells(*(s["cells"] for s in tests["sides"]))
        if not matched:
            return
        for a, _ in matched:
            check(
                a["role"] in ROLES or a["role"] in names,
                f'Role "{a["role"]}" names neither subject. Use the names from the plan '
                "for the subjects, or give render_roles.",
            )
        refs = reference_photos(subjects, scoring_roots(self.libraries, self.photos))
        chosen = {
            f"{side}{n}": cell
            for n, pair in enumerate(matched)
            for side, cell in zip("ab", pair, strict=True)
        }
        pictures = [
            (key, self.store.root / (cell["sha256"] + ".png"))
            for key, cell in chosen.items()
        ]
        reply = run_helper(helper_request(refs, pictures), len(pictures))
        limits = reply["thresholds"]
        for key, cell in chosen.items():
            row = scored_row(cell["role"], names, reply["images"].get(key), limits)
            cell["metrics"] = row_metrics(row, cell["role"], names)
            cell["flags"] = row["flags"] if row else ["unreadable"]
        for side in tests["sides"]:
            side["evaluation"] = dict(
                face_model="adaface", **limits, crop_margin=PAD, smallest_face=MIN_FACE
            )
