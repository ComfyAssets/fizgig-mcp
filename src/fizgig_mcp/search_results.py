"""get_search: a search's progress and, given picture tests, what its trials show.

Each finished trial is compared with the baseline by compare_runs, on exactly the pictures the
approved benchmark (or holdout) names. Whatever does not match is listed with its reason and never
ranked. The rules are in search_facts.py. The reply keeps three things apart: observations are
measured, interpretations follow from the rules, hypotheses still need a test.
"""

from typing import Annotated, Literal

from pydantic import Field

from .catalog import sha
from .client import Problem
from .face_scoring import Subject
from .jobs import check
from .render_scoring import ROLE_PATTERN
from .search_facts import (
    MAX_TRIALS,
    RENDERED,
    SearchHandle,
    best_supported,
    cells,
    evidence_problems,
    gain,
    standing,
    wanted_rows,
)

ExperimentHandle = Annotated[str, Field(pattern=r"^exp-[a-f0-9]{32}$")]
MEANING = {
    "supported": "Better than the baseline on an objective, worse on none, within every limit.",
    "trade_off": "Better than the baseline on one objective and worse on another.",
    "worse": "Worse than the baseline on an objective and better on none.",
    "no_clear_difference": "The differences are no larger than their own spread.",
    "breaks_a_limit": "Loses more than a constraint allows.",
    "not_comparable": "No matched evidence, so it is not judged.",
}
RELATION = {
    "no_ranking": "The given tests do not allow a ranking. See each trial's problems.",
    "none": "No trial is supported over the baseline. Keep the baseline for now.",
    "one_candidate": "One trial is supported and no other supported trial beats it.",
    "tie": "Several trials are supported and the pictures do not tell them apart.",
    "trade_off": "Several trials are supported, and each leads on another objective. Which one "
    "is better depends on what matters more to you.",
}


class SearchResults:
    """Workbench mixin: read a search."""

    def get_search(
        self,
        search: SearchHandle,
        tests: Annotated[list[ExperimentHandle], Field(max_length=MAX_TRIALS)]
        | None = None,
        stage: Literal["benchmark", "holdout"] = "benchmark",
        subjects: Annotated[list[Subject], Field(min_length=2, max_length=2)]
        | None = None,
        render_roles: Annotated[
            list[Annotated[str, Field(pattern=ROLE_PATTERN)]], Field(max_length=16)
        ]
        | None = None,
    ):
        """Read a hyperparameter search: each trial's state, run, LoRA handle and GPU hours, the budget and what to do next. Starts nothing. With tests, finished full-quality tests or epoch comparisons that rendered the baseline and the trials, it compares every finished trial with the baseline on exactly the search's benchmark pictures and returns observations, interpretations (supported, trade_off, worse, no_clear_difference, breaks_a_limit or not_comparable), the best-supported candidates with ties, hypotheses and a held-out confirmation plan. stage="holdout" judges tests of the held-out pictures instead. subjects and render_roles as in compare_runs. It never picks a winner."""
        check(
            tests or not (subjects or render_roles),
            "subjects and render_roles need tests.",
        )
        record = self.store.get("srch", search)
        reply = dict(self.search_view(record), plan=record["plan"])
        if not tests:
            return reply
        check(len(set(tests)) == len(tests), "List each test once.")
        return dict(
            reply,
            results=self.search_results(record, tests, stage, subjects, render_roles),
        )

    def search_results(self, record, tests, stage, subjects, roles):
        plan = record["plan"]
        objectives, constraints = plan["objectives"], plan["constraints"]
        base = self.baseline_checkpoint(record)
        check(base, "The baseline has no finished, valid LoRA yet.")
        rendered = self.rendered(tests, cells(record[stage]))
        if roles:
            self.check_order([key for key, _, exact in rendered if exact])
        reference, ambiguous = None, None
        cache = dict(sha={}, trained={}, dataset={})
        try:  # one test of the baseline for all trials, or their gains cannot be compared
            base_sha = self.lora_sha(base)
            cache["sha"][base] = base_sha
            reference = only_test(rendered, base_sha, "the baseline")
        except Problem as e:
            ambiguous = e
        ours = [t for t in record["trials"] if t["trial"] and t["state"] == "finished"]
        observations, interpretations, gains = [], [], {}
        for trial in ours:
            seen = dict(trial=trial["trial"], checkpoint=trial["checkpoint"])
            try:
                if ambiguous:
                    raise ambiguous
                source = self.lora_sha(trial["checkpoint"])
                cache["sha"][trial["checkpoint"]] = source
                pair = only_test(rendered, source, "this trial"), reference
                found = self._compare_runs(
                    trial["checkpoint"], base, *pair, subjects, roles, cache=cache
                )
            except Problem as e:
                observations.append(dict(seen, metrics=[]))
                interpretations.append(judged(trial, "not_comparable", [str(e)]))
                continue
            observations.append(
                dict(
                    seen,
                    tests=list(pair),
                    matched_pictures=found["samples"]["matched"],
                    training_differences=found["training_differences"],
                    unknown=found["unknown"],
                    metrics=found["metrics"],
                )
            )
            goals = [*objectives, *constraints]
            if problems := evidence_problems(found, trial["changed"], goals):
                interpretations.append(judged(trial, "not_comparable", problems))
                continue
            name, broken = standing(found, objectives, constraints)
            interpretations.append(judged(trial, name, broken=broken))
            if name == "supported":
                gains[trial["trial"]] = {
                    (r["metric"], r.get("subject")): (
                        gain(r),
                        r["difference"]["standard_deviation"],
                    )
                    for goal in objectives
                    for r in wanted_rows(goal, found["metrics"])
                }
        best, relation = best_supported(gains)
        if interpretations and all(
            x["standing"] == "not_comparable" for x in interpretations
        ):
            relation = "no_ranking"
        return dict(
            stage=stage,
            baseline=base,
            observations=observations,
            interpretations=interpretations,
            best_supported=dict(
                trials=best, relation=relation, meaning=RELATION[relation]
            ),
            hypotheses=[self.hypothesis(plan, n) for n in best],
            confirmation=self.confirmation(record, best, base, stage),
            decision="Yours. No trial is promoted, and the saved form is unchanged.",
        )

    @staticmethod
    def baseline_checkpoint(record):
        if record["baseline"]:
            return record["baseline"]["checkpoint"]
        first = record["trials"][0]
        return first["checkpoint"] if first["state"] == "finished" else None

    def rendered(self, tests, wanted):
        """[(experiment, {SHA-256 of each LoRA it rendered}, whether it holds exactly wanted)]."""
        found = []
        for key in tests:
            plan = self.get_experiment(key)["plan"]
            check(
                plan.get("operation") in ("full_quality", "royale"),
                "Choose full-quality tests or epoch comparisons.",
            )
            texts = {p["prompt"]: p["text"] for p in plan.get("prompts") or []}
            held = {
                (texts.get(c["prompt"], c["prompt"]), c["seed"]) for c in plan["cases"]
            }
            rows = plan.get("loras") or plan.get("candidates") or []
            found.append((key, {r.get("sha256") for r in rows}, held == wanted))
        return found

    def check_order(self, tests):
        """Roles are given by prompt position, so every test must list the prompts alike."""
        plans = [self.get_experiment(key)["plan"] for key in tests]
        orders = {tuple(p["text"] for p in x.get("prompts") or []) for x in plans}
        check(
            len(orders) < 2,
            "render_roles go by prompt position, and these tests do not list the prompts in the "
            "same order. Render them in one order, or plan the tests with a role for each "
            "prompt.",
        )

    def lora_sha(self, checkpoint):
        return sha(self.resolve(checkpoint))

    @staticmethod
    def hypothesis(plan, number):
        trial = next(t for t in plan["trials"] if t["trial"] == number)
        changed = ", ".join(
            f"{r['label']} {r['before']} to {r['after']}" for r in trial["changes"]
        )
        return dict(
            trial=number,
            claim=f"On this dataset, changing {changed} improves the objectives.",
            untested="One training per setting, with one training seed.",
            refuted_if="The gain disappears on the held-out pictures or with another training "
            "seed.",
        )

    @staticmethod
    def confirmation(record, best, base, stage):
        """What would confirm the candidates. Nothing of it is started here."""
        if not best:
            return None
        chosen = [t["checkpoint"] for t in record["trials"] if t["trial"] in best]
        seed = record["plan"]["training_seed"]
        repeat = (
            "Then train the baseline and one candidate again with another training seed (not "
            f"{seed}) and compare them the same way: plan_training_settings and "
            "plan_training_start, each approved on its own."
        )
        if stage == "holdout":
            return dict(steps=[repeat])
        pictures = record["plan"]["objectives"][0]["metric"] in RENDERED
        tool = "plan_full_quality_test" if pictures else "compare_epochs"
        return dict(
            checkpoints=[base, *chosen],
            prompts=record["holdout"]["prompts"],
            seeds=record["holdout"]["seeds"],
            steps=[
                f"Test these LoRAs with {tool} on exactly these prompts and seeds, with the "
                "settings of the benchmark test.",
                'Call get_search with those tests and stage="holdout".',
                repeat,
            ],
        )


def only_test(rendered, source, whose):
    """The one test that rendered a LoRA on exactly the wanted pictures."""
    keys = [key for key, held, exact in rendered if exact and source in held]
    check(
        keys,
        f"No given test rendered {whose} on exactly the search's prompts and seeds.",
    )
    check(
        len(keys) == 1,
        f"Several given tests rendered {whose}, so it is not clear which one counts. Give "
        "only one of them.",
    )
    return keys[0]


def judged(trial, name, problems=(), broken=()):
    return dict(
        trial=trial["trial"],
        standing=name,
        meaning=MEANING[name],
        problems=list(problems),
        broken_limits=list(broken),
        unconfirmed=trial.get("unconfirmed", []),
    )
