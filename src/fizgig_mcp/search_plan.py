"""plan_hyperparameter_search: a bounded list of trainings to compare, as a preview only.

Every trial is prepared now exactly as a start would prepare it: Fizgig's form rules, its dry run,
the model files and every training file. The digests are kept, so an approval covers these trials
and no others. A trial's settings travel in its own start request. The saved training form is only
read, so an unsaved or later edit in Fizgig is never lost.
"""

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import Field

from . import settings_effects, settings_form
from .caption_files import preprocessing
from .client import Problem, Uncertain, digest
from .comfy_render import check_test
from .dataset_drift import dataset_drift
from .datasets import snapshot
from .face_scoring import RESERVED_NAMES
from .gpu_busy import STUDIO_FREES
from .history import RunHandle
from .jobs import check
from .launch_command import flags, numbered_epochs, training
from .lifecycle import WarningId, warning_id
from .lifecycle_facts import inputs_digest
from .matched_evidence import MIN_PAIRS
from .recipe import effective, figure
from .render_scoring import person_name
from .royale import check_pairs, epoch_cases
from .search_facts import (
    ALPHA,
    EPOCH_TESTS,
    EPOCHS,
    MAX_FAILURES,
    MAX_TRIALS,
    MOST,
    OUTPUT,
    RANK,
    SEARCH,
    SEARCHABLE,
    SEED,
    Benchmark,
    Goal,
    Limit,
    cells,
    most_hours,
    output_parent,
    recipe_problems,
    same_effect,
    trial_cost,
)
from .settings_form import NAME
from .suites import recorded_trigger
from .training_log import old_logs
from .training_settings import Changes, SavedForm

NAME_ROOM = 60  # characters of the form's LoRA name kept in a trial's
HARD_LIMITS = (
    "No more trainings are started than listed here, one at a time and each at most once.",
    "No training is started after the GPU hours are used up or the wall-clock time has passed.",
    "Nothing starts by itself: each next trial needs a continue_search call.",
)
ESTIMATES = (
    "A running trial is never cut off. It can go past both budgets and is bounded only by its "
    "own number of epochs. plan_training_stop ends it.",
    "A trial is held back when its estimated time does not fit the rest of a budget. With an "
    "unknown estimate only the time already used is checked.",
    "GPU hours are counted from the start to the end of each run's record, pauses included.",
)


@dataclass(frozen=True)
class SearchDraft:
    """The public plan and the private record an approval would keep."""

    plan: dict
    secret: dict
    binding: str
    busy: tuple = ()


class SearchPlan:
    """Workbench mixin: preview a bounded search."""

    def plan_hyperparameter_search(
        self,
        trials: Annotated[list[Changes], Field(min_length=1, max_length=MAX_TRIALS)],
        objectives: Annotated[list[Goal], Field(min_length=1, max_length=4)],
        benchmark: Benchmark,
        holdout: Benchmark,
        max_trials: Annotated[int, Field(ge=1, le=MAX_TRIALS)],
        gpu_hours: Annotated[float, Field(gt=0, le=240, allow_inf_nan=False)],
        wall_hours: Annotated[float, Field(gt=0, le=336, allow_inf_nan=False)],
        constraints: Annotated[list[Limit], Field(max_length=4)] | None = None,
        baseline: RunHandle | None = None,
        accept_warnings: Annotated[list[WarningId], Field(max_length=20)] | None = None,
    ):
        """Preview a bounded hyperparameter search: a short list of trainings compared with one baseline on the same dataset, training seed and test pictures. Starts and writes nothing. trials: one set of changes each, over NETWORK_DIM (rank), NETWORK_ALPHA, LEARNING_RATE, ADAPTIVE_LR with ADAPTIVE_LR_MIN and ADAPTIVE_LR_MAX, and MAX_TRAIN_EPOCHS. The baseline is the form saved in Fizgig, trained first; or name a finished run of the same model and folder as baseline. max_trials counts every training, the baseline's included. objectives and constraints use the scores of compare_runs: likeness_together, likeness_alone and bleed from full-quality tests, or triggered_likeness, plain_likeness and separation from compare_epochs (then each test takes one trigger prompt, the same prompt without the trigger, and two seeds). benchmark: the prompts and seeds to test every trial on; holdout: others, kept for confirming afterwards. Shows each trial's difference, its time estimate with the source or unknown, the budget and what stays uncertain. Fizgig's warnings withhold the plan_id until accept_warnings names exactly the listed ids. After the user approves, run_experiment starts the first training (grants search and train_start); then call continue_search for each next one."""
        goals = [Goal.model_validate(x).model_dump() for x in objectives]
        limits = [Limit.model_validate(x).model_dump() for x in constraints or []]
        tests = [Benchmark.model_validate(x).model_dump() for x in (benchmark, holdout)]
        check_design(goals, limits, *tests)
        accepted = sorted(set(accept_warnings or []))
        args = dict(
            operation=SEARCH,
            tag=uuid.uuid4().hex[:6],
            trials=trials,
            objectives=goals,
            constraints=limits,
            benchmark=tests[0],
            holdout=tests[1],
            budget=dict(
                max_trials=max_trials, gpu_hours=gpu_hours, wall_hours=wall_hours
            ),
            baseline=baseline,
            accept_warnings=accepted,
        )
        draft = self.draft_search(args)
        listed = sorted(x["id"] for x in draft.plan["warnings_to_accept"])
        if listed != accepted:
            return dict(
                draft.plan,
                state="warnings" if listed else "no_such_warning",
                plan_id=None,
                busy=list(draft.busy),
                **self.upstream_warning(),
            )
        reply = self.register(args, draft.plan, draft.binding, list(draft.busy))
        return dict(reply, enabled=not self.missing_grants())

    def missing_grants(self):
        return sorted({SEARCH, "train_start"} - self.enabled)

    # -- preparing

    def draft_search(self, args):
        run = self.live_run()
        session, commit = self.client.session, self.upstream()["observed"]
        rows = self.api("runs")["runs"]
        source, given = self.search_baseline(args, rows)
        saved, schema, form_digest, base, _ = self.checked_form(source)
        check_base(base)
        trigger = str(self.api("trigger", folder=saved.folder).get("word") or "")
        private = self.private_texts(schema, base, saved.folder, trigger)
        folder = Path(saved.folder)
        paths = [f.key for f in schema.fields.values() if f.is_path]
        files = inputs_digest(saved.folder, base, paths)
        context = (saved, schema, base, private, rows, trigger.strip(", "))
        found = [
            self.draft_trial(context, args, n) for n in range(len(args["trials"]) + 1)
        ]
        distinct(found)
        if given:
            self.confirm_baseline(given, found[0])
        started = found[1:] if given else found
        check(
            len(started) <= args["budget"]["max_trials"],
            f"{len(started)} trainings are listed, the baseline's included, but max_trials is "
            f"{args['budget']['max_trials']}. Leave some out or raise it.",
        )
        listed = {k: v for t in started for k, v in t["texts"].items()}
        plan = self.describe_search(args, schema, base, found, given, listed)
        plan.update(
            family=saved.family,
            dataset=self.dataset_handle(folder),
            dataset_pictures=len(snapshot(folder).pictures),
            dataset_fingerprint=files[:16],
            fizgig_commit=commit[:12],
            old_logs=old_logs(len(started)),
        )
        kept = (
            "trial",
            "values",
            "inputs",
            "parent",
            "warnings",
            "will_run",
            "changed",
        )
        secret = dict(
            family=saved.family,
            folder=saved.folder,
            commit=commit,
            files=files,
            paths=paths,
            baseline=given,
            trials=[dict({k: t[k] for k in kept}, state="pending") for t in started],
        )
        _, busy, _ = self.gpu_use(STUDIO_FREES, run=run)
        check(
            self.client.session == session, "Fizgig restarted meanwhile. Preview again."
        )
        timeless = dict(plan, trials=[drop_cost(t) for t in plan["trials"]])
        del timeless["estimated_hours"], timeless["old_logs"]
        return SearchDraft(
            plan, secret, digest([session, form_digest, timeless, secret]), tuple(busy)
        )

    def search_baseline(self, args, rows):
        """(the form to start from, facts of a finished baseline run or None)."""
        run = args["baseline"]
        saved = self.saved_form()
        check(  # before anything reads it: a relative one would be looked up here
            os.path.isabs(saved.folder) and os.path.isdir(saved.folder),
            "The training folder is missing, or Fizgig does not name its full path.",
        )
        if run is None:
            return saved, None
        origin = self.store.get("run", run)
        row = next((r for r in rows if r.get("id") == origin["id"]), None)
        check(
            row and row.get("result") == "finished" and not row.get("oom"),
            "The baseline must be a finished run that did not run out of memory. Leave "
            "baseline out to train the saved form first.",
        )
        schema, _ = self.form_schema(saved.family)
        values, notes = self.base_values(
            dict(base="run", run=run), schema, saved, schema.complete(saved.values)
        )
        check(
            not notes,
            "The baseline run used other files or folders than the saved form. Choose them in "
            "Fizgig first, or leave baseline out.",
        )
        extension = preprocessing(values)["extension"]
        known = extension not in ("unknown", "other")
        drift = dataset_drift(Path(saved.folder), dict(row, values=values))
        check(
            known and drift["status"] == "unchanged",
            "The training folder cannot be shown to be unchanged since the baseline run: "
            f"{drift['reason']} Leave baseline out to train the saved form first.",
        )
        checkpoint, meta = self.final_lora(run)
        if judged_by_epochs(args):
            try:
                epochs = self.inventory(run)[2]  # what compare_epochs would offer
            except Uncertain:
                raise
            except Problem as e:
                raise Problem(
                    f"compare_epochs cannot use the baseline run: {e} Leave baseline out to "
                    "train the saved form first."
                ) from None
            check_epoch_tests(args, "The baseline run has", epochs, meta, row["values"])
        return SavedForm(saved.family, saved.folder, values, ""), dict(
            run=run, checkpoint=checkpoint, recipe=effective(meta)
        )

    def final_lora(self, run):
        """(handle, metadata) of a run's newest LoRA."""
        self.history(run)  # the folder's files belong to its newest run
        items = self.list_checkpoints(run=run, limit=50)["items"]
        newest = next((x for x in items if x["kind"] == "lora"), None)
        check(newest, "The run has no saved LoRA.")
        path = self.resolve(newest["checkpoint"])
        meta = self.api("metadata", path=str(path))["meta"] or {}
        return newest["checkpoint"], meta

    @staticmethod
    def confirm_baseline(given, trial):
        """A run that trained otherwise than its settings say is no baseline."""
        seed = trial["values"][SEED]
        wrong, given["unconfirmed"] = recipe_problems(
            trial["will_run"], seed, given.pop("recipe")
        )
        check(
            not wrong,
            f"The baseline run's LoRA file does not match its settings ({', '.join(wrong)}).",
        )

    def output_folder(self, values):
        """The folder that will hold the trials' own ones: the form's, else Preferences'."""
        folder = str(values.get(OUTPUT) or "").strip()
        folder = folder or str(self.api("prefs").get("output_default") or "")
        check(
            os.path.isabs(folder),
            "The output folder needs its full path in Fizgig, so that each trial can get a "
            "folder of its own in it.",
        )
        return folder

    def draft_trial(self, context, args, n):
        """Trial n as a start would send it; 0 is the baseline."""
        saved, schema, base, private, rows, trigger = context
        changes = args["trials"][n - 1] if n else {}
        label = f"Trial {n}" if n else "The baseline"
        if other := sorted(set(changes) - set(SEARCHABLE)):
            raise Problem(
                f"{label} changes {', '.join(other)}. A search can vary only "
                f"{', '.join(SEARCHABLE)}: Fizgig's LoRA file confirms these."
            )
        values, requested, _ = settings_form.apply_changes(schema, base, changes, base)
        base_name = str(base[NAME]).strip()[:NAME_ROOM].rstrip(" .")
        check(
            base_name
            and base_name not in (".", "..")
            and not base_name.startswith("-")
            and not any(c in base_name for c in ("/", "\\", "\0")),
            "The saved LoRA name cannot be used for trial output folders. Rename it in Fizgig.",
        )
        name = f"{base_name}-s{args['tag']}-t{n}"
        out_root = self.output_folder(base)
        own = os.path.join(out_root, name)
        check(
            Path(own).parent == Path(out_root),
            "The saved LoRA name cannot be used for trial output folders. Rename it in Fizgig.",
        )
        values = {**values, NAME: name, OUTPUT: own}
        form = SavedForm(saved.family, saved.folder, values, "")
        values, _, state = self.settle(schema, form, values)
        changed = [
            k
            for k in dict.fromkeys([*base, *values])
            if k not in (NAME, OUTPUT)
            and not k.startswith("_")
            and not settings_form.unchanged(schema, base, values, k)
        ]
        lost = [
            k
            for k in requested
            if not settings_form.equal(schema.fields[k], requested[k], values[k])
        ]
        if lost or set(changed) - set(SEARCHABLE):
            named = ", ".join(sorted({*lost, *(set(changed) - set(SEARCHABLE))}))
            raise Problem(
                f"{label}: Fizgig's form rules would also change {named}. Leave it out."
            )
        check_numbers(label, values)
        launch = self.dry_run(saved.family, values, saved.folder, private)
        check(
            not any(
                Path(p).resolve().is_relative_to(Path(saved.folder).resolve())
                for p in flags(training(launch), "--output_dir")
            ),
            "The output folder is inside the training folder, so each trial would change the "
            "dataset of the next. Choose another output folder in Fizgig.",
        )
        if n or not args["baseline"]:  # a finished run is judged by its own files
            phrase = (flags(training(launch), "--metadata_trigger_phrase") or [""])[0]
            meta = {"modelspec.trigger_phrase": phrase}
            epochs = numbered_epochs(launch)
            check_epoch_tests(args, f"{label} would save", epochs, meta, values)
        will_run = settings_effects.from_plan(launch, schema, values)
        texts = {warning_id(t): t for t in launch["warnings"]}
        return dict(
            trial=n,
            values=values,
            changed=changed,
            inputs=digest(self.launch_inputs(launch)),
            parent=output_parent(own),
            effect=same_effect(launch, name),
            will_run=will_run,
            warnings=sorted(texts),
            texts={k: settings_form.redact([t], private)[0] for k, t in texts.items()},
            notes=settings_effects.warnings(
                schema, values, changes, will_run, state, trigger
            ),
            cost=trial_cost(rows, saved.family, saved.folder, values),
        )

    def describe_search(self, args, schema, base, found, given, listed):
        """The public plan. Prompts are counted, not repeated."""
        started = found[1:] if given else found
        budget = args["budget"]
        hours = [most_hours(t["cost"]) for t in started]
        known = sum(h for h in hours if h is not None)
        check(
            known <= min(budget["gpu_hours"], budget["wall_hours"]),
            f"The trials with a time estimate need about {known:.1f} hours, more than the "
            "budget. Leave some out, shorten them or raise the budget.",
        )
        return dict(
            operation=SEARCH,
            gpu=True,
            baseline=dict(
                source="finished run"
                if given
                else "saved form, trained first as trial 0",
                run=given and given["run"],
                will_run=found[0]["will_run"],
            ),
            trials=[public_trial(schema, base, found[0], t) for t in started],
            objectives=args["objectives"],
            constraints=args["constraints"],
            budget=dict(
                budget,
                trainings=len(started),
                hard_limits=list(HARD_LIMITS),
                estimates_only=list(ESTIMATES),
            ),
            estimated_hours=dict(
                known=round(known, 2), trials_without_estimate=hours.count(None)
            ),
            benchmark=counted(args["benchmark"]),
            holdout=counted(args["holdout"]),
            seed_policy="Every trial trains with the baseline's seed, and every picture test "
            "uses the benchmark's seeds.",
            training_seed=figure(base[SEED]),
            stops_when=[
                "a budget is used up",
                "a finished trial is not valid evidence, for example after Fizgig recovered it "
                "from running out of memory",
                "the dataset, a preference, a model file or Fizgig's version changed",
                f"{MAX_FAILURES} trials failed, or the baseline did",
                "cancel_search is called",
            ],
            uncertainty=doubts(found, given, hours, base),
            warnings_to_accept=[dict(id=k, text=v) for k, v in listed.items()],
            effects=[
                "Each trial is a normal training under its own LoRA name, in a new folder of "
                "that name inside the form's output folder. It unloads Studio's model and the "
                "caption model.",
                "The saved training form is not changed. Fizgig remembers the last trial's LoRA "
                "name for this training folder: picking the folder again fills it in.",
                "Renders nothing and copies no LoRA. Testing the finished trials takes plans of "
                "its own.",
            ],
        )


# -- checks and texts


def check_design(goals, limits, benchmark, holdout):
    """The parts that need no Fizgig."""
    kinds = {x["metric"] in EPOCH_TESTS for x in (*goals, *limits)}
    check(
        len(kinds) == 1,
        "Use scores of one kind of test: full-quality tests or epoch comparisons.",
    )
    epochs = kinds == {True}
    people = {x["subject"] for x in (*goals, *limits)} - {None}
    if epochs:
        check(not people, "Epoch comparisons score one LoRA's person: name no person.")
    check(
        all(map(person_name, people)) and not people & RESERVED_NAMES,
        "A subject must be a person's name.",
    )
    check(len(people) <= 2, "A full-quality test scores at most two people.")
    for rows, what in ((goals, "objective"), (limits, "constraint")):
        named = [(x["metric"], x["subject"]) for x in rows]
        check(len(set(named)) == len(named), f"Name each {what} once.")
    for test in (benchmark, holdout):
        if epochs:
            check(
                len(test["prompts"]) == 2,
                "compare_epochs takes exactly one trigger prompt and one class prompt.",
            )
            epoch_cases(*test["prompts"], test["seeds"])
            check(
                len(test["seeds"]) >= MIN_PAIRS,
                "An epoch comparison needs two seeds: one gives a single pair, which can "
                "never support a direction.",
            )
        else:  # the baseline and one trial must fit one test
            check_test(["baseline", "trial"], test["prompts"], test["seeds"])
        check(len(cells(test)) >= 2, "A test needs at least two pictures.")
    shared = {p.casefold() for p in benchmark["prompts"]} & {
        p.casefold() for p in holdout["prompts"]
    }
    check(
        not shared and not set(benchmark["seeds"]) & set(holdout["seeds"]),
        "The holdout must share no prompt and no seed with the benchmark.",
    )


def judged_by_epochs(args):
    return args["objectives"][0]["metric"] in EPOCH_TESTS


def check_epoch_tests(args, who, epochs, metadata, values):
    """For a search judged by compare_epochs: that tool must accept its tests for this LoRA."""
    if not judged_by_epochs(args):
        return
    check(
        len(epochs) >= 2,
        f"{who} fewer than two numbered epochs, which compare_epochs needs.",
    )
    word = recorded_trigger(metadata, dict(values=values))
    for test in (args["benchmark"], args["holdout"]):
        check_pairs(word, epoch_cases(*test["prompts"], test["seeds"]))


def check_base(values):
    check(
        isinstance(figure(values.get(SEED)), int),
        "This form has no whole-number training seed, so the trials cannot share one.",
    )
    check(
        preprocessing(values)["auto_recaption"] is not True,
        "Auto-recaption rewrites captions while a run trains, so the trials would not share "
        "one dataset. Turn it off first.",
    )


def check_numbers(label, values):
    for key, most in MOST.items():
        value = figure(values.get(key))
        check(
            isinstance(value, int) and 1 <= value <= most,
            f"{label}: {key} must be a whole number from 1 to {most}.",
        )
    alpha = figure(values.get(ALPHA))
    check(alpha is not None and alpha > 0, f"{label}: {ALPHA} must be above 0.")
    if not values.get("ADAPTIVE_LR"):
        rate = figure(values.get("LEARNING_RATE"))
        check(
            rate is not None and 0 < rate <= 1,
            f"{label}: LEARNING_RATE must be above 0 and at most 1.",
        )


def distinct(found):
    """Refuse trials that would train the same, such as a rate that Adaptive LR ignores."""
    seen = {}
    for t in found:
        first = seen.setdefault(t["effect"], t["trial"])
        if first != t["trial"]:
            twin = f"trial {first}" if first else "the baseline"
            raise Problem(
                f"Trial {t['trial']} would train exactly like {twin}. Change or remove it."
            )


def public_trial(schema, base, baseline, trial):
    name = settings_form.shown(schema, NAME, trial["values"][NAME])
    ours, theirs = trial["will_run"], baseline["will_run"]
    return dict(
        trial=trial["trial"],
        role="candidate" if trial["trial"] else "baseline",
        name=name,
        output_folder=f"<the form's output folder>/{name}",
        changes=settings_form.rows(schema, base, trial["values"], trial["changed"]),
        will_run_differently={
            k: dict(baseline=theirs.get(k), trial=v)
            for k, v in ours.items()
            if v != theirs.get(k)
        },
        notes=[
            x for x in trial["notes"] if trial is baseline or x not in baseline["notes"]
        ],
        cost=trial["cost"],
    )


def drop_cost(trial):
    return {k: v for k, v in trial.items() if k != "cost"}


def counted(test):
    return dict(
        prompts=len(test["prompts"]),
        seeds=test["seeds"],
        pictures_per_lora=len(cells(test)),
    )


def doubts(found, given, hours, base):
    notes = [
        "Each setting is trained once. Two trainings with the same settings and another seed "
        "also differ, so a small gain can be chance.",
        "The last LoRA of each trial is compared. An earlier epoch may be better.",
        "Scores do not judge skin, hair, age or prompt following. Look at the pictures.",
    ]
    if None in hours:
        notes.append(
            f"{hours.count(None)} of {len(hours)} trials have no time estimate. The budget "
            "cannot say in advance whether they fit."
        )
    if several := [t["trial"] for t in found if len(t["changed"]) > 1]:
        notes.append(
            f"Trials {', '.join(map(str, several))} change more than one setting, so their "
            "effects cannot be told apart."
        )
    ratio = figure(base[ALPHA]) / figure(base[RANK])
    if any(
        figure(t["values"][ALPHA]) / figure(t["values"][RANK]) != ratio for t in found
    ):
        notes.append(
            "A trial changes alpha divided by rank, which also scales how strongly the LoRA "
            "learns."
        )
    if any(EPOCHS in t["changed"] for t in found):
        notes.append(
            "A longer training also takes more steps at the same learning rate."
        )
    if given:
        notes.append(
            "The baseline run may come from another Fizgig version. compare_runs shows it."
        )
        if given["unconfirmed"]:
            notes.append(
                "The baseline's file does not record: "
                f"{', '.join(given['unconfirmed'])}."
            )
    return notes
