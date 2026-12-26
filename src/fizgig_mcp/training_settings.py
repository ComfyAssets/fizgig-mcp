"""Preview exact training-form changes and, after approval, save them once.

The save is Fizgig's own POST /api/state with one model's complete settings map (server.py
56dfb585). It starts nothing, and Fizgig offers no validation, version or lock for it, so this
module binds the whole map, looks again just before the write and reads back twice. Start uses the
open page's copy, so the user reloads Fizgig, checks the form and presses Start.
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from . import settings_effects, settings_form
from .client import Problem, Uncertain, digest
from .history import RunHandle
from .jobs import check
from .recipe import Recipes
from .review_files import ReviewError, read_private
from .run_folders import CROPS_SWITCH
from .settings_form import FormSchema, same

Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_]{1,80}$")]
Changes = Annotated[dict[Key, bool | int | float | str], Field(max_length=64)]
PresetName = Annotated[str, Field(min_length=1, max_length=128)]
ExperimentHandle = Annotated[str, Field(pattern=r"^exp-[a-f0-9]{24,32}$")]

OPERATION = "training_settings"
READBACK_DELAY = 2.0  # seconds; an open page saves 600 ms after an edit
FORM_PASSES = 3
IDLE = frozenset({"idle", "completed", "stopped", "failed", "moved"})
# Fizgig would download a 2 GB preview LoRA or start a planning process for these values.
SAFE = {"FAMILY_PREVIEW_LOOK": False, "BATCH_SIZE": "1"}
CROPS_LIMIT = 2**16  # bytes; Fizgig writes {"on": true} or {"on": false}
BASES = {"run": "run", "preset": "preset", "undo": "experiment"}
NEXT = (
    "Review every change and warning.",
    "After approval, call run_experiment with this plan_id once.",
    "Reload Fizgig in every open page and window: Start uses the page's copy.",
    "Check the Training form, then press Start yourself. This tool never starts training.",
)
SAVED = (
    "Saved, not yet loaded by your page. Reload Fizgig, check the Training form and press "
    "Start yourself."
)


@dataclass(frozen=True)
class SavedForm:
    """One read of Fizgig's saved state, reduced to what a settings plan depends on."""

    family: str
    folder: str
    values: dict
    others: str  # digest of every other model's settings


@dataclass(frozen=True)
class Draft:
    """A prepared change: the public plan plus the private maps it stands for."""

    plan: dict
    binding: str
    session: str
    form_digest: str
    folder: str
    before: dict
    proposed: dict
    changed: bool


def same_folder(a, b):
    return os.path.normpath(str(a or "")) == os.path.normpath(str(b or ""))


def detail_crops_on(folder):
    """Whether Fizgig's dry run could make a crops folder: on unless the switch is absent or
    plainly off, so a link or an unreadable file counts as on."""
    try:
        data = read_private(Path(folder) / CROPS_SWITCH, CROPS_LIMIT)
        if data is None:
            return False
        switch = json.loads(data)
    except (ReviewError, OSError, ValueError, RecursionError):
        return True
    return not isinstance(switch, dict) or bool(switch.get("on"))


class TrainingSettings(Recipes):
    def plan_training_settings(
        self,
        changes: Changes,
        base: Literal["current", "run", "preset", "undo"] = "current",
        run: RunHandle | None = None,
        preset: PresetName | None = None,
        experiment: ExperimentHandle | None = None,
    ):
        """Preview exact setting changes to the training form of the model selected in Fizgig. Never starts, queues or resumes training and never saves while previewing. Send changes={} to list settings, choices and current values. Keys are Fizgig's own, such as FAMILY_REG_ON. The reply separates requested, linked and forced changes, shows what would really run and lists warnings. blocked entries withhold the plan_id until the named fields are set explicitly. base starts from the current form, a past run (run handle), a preset name, or the form as it was before an earlier settings experiment (undo). base="run" without changes only compares, and adds effective_recipe: what the run's LoRA file says it trained with, with a warning for each difference from the settings it recorded. Folders, files, the trigger word and resume cannot be changed. Show the preview to the user, then save it with run_experiment only after approval. The user reloads Fizgig, checks the form and presses Start."""
        given = dict(run=run, preset=preset, experiment=experiment)
        needed = BASES.get(base)
        check(
            all(
                (value is not None) == (name == needed) for name, value in given.items()
            ),
            "Match base to its source: run, preset or experiment (for undo), and no other.",
        )
        args = dict(operation=OPERATION, changes=changes, base=base, **given)
        if not changes and base == "current":
            return self.list_training_settings()
        draft = self.draft_settings(args)
        compare = base == "run" and not changes
        if compare or not draft.changed or draft.plan["blocked"]:
            state = (
                "comparison"
                if compare
                else "blocked"
                if draft.changed
                else "no_changes"
            )
            found, notes = self.run_recipe(run) if compare else ({}, [])
            plan = dict(draft.plan, warnings=draft.plan["warnings"] + notes)
            return dict(
                **plan, **found, state=state, plan_id=None, **self.upstream_warning()
            )
        result = self.register(args, draft.plan, draft.binding, [])
        self.store.put(
            result["plan_id"].replace("plan-", "form-", 1),
            dict(
                binding=draft.binding,
                session=draft.session,
                form_digest=draft.form_digest,
                before=draft.before,
                proposed=draft.proposed,
                family=draft.plan["family"],
                folder=draft.folder,
            ),
        )
        return result

    # -- reading

    def refuse_training(self):
        """Resume reads the page's values, so a paused run counts as active too."""
        status = self.api("run")
        if "startup" not in status or "state" not in status:
            raise Problem("Unexpected run status from Fizgig. Check the UI.")
        check(
            not status.get("running") and status["state"] in IDLE,
            "Fizgig has a run starting, running or paused. Finish or stop it first.",
        )
        check(
            not status["startup"],
            "Fizgig is asking what to do with an interrupted run. Answer it there first.",
        )

    def saved_form(self):
        state = self.api("state")
        family, values = state.get("family"), state.get("values")
        check(
            isinstance(family, str) and family and isinstance(values, dict),
            "No saved training form. Open the model in Fizgig first.",
        )
        saved = values.get(family)
        check(
            isinstance(saved, dict) and saved,
            "This model has no saved training form. Open it in Fizgig first.",
        )
        folder = state.get("image_folder")
        check(
            isinstance(folder, str) and folder.strip(),
            "Choose the training folder in Fizgig first: choosing it later resets the "
            "Subjects and regularisation settings.",
        )
        others = digest({k: v for k, v in values.items() if k != family})
        return SavedForm(family, folder, saved, others)

    def form_schema(self, family):
        """(schema, digest of everything the form shows)."""
        found = next(
            (d for d in self.api("schema")["families"] if d.get("key") == family), None
        )
        check(
            found
            and isinstance(found.get("form"), dict)
            and not found.get("is_refmod"),
            "This model has no Standard LoRA training form.",
        )
        return FormSchema(found["form"]), digest(found["form"])

    def standard_form(self, schema, values):
        check(
            schema.standard(values),
            "Only a Standard LoRA form can be changed here. Choose that kind in Fizgig.",
        )

    def list_training_settings(self):
        self.refuse_training()
        saved = self.saved_form()
        schema, _ = self.form_schema(saved.family)
        values = schema.complete(saved.values)
        self.standard_form(schema, values)
        return dict(
            state="listing",
            plan_id=None,
            family=saved.family,
            fields=settings_form.listing(schema, values),
            protected=settings_form.protected(schema, values),
            **self.upstream_warning(),
        )

    # -- preparing

    def base_values(self, args, schema, saved, current):
        """(values, warnings) the requested changes start from."""
        base = args["base"]
        if base == "current":
            return current, []
        if base == "preset":
            source = self.preset_values(saved.family, args["preset"], current)
            keep, fill = (settings_form.NAME,), False
        elif base == "run":
            record = self.store.get("run", args["run"])
            reply = self.api("runs/settings", dict(id=record["id"]))
            self.match_source(reply.get("family"), reply.get("image_folder"), saved)
            source, keep, fill = reply["values"], (settings_form.NAME,), True
        else:
            key = args["experiment"].replace("exp-", "form-", 1)
            form = self.store.get("form", key, True)
            check(
                form and self.store.get("exp", args["experiment"], True),
                "Choose a training settings experiment to undo.",
            )
            self.match_source(form["family"], form["folder"], saved)
            source, keep, fill = form["before"], (), True
        check(isinstance(source, dict), "Unexpected settings from Fizgig.")
        values = schema.overlay(
            current, source, fill=fill, keep=keep, exact=base == "undo"
        )
        origin = "earlier form" if base == "undo" else base
        notes = [
            f"The {origin} used a different {label}. Choose it in Fizgig if you want it."
            if had_one
            else f"The {origin} had no {label}. The current one stays: clear it in Fizgig "
            "if you don't want it."
            for label, had_one in schema.paths_differing(current, source)
        ]
        return values, notes

    def preset_values(self, family, name, values):
        """The values with a Fizgig preset applied, by Fizgig itself."""
        try:
            reply = self.api("preset", dict(family=family, name=name, values=values))
        except Uncertain:
            raise
        except Problem:
            raise Problem(
                "Fizgig could not apply that preset. Check its exact name there."
            ) from None
        return reply["values"]

    def match_source(self, family, folder, saved):
        check(
            family == saved.family,
            "That source belongs to another model. Select its model in Fizgig first.",
        )
        check(
            same_folder(folder, saved.folder),
            "That source used another training folder. Choose that folder in Fizgig first.",
        )

    def form_state(self, saved, values):
        """What the form's own rules say about these values."""
        state = self.api(
            "form/state",
            dict(
                family=saved.family,
                values={**values, **SAFE},
                image_folder=saved.folder,
            ),
        )
        check(
            state.get("kind") == "standard"
            and all(isinstance(state.get(k), list) for k in ("hidden", "disabled")),
            "Fizgig does not treat this form as a Standard LoRA.",
        )
        return state

    def settle(self, schema, saved, values):
        """(values, forced, state): apply the form's own rules until nothing changes."""
        forced = {}
        for _ in range(FORM_PASSES):
            state = self.form_state(saved, values)
            force = {
                k: v
                for k, v in (state.get("force") or {}).items()
                if k not in SAFE and not (k in values and same(values[k], v))
            }
            if not force:
                return values, forced, state
            check(
                not any(schema.protected(k) for k in force if not k.startswith("_")),
                "Fizgig's form would change a protected setting. Check it there.",
            )
            values, forced = {**values, **force}, {**forced, **force}
        raise Problem("Fizgig's form rules do not settle for these settings.")

    def settled_changes(self, schema, saved, base, current, changes):
        """(values, (requested, linked, forced), state): the base with the requested changes, by
        the form's own rules."""
        values, requested, linked = settings_form.apply_changes(
            schema, base, changes, current
        )
        settings_form.check_learning_rate(values, (current, base), changes)
        proposed, forced, state = self.settle(schema, saved, values)
        overridden = [
            k
            for k in requested
            if not settings_form.equal(schema.fields[k], requested[k], proposed[k])
        ]
        check(
            not overridden,
            f"Fizgig's form rules override {', '.join(overridden)} with these settings. "
            "Change the conflicting setting or leave it out.",
        )
        return proposed, (requested, linked, forced), state

    def launch_plan(self, saved, values):
        """Fizgig's dry run, or None when asking would create a folder in the dataset."""
        if detail_crops_on(saved.folder):
            return None
        return self.api(
            "plan",
            dict(family=saved.family, values=values, image_folder=saved.folder),
        )

    def draft_settings(self, args):
        self.refuse_training()
        session = self.client.session
        saved = self.saved_form()
        schema, form_digest = self.form_schema(saved.family)
        current = schema.complete(saved.values)
        self.standard_form(schema, current)
        base, notes = self.base_values(args, schema, saved, current)
        self.standard_form(schema, base)
        proposed, groups, state = self.settled_changes(
            schema, saved, base, current, args["changes"]
        )
        plan = self.describe(args, schema, saved, current, proposed, groups, state)
        plan["warnings"] = notes + plan["warnings"]
        check(
            self.client.session == session,
            "Fizgig restarted during the preview. Preview again.",
        )
        binding = digest(
            [
                session,
                self.upstream()["observed"],
                saved.family,
                saved.folder,
                saved.values,
                form_digest,
                proposed,
                plan,
            ]
        )
        changed = any(plan["changes"].values())
        return Draft(
            plan=plan,
            binding=binding,
            session=session,
            form_digest=form_digest,
            folder=saved.folder,
            before=saved.values,
            proposed=proposed,
            changed=changed,
        )

    def describe(self, args, schema, saved, current, proposed, groups, state):
        """The public plan: no path, prompt or caption leaves here."""
        requested, linked, forced = groups
        launch = self.launch_plan(saved, proposed)
        trigger = str(self.api("trigger", folder=saved.folder).get("word") or "")
        trigger = trigger.strip(", ")
        run = settings_effects.from_plan(launch, schema, proposed)
        warnings = settings_effects.warnings(
            schema, proposed, args["changes"], run, state, trigger
        )
        if launch is None:
            warnings.append(
                "Detail crops are on for this folder, or their switch cannot be read, so "
                "Fizgig's dry run was skipped: it could create a folder in the dataset."
            )
        paths = [saved.folder, *current_paths(schema, current)]
        names = [Path(p.replace("\\", "/")).name for p in paths]
        private = settings_form.private_text(
            schema, proposed, (trigger, *paths, *names)
        )
        launch = launch or {}
        seen = {*requested, *linked, *forced}
        named = dict(
            requested=[k for k in requested if k not in forced],
            linked=[k for k in linked if k not in forced],
            forced=list(forced),
            from_base=sorted(k for k in {*current, *proposed} if k not in seen),
        )
        return dict(
            operation=OPERATION,
            family=saved.family,
            base=args["base"],
            gpu=False,
            changes={
                name: settings_form.rows(schema, current, proposed, keys)
                for name, keys in named.items()
            },
            will_run=run,
            blocked=settings_form.blocks(proposed, args["changes"]),
            warnings=warnings,
            launch_problems=settings_form.redact(launch.get("problems"), private),
            launch_warnings=settings_form.redact(launch.get("warnings"), private),
            protected=settings_form.protected(schema, proposed),
            effects=[
                "Saves this model's whole training form in Fizgig once. Folders, files and "
                "other models stay unchanged. Starts nothing."
            ],
            next_steps=list(NEXT),
        )

    def prepare_settings(self, args):
        """Workbench.prepare() for a settings plan: the binding is also the write guard."""
        draft = self.draft_settings(args)
        return draft.plan, draft.binding, [], draft.binding

    # -- writing

    def write_settings(self, r, guard):
        """Save the reviewed map with one request, then read it back twice."""
        key = r["experiment_id"].replace("exp-", "form-", 1)
        form = self.store.get("form", key)
        session = form["session"]
        try:
            check(form["binding"] == guard, "The plan's saved form changed.")
            schema, form_digest = self.form_schema(form["family"])
            self.refuse_training()
            before = self.saved_form()
            check(
                before.family == form["family"]
                and before.folder == form["folder"]
                and digest(before.values) == digest(form["before"])
                and form_digest == form["form_digest"]
                and self.client.session == session,
                "The training form or Fizgig's session changed after the preview. "
                "Preview again.",
            )
            r["write"] = "sent"
            self.save(r)
            acknowledged = self.send_form(form)
            if acknowledged:
                r["write"] = "acknowledged"
        except Problem as e:
            r.pop("write", None)
            raise Problem(f"{e} Nothing was written.") from None
        self.verify_form(r, schema, form, before, session, acknowledged)

    def send_form(self, form):
        """False when the outcome is unknown. Never sent again either way."""
        body = dict(family=form["family"], values=form["proposed"])
        try:
            self.api("state", {"model_values": body})
        except Uncertain:
            return False
        return True

    def verify_form(self, r, schema, form, before, session, acknowledged):
        lost = (
            ""
            if acknowledged
            else "The save's response was lost and it was not resent. "
        )
        reads = []
        for delay in (0, READBACK_DELAY):
            time.sleep(delay)
            try:
                now = self.saved_form()
            except Problem:
                raise Uncertain(
                    f"{lost}The saved form could not be read back. Check Fizgig."
                ) from None
            if self.client.session != session:
                raise Uncertain(
                    f"{lost}Fizgig restarted after the save. Check the form."
                )
            if (now.family, now.folder, now.others) != (
                before.family,
                before.folder,
                before.others,
            ):
                raise Uncertain(
                    f"{lost}The selected model, training folder or another model's "
                    "settings changed during the save. Check the form in Fizgig."
                )
            reads.append(
                settings_form.differences(schema, form["proposed"], now.values)
            )
        overwritten = sorted({k for reviewed, _ in reads for k in reviewed})
        benign = sorted({k for _, other in reads for k in other})
        if overwritten:
            r["overwritten"] = overwritten[:20]
            raise Uncertain(
                f"{lost}Saved settings do not match the plan."
                if lost
                else "Another Fizgig page saved over the plan. Close or reload other pages, "
                "then preview again."
            )
        if lost and benign:
            raise Uncertain(f"{lost}The form changed since. Check it in Fizgig.")
        if reads[0][1]:
            raise Uncertain(
                "The saved form differed from the plan right after the save. A Fizgig page "
                "may have reloaded. Check the form in Fizgig."
            )
        notes = []
        if lost:
            notes.append("The save's response was lost, but both read-backs match.")
        if benign:
            notes.append(
                "A page reloaded meanwhile and updated its own values "
                "(defaults, trigger word or page state)."
            )
        r.update(
            completed=1,
            detail=SAVED,
            undo='Preview plan_training_settings(changes={}, base="undo", '
            "experiment=<this experiment_id>) to restore the earlier values.",
        )
        if notes:
            r["note"] = " ".join(notes)


def current_paths(schema, values):
    return [
        values[f.key]
        for f in schema.fields.values()
        if f.is_path and isinstance(values.get(f.key), str)
    ]
