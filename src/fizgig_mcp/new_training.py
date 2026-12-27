"""plan_new_training: a reviewed setup for a folder that Fizgig has never trained.

Fizgig keeps one form per model and one selected folder, and choosing another folder there changes
what the owner has open. So the setup lives here only, as a setup- record: plan_training_start
sends its values in the start request, which leaves the saved forms alone (lifecycle.py).

Upstream facts, read at both commits in lifecycle_facts.CHECKED: form.py FOLDER_KEYS are what the
page resets for another training folder; web/server.py _plan() uses the trigger word saved for the
folder, else the form's; POST /api/start records the last run and the folder's LoRA name, but no
form; a missing model file is a launch problem, which a start would answer with a download. A
missing preview look (MOSS-Image, on by default) is no problem there: the dry run names the file
whether it exists or not, and a start downloads it. form.py state() moves an outdated default
once per saved form and marks that form with _moved_<KEY>.
"""

import os
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from . import preview_follow, settings_effects, settings_form, setup_report
from .caption_files import decode, read_bounded
from .catalog import Family
from .client import Problem, digest
from .datasets import snapshot
from .history import RunHandle
from .jobs import check
from .launch_command import flags, training
from .lifecycle_facts import supported
from .run_folders import named_folders
from .settings_form import FIGURES, NAME, RESUME, TRIGGER
from .training_places import (
    FIZGIG,
    OutputRoot,
    dataset_roots,
    folded,
    new_folder,
    output_roots,
    outside_training,
    picture_folders,
    plain_name,
    relative_name,
    training_folder,
)
from .training_settings import Changes, PresetName, SavedForm

FolderHandle = Annotated[str, Field(pattern=r"^ds-[a-f0-9]{24}$")]
SetupHandle = Annotated[str, Field(pattern=r"^setup-[a-f0-9]{24}$")]
Name = Annotated[str, Field(min_length=1, max_length=80)]
Word = Annotated[str, Field(min_length=1, max_length=100)]

OUTPUT = "LORA_OUTPUT_DIR"
PROMPT = "SAMPLE_PROMPT"
DOP_WORD = "FAMILY_DOP_TRIGGER"
ISOLATION = "FAMILY_MULTI_PERSON"
MASKED = "MASKED_TRAINING"
CAPTION_EXT = "DATASET_CAPTION_EXT"
# form.py FOLDER_KEYS at bf6ccddc. 56dfb585 has all but the four of subject 1.
FOLDER_KEYS = frozenset(
    "FAMILY_SUBJECT_FIX FAMILY_DOP_TRIGGER FAMILY_DOP_CLASS FAMILY_SUBJECT_KIND "
    "FAMILY_SUBJECTS FAMILY_MULTICONCEPT FAMILY_CONCEPT_COUNT FAMILY_CONCEPT_DIR "
    "FAMILY_CONCEPT_DIR3 FAMILY_CONCEPT_DIR4 FAMILY_CONCEPT_BALANCE FAMILY_SUBJECT_KIND2 "
    "FAMILY_SUBJECT_KIND3 FAMILY_SUBJECT_KIND4 FAMILY_DOP_TRIGGER2 FAMILY_DOP_CLASS2 "
    "FAMILY_DOP_TRIGGER3 FAMILY_DOP_CLASS3 FAMILY_DOP_TRIGGER4 FAMILY_DOP_CLASS4 "
    "FAMILY_PEOPLE_MODE FAMILY_DOP FAMILY_MULTI_PERSON FAMILY_MP_MANUAL "
    "FAMILY_MP_FACECROPS_FIRST FAMILY_REG_ON FAMILY_REG_DIR FAMILY_REG_CAPTION "
    "FAMILY_REG_MULT FAMILY_REG_USE FAMILY_FT_REG_DIR FAMILY_FT_REG_MULT".split()
)
# Also about one folder's pictures, captions or person. Preview prompts always go: a trigger word
# that only the old captions held cannot be recognised in them.
ABOUT_FOLDER = frozenset(
    {
        NAME,
        PROMPT,
        "SAMPLE_NEGATIVE",
        CAPTION_EXT,
        "MULTI_CAPTION",
        "TRAIN_SUBFOLDERS",
        "TRAIN_SUBFOLDER_REPEATS",
    }
)
WORDS = (TRIGGER, NAME, "METADATA_TRIGGER_PHRASE") + tuple(
    "FAMILY_DOP_TRIGGER" + n for n in ("", "2", "3", "4")
)
SHORTEST_WORD = 3  # a shorter one, or a number, only counts as a whole word
LOOK = "FAMILY_PREVIEW_LOOK"
CHECKPOINT = "SAMPLE_CHECKPOINT"
# OPTIMIZER_ARGS as the trainer takes them: name=value, where a value is a number or a switch.
ARGUMENT = re.compile(
    r"[A-Za-z_]\w*=(?:[+-]?[\d.]+(?:e[+-]?\d+)?|true|false|none)", re.I
)
TUPLE = re.compile(r"\([\d.,eE+\- ]*\)")
BLOCK = re.compile(r"[\w.-]{1,64}")
MOVED = "_moved_"  # Fizgig's mark on a form whose outdated default it has replaced
PLACEHOLDER = "trigger_word"  # Fizgig reads this word, in any case, as none
EFFECTS = (
    "Trains this setup, not the form saved in Fizgig. The saved forms, the selected model and "
    "the selected folder there stay as they are.",
    "Fizgig makes the output folder when the run starts, and remembers the LoRA name for this "
    "training folder.",
)
NEXT = (
    "Show the user the folder, the output, the settings, what was dropped and every check.",
    "Then call plan_training_start with this setup. Nothing is saved in Fizgig, and nothing "
    "starts before that plan is approved.",
)
NO_LOOK = (
    "The preview look is on for this model, but its file is not here, and a start would "
    "download it."
)
GET_LOOK = "To use it, tick it on Fizgig's Samples tab, which downloads the file, then make a new setup."
# The dry run names no look at all, for example because the previews run on a checkpoint.
UNUSED_LOOK = (
    "The preview look is on for this model, but this setup's previews do not use it."
)
NEED_BASE = (
    f"To use it, preview on the Base model: set {CHECKPOINT} to false in changes."
)
CHOSEN_MODEL = "Previews on the preview model you chose do not use the preview look."
CROPS = (
    "Detail crops are on for this folder, or their switch cannot be read, so Fizgig's dry run "
    "could change the dataset. Use Fizgig's own page."
)


class NewTraining:
    """Workbench mixin, beside TrainingSettings and Lifecycle."""

    def plan_new_training(
        self,
        folder: FolderHandle | None = None,
        family: Family | None = None,
        name: Name | None = None,
        changes: Changes | None = None,
        base: Literal["defaults", "preset", "run"] = "defaults",
        run: RunHandle | None = None,
        preset: PresetName | None = None,
        trigger: Word | None = None,
        output_root: OutputRoot = FIZGIG,
        output_name: Name | None = None,
    ):
        """Prepare a training for a picture folder Fizgig has not trained yet, without its browser page. Starts, saves and selects nothing in Fizgig. Without folder: lists the picture folders inside FIZGIG_DATASETS with their ds- handles and counts, the models and the output places; add family to list that model's settings. With folder, family (a listed model) and name (the new LoRA's name): returns a setup handle with the settings that would run. base starts from the model's defaults, a preset, or a past run of the same model on any folder; what belongs to the old folder or person is dropped and listed, with was for a choice, switch or number; if the run used DOP, checks says how to set it again. changes take the same keys as plan_training_settings. trigger is the word the captions use, needed only when Fizgig has none saved for the folder. The output is a new folder (output_name, else name) in output_root. checks lists missing captions, trigger words or masks with the tool that fixes each. problems or blocked withhold the setup. Standard LoRA with one subject only. Show the result to the user, then call plan_training_start(setup=...)."""
        given = dict(run=run, preset=preset)
        if folder is None:
            others = (name, changes, run, preset, trigger, output_name)
            check(
                not any(others) and base == "defaults",
                "Name the folder by its ds- handle. Call without arguments to list folders.",
            )
            return self.list_new_training(family)
        check(family and name, "Name the model as family and the new LoRA as name.")
        check(
            all((v is not None) == (k == base) for k, v in given.items()),
            "Match base to its source: run or preset, and no other.",
        )
        path = Path(self.store.get("ds", folder)["path"])
        changes = changes or {}
        check(NAME not in changes, f"Give the LoRA name as name, not as {NAME}.")
        root, below = training_folder(path)
        schema, form_digest = self.form_schema(family)
        session, commit = self.client.session, self.upstream()["observed"]
        supported(commit)
        place = self.output_root(output_root)
        output = new_folder(place.path, name if output_name is None else output_name)
        self.outside_runs(output, path)
        started, dropped, source = self.new_base(schema, family, base, given)
        word = self.folder_word(path, trigger)
        values = {**started, NAME: plain_name(name), OUTPUT: str(output)}
        if word or TRIGGER in schema.fields:
            values[TRIGGER] = word
        saved = SavedForm(family, str(path), values, "")
        values.update(self.moved_marks(saved, values))
        values, groups, state = self.settled_changes(
            schema, saved, values, values, changes
        )
        strength = preview_follow.restored(schema, values, state, groups[0])
        # A run's own steps stay, unless a change picks something else to render its previews.
        paced = preview_follow.followed(
            schema, {**values, **strength}, state, started if base == "run" else None
        )
        more = {k: v for k, v in {**strength, **paced}.items() if k not in changes}
        if more := {**more, **dop_word(schema, values, changes, word)}:
            # The page's own rules once more, as for any other linked setting.
            values, forced, state = self.settle(schema, saved, {**values, **more})
            overridden = [
                k
                for k in groups[0]
                if k in forced
                and not settings_form.equal(
                    schema.fields.get(k), groups[0][k], values[k]
                )
            ]
            check(
                not overridden,
                "Fizgig would immediately change back "
                + ", ".join(sorted(overridden))
                + ". Remove those changes.",
            )
            groups = (groups[0], {**groups[1], **more}, {**groups[2], **forced})
        one_subject(values)
        launch, problems, warnings = self.try_launch(saved, schema, values, word)
        look_off = None
        if values.get(LOOK) and not problems and not look_file(launch):
            named = flags(training(launch), "--preview_lora")
            why = (NO_LOOK, GET_LOOK) if named else (UNUSED_LOOK, NEED_BASE)
            if not named and groups[0].get(CHECKPOINT):
                why = (CHOSEN_MODEL, "")  # no advice against the request
            if LOOK in changes:
                leave = "Or leave it out." if why[1] else f"Leave {LOOK} out."
                problems = [" ".join((*filter(None, why), *([] if named else [leave])))]
            else:
                look_off, values = why, {**values, LOOK: False}
                groups = (groups[0], {**groups[1], LOOK: False}, groups[2])
                launch, problems, warnings = self.try_launch(
                    saved, schema, values, word
                )
        record = dict(
            family=family,
            folder=str(path),
            values=values,
            output=dict(root=place.key, path=str(place.path), name=output.name),
            look=look_file(launch) if values.get(LOOK) and not problems else None,
            commit=commit,
            form=form_digest,
        )
        will_run = settings_effects.from_plan(launch, schema, values)
        blocked = settings_form.blocks(values, changes)
        checks = folder_checks(path, values)
        checks += dop_checks(schema, values, changes, dropped)
        if look_off:
            text, fix = look_off
            checks.append(dict(text=f"{text} It was turned off.", fix=fix))
        if any(d["key"] == PROMPT for d in dropped) and PROMPT not in changes:
            checks.append(
                dict(
                    text="The base's preview prompts were dropped, so previews use the model's "
                    "own.",
                    fix=f"Set {PROMPT} in changes: one prompt a line, with this trigger word.",
                )
            )
        check(
            self.client.session == session, "Fizgig restarted meanwhile. Preview again."
        )
        ready = not problems and not blocked
        # What the base really held: neither what was dropped nor what each setup sets anew.
        replaced = {NAME, OUTPUT, TRIGGER, *(d["key"] for d in dropped)}
        held = {k: v for k, v in started.items() if k not in replaced}
        return dict(
            state="ready" if ready else "problems" if problems else "blocked",
            setup=self.store.handle("setup", record) if ready else None,
            family=family,
            name=settings_form.shown(schema, NAME, name),
            folder=root.text(below),
            output=place.text(output.name),
            dataset=folder,
            dataset_pictures=len(snapshot(path).pictures),
            base=base,
            settings=setup_report.setting_rows(
                schema, values, groups, {} if base == "defaults" else held
            ),
            settings_note=setup_report.note(base),
            dropped=setup_report.dropped_rows(schema, source, values, dropped),
            will_run=will_run,
            blocked=blocked,
            problems=problems,
            launch_warnings=warnings,
            warnings=settings_effects.warnings(
                schema, values, changes, will_run, state, word
            ),
            checks=checks,
            effects=list(EFFECTS),
            next_steps=list(NEXT),
            **self.upstream_warning(),
        )

    def list_new_training(self, family):
        roots = dataset_roots()
        found, links, odd, complete = picture_folders(roots)
        places = output_roots(self.api("prefs").get("output_default"))
        models = [
            d["key"]
            for d in self.api("schema")["families"]
            if isinstance(d.get("form"), dict) and not d.get("is_refmod")
        ]
        result = dict(
            state="listing",
            folders=[
                dict(
                    dataset=self.dataset_handle(path),
                    root=root.label,
                    name=relative_name(path, root.path),
                    pictures=len(snap.pictures),
                    captions=sum(p.caption is not None for p in snap.pictures),
                    masks=sum(p.mask is not None for p in snap.pictures),
                )
                for root, path, snap in found
            ],
            links_skipped=links,
            unusable_names=odd,
            complete=complete,
            models=models,
            output_places=[dict(output_root=p.key, name=p.label) for p in places],
        )
        if family:
            schema, _ = self.form_schema(family)
            result["fields"] = settings_form.listing(schema, schema.complete({}))
        return dict(result, **self.upstream_warning())

    # -- preparing

    def output_root(self, key):
        places = output_roots(self.api("prefs").get("output_default"))
        place = next((p for p in places if p.key == key), None)
        check(
            place,
            "There is no such output_root. Call plan_new_training without arguments to list "
            "them; FIZGIG_OUTPUTS adds more.",
        )
        return place

    def outside_runs(self, output, dataset):
        """The output is no earlier run's folder and lies in no folder that a run reads."""
        status = self.run_status()
        rows = [*self.api("runs")["runs"], status]
        queued = (status.get("web_queue") or {}).get("items") or []
        folders = [dataset]
        for row in [*rows, *queued]:
            main = str(row.get("image_folder") or "")
            folders += [main] if os.path.isabs(main) else []
            if isinstance(row.get("values"), dict):
                folders += named_folders(row["values"])
        outside_training(output, folders)
        used = {
            folded(os.path.normcase(os.path.realpath(p)))
            for row in rows
            if os.path.isabs(p := str(row.get("output_dir") or ""))
        } | {
            folded(os.path.normcase(os.path.realpath(p)))
            for row in queued
            if isinstance(row.get("values"), dict)
            and os.path.isabs(p := str(row["values"].get(OUTPUT) or ""))
        }
        check(
            folded(os.path.normcase(output)) not in used,
            "An earlier run in Fizgig's history wrote to this output folder. Choose another "
            "name.",
        )

    def folder_word(self, path, given):
        """The folder's trigger word as a launch would read it: Fizgig's saved one wins."""
        word = self.saved_word(path)
        if given is None:
            return word
        check(
            given.isprintable() and given.strip(", ") == given,
            "trigger is one word or phrase in one line, without outer spaces or commas.",
        )
        check(
            given.casefold() != PLACEHOLDER,
            f"{PLACEHOLDER} is Fizgig's placeholder for no trigger word. Give the word that "
            "the captions use.",
        )
        check(
            word in ("", given),
            "Fizgig has another trigger word saved for this folder, which it would use. Change "
            "it on Fizgig's Captions tab, or leave trigger out.",
        )
        return given

    def saved_word(self, path):
        """The word saved for the folder, read as _plan() reads it. One that Fizgig would use
        otherwise than it looks is refused."""
        saved = str(self.api("trigger", folder=str(path)).get("word") or "")
        word = saved.rstrip(",").strip()
        check(
            not saved
            or (
                word
                and word == word.strip(", ")
                and not saved[0].isspace()
                and word.isprintable()
                and word.casefold() != PLACEHOLDER
            ),
            "The trigger word saved for this folder in Fizgig is only commas or spaces, has "
            f"one at its start or end, or is the placeholder {PLACEHOLDER}. Correct it on "
            "Fizgig's Captions tab.",
        )
        return word

    def moved_marks(self, saved, values):
        """The marks of a form whose outdated defaults were moved, as Fizgig names them. A
        setup is new, so each of its values was chosen and none may be moved."""
        force = self.form_state(saved, values).get("force") or {}
        return {k: v for k, v in force.items() if k.startswith(MOVED)}

    def new_base(self, schema, family, base, given):
        """(values, what was dropped, all it held) of the model's defaults, a preset or a past
        run."""
        defaults = schema.complete({})
        if base == "defaults":
            return defaults, [], {}
        words = []
        if base == "preset":
            source = self.preset_values(family, given["preset"], defaults)
        else:
            record = self.store.get("run", given["run"])
            reply = self.api("runs/settings", dict(id=record["id"]))
            check(
                reply.get("family") == family,
                "That run belongs to another model. Choose a run of this model.",
            )
            source, old = reply.get("values"), str(reply.get("image_folder") or "")
            if old:
                words = [
                    str(self.api("trigger", folder=old).get("word") or ""),
                    Path(old.replace("\\", "/")).name,
                ]
        check(isinstance(source, dict), "Unexpected settings from Fizgig.")
        values, dropped = without_person(schema, defaults, source, words)
        self.standard_form(schema, values)
        return values, dropped, schema.with_flags(source)

    def try_launch(self, saved, schema, values, word):
        """(Fizgig's dry run or None, problems, warnings), so that every problem can be shown."""
        launch = self.launch_plan(saved, values)
        if launch is None:
            return None, [CROPS], []
        private = self.private_texts(schema, values, saved.folder, word)
        problems = settings_form.redact(launch.get("problems"), private)
        if not problems:
            try:
                self.check_launch(launch, private)
                check_destination(launch, values)
            except Problem as e:
                problems = [str(e)]
        return (
            launch,
            problems,
            settings_form.redact(launch.get("warnings"), private),
        )

    # -- starting, called by lifecycle.py

    def setup_record(self, setup):
        record = self.store.get("setup", setup)
        check(
            setup == "setup-" + digest(record)[:24],
            "The saved setup was changed. Make a new one with plan_new_training.",
        )
        return record

    def setup_form(self, setup):
        """The setup as a form for startable_form(), or a refusal when anything it stands on
        changed since. Its files may have changed: the start plan reads and binds them."""
        record = self.setup_record(setup)
        family, values, output = record["family"], record["values"], record["output"]
        folder = self.setup_gate(setup)  # first: it needs no request
        _, form_digest = self.form_schema(family)
        check(
            self.upstream()["observed"] == record["commit"]
            and form_digest == record["form"],
            "Fizgig's version or this model's form changed since the setup. Make a new one "
            "with plan_new_training.",
        )
        check(
            str(self.output_root(output["root"]).path) == output["path"],
            "The place for the output changed since the setup. Make a new one with "
            "plan_new_training.",
        )
        self.outside_runs(folder, Path(record["folder"]))
        check(
            self.saved_word(record["folder"]) in ("", values.get(TRIGGER)),
            "The folder's trigger word changed since the setup. Make a new one with "
            "plan_new_training.",
        )
        return SavedForm(family, record["folder"], values, "")

    def setup_gate(self, setup):
        """The output folder, still unused, with the training folder still allowed and the
        preview look still there. Local reads only, so it can be the last check before the
        request."""
        record = self.setup_record(setup)
        look = record.get("look")
        check(not look or os.path.isfile(look), f"{NO_LOOK} {GET_LOOK}")
        training_folder(Path(record["folder"]))
        return new_folder(Path(record["output"]["path"]), record["output"]["name"])

    def setup_facts(self, setup, launch):
        """What a start plan says about its setup."""
        record = self.setup_record(setup)
        check_destination(launch, record["values"])
        check(
            not record["values"].get(LOOK)
            or look_file(launch) == record.get("look") is not None,
            "The preview look's file changed place since the setup. Make a new one with "
            "plan_new_training.",
        )
        root, below = training_folder(Path(record["folder"]))
        place = self.output_root(record["output"]["root"])
        return dict(
            setup=setup,
            folder=root.text(below),
            output=place.text(record["output"]["name"]),
            checks=folder_checks(Path(record["folder"]), record["values"]),
        )


# -- the base


def without_person(schema, defaults, source, words):
    """(values, dropped): the source's settings without the folder, files and person they were
    made for. words: more names that would give the old person away."""
    values = schema.overlay(defaults, source, fill=True)
    words = {
        str(w or "").strip(", ").casefold() for w in (*words, *map(source.get, WORDS))
    }
    dropped, source = [], schema.with_flags(source)
    for key in dict.fromkeys((*schema.fields, *schema.setters, *source)):
        item, value = schema.fields.get(key), source.get(key)
        known = item is not None or key in schema.setters
        if known and not belongs(schema, key) and stays(schema, key, value, words):
            continue
        values.pop(key, None)
        if item:
            values[key] = item.default
        unset = value in (None, "") or key.startswith("_")
        unset |= value is False and item is None
        if not unset and not (item and settings_form.equal(item, item.default, value)):
            row = dict(key=key, label=schema.label(key))
            was = plain_value(schema, key, value)
            dropped.append(row if was is None else dict(row, was=was))
    return values, dropped


def plain_value(schema, key, value):
    """A dropped value that cannot tell whose it was: a switch, one of the form's own choices or
    a number in a numeric box. None for any text, name or path."""
    item = schema.fields.get(key)
    if item is None:  # a hidden flag that a choice sets
        owner = schema.fields.get(schema.setters.get(key))
        offered = [v.get(key) for v in owner.sets.values()] if owner else []
        return value if any(value is x or value == x for x in offered) else None
    if item.is_path:
        return None
    if item.kind == "check":
        return bool(value)
    if value in item.choices:
        return value
    return settings_form.number(value) if item.numeric else None


def dop_on(values):
    mode = settings_form.modes(values)
    return mode["dop"] and not mode["regularisation"]


def dop_word(schema, values, changes, word):
    """DOP's own trigger word box, filled with the setup's word. Left empty, upstream _plan()
    takes the word saved for the folder or else guesses one from the captions, before it looks
    at the form's. FAMILY_SUBJECT_FIX only shows that box in the form."""
    if not word or not dop_on(values) or DOP_WORD in changes:
        return {}
    filled = {DOP_WORD: word, "FAMILY_SUBJECT_FIX": True}
    return {k: v for k, v in filled.items() if k in schema.fields and k not in changes}


def dop_checks(schema, values, changes, dropped):
    """The base trained with DOP, which was dropped with its class word: offer it again."""
    was = {d["key"]: d.get("was") for d in dropped}
    mode = settings_form.PEOPLE
    if not dop_on(was) or dop_on(values) or mode in changes:
        return []
    sets = schema.fields[mode].sets if mode in schema.fields else {}
    choice = next(
        (k for k, v in sets.items() if v.get("FAMILY_DOP") and not v.get(ISOLATION)),
        None,
    )
    if not choice:
        return []
    return [
        dict(
            text="The base trained with DOP, which keeps the subject out of prompts without the "
            "trigger word. It was dropped, because its class word describes the old subject.",
            fix=f'To use it again, set {mode} to "{choice}" and FAMILY_DOP_CLASS to what this '
            "subject is in one word, such as woman, man or dog.",
        )
    ]


def belongs(schema, key):
    item = schema.fields.get(key)
    return (
        key in FOLDER_KEYS | ABOUT_FOLDER
        or key.startswith("METADATA_")
        or schema.stays(key)
        or bool(item and item.other_kind)
    )


def stays(schema, key, value, words):
    """Whether a setting outside belongs() is technical, so that it cannot tell whose it was.
    Any other text goes, whatever it says."""
    if isinstance(value, (list, dict)):  # the block picker: block names and switches
        item = schema.fields.get(key)
        return (
            bool(item and item.kind == "blocks")
            and isinstance(value, dict)
            and all(
                BLOCK.fullmatch(k) and isinstance(v, (bool, int, float))
                for k, v in value.items()
            )
            and not names_person(" ".join(value), words)
        )
    if not isinstance(value, str) or value == "":
        return True
    if plain_value(schema, key, value) is not None:
        return True
    if key in schema.fields and value == schema.fields[key].default:
        return True
    if key == "OPTIMIZER_ARGS":
        parts = TUPLE.sub("0", value).split()
        technical = all(ARGUMENT.fullmatch(p.rstrip(",")) for p in parts)
    else:
        technical = bool(FIGURES.fullmatch(value))
    return technical and not names_person(value, words)


def names_person(text, words):
    """Whether a text holds one of the old names. A short word or a number is part of many
    others, so it counts only on its own."""
    text = text.casefold()
    return any(
        re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text)
        if len(w) < SHORTEST_WORD or settings_form.number(w) is not None
        else w in text
        for w in words
        if w
    )


def look_file(launch):
    """The preview look's file as the trainer command names it, None unless it is there."""
    named = flags(training(launch), "--preview_lora")
    found = named and os.path.isabs(named[0]) and os.path.isfile(named[0])
    return named[0] if found else None


def one_subject(values):
    check(
        settings_form.subjects(values) == 1,
        "A new setup trains one subject: the folders of further subjects cannot be named here. "
        "Set that up in Fizgig.",
    )
    check(
        not values.get(settings_form.REG),
        "A new setup trains without regularisation pictures: their folder cannot be named "
        "here. Set that up in Fizgig.",
    )
    check(not values.get(RESUME), "A new setup cannot carry an earlier run on.")


def check_destination(launch, values):
    cmd = training(launch)
    check(
        flags(cmd, "--output_dir") == [values[OUTPUT]]
        and flags(cmd, "--output_name") == [values[NAME]],
        "Fizgig would write to another output folder or name than this setup's. Use Fizgig's "
        "own page.",
    )


# -- the folder


def folder_checks(folder, values):
    """What the pictures still need, each with the tool that fixes it. No name leaves here."""
    ext = str(values.get(CAPTION_EXT) or ".txt").strip()
    snap = snapshot(folder, ext if ext.startswith(".") else "." + ext)
    total = len(snap.pictures)
    if not total:
        return [
            dict(
                text="The folder holds no pictures.",
                fix="Choose another folder, or put pictures in it.",
            )
        ]
    found = [decode(*read_bounded(snap.caption_path(p))) for p in snap.pictures]
    checks = []
    if bare := sum(state in ("missing", "empty") for state, _ in found):
        checks.append(
            dict(
                text=f"{bare} of {total} pictures have no caption. Fizgig starts no run while a "
                "caption file is missing, and trains an empty one as no text.",
                fix="plan_recaption writes captions with AI, plan_caption_edit takes your own.",
            )
        )
    if odd := sum(state not in ("ok", "missing", "empty") for state, _ in found):
        checks.append(
            dict(
                text=f"{odd} of {total} captions cannot be read as UTF-8 text here.",
                fix="Look at them with inspect_dataset and on Fizgig's Captions tab.",
            )
        )
    texts = [text for state, text in found if state == "ok"]
    words = word_checks(texts, values.get(TRIGGER), guessed(values))
    return checks + words + mask_checks(snap, values)


def guessed(values):
    """Whether Fizgig would guess the word that DOP takes out of the captions."""
    return dop_on(values) and not values.get(DOP_WORD)


def word_checks(texts, word, guess=False):
    if not word:
        return [
            dict(
                text="No trigger word is known for this folder."
                + (" DOP needs it, and Fizgig would guess it." if guess else ""),
                fix="Call plan_new_training again with trigger, the word its captions use.",
            )
        ]
    pattern = re.compile(r"(?<!\w)" + re.escape(word) + r"(?!\w)", re.I)
    lacking = sum(not pattern.search(t) for t in texts)
    if not lacking:
        return []
    return [
        dict(
            text=f"{lacking} of {len(texts)} captions do not contain the trigger word.",
            fix="plan_caption_edit can add it to the start of the captions.",
        )
    ]


def mask_checks(snap, values):
    total, masked = len(snap.pictures), sum(bool(p.mask) for p in snap.pictures)
    if not values.get(MASKED):
        text = f"{masked} of {total} pictures have a mask, but masked training is off."
        fix = f"Set {MASKED} to true in changes to use them."
        return [dict(text=text, fix=fix)] if masked else []
    if masked == total:
        return []
    return [
        dict(
            text=f"Masked training is on, but {total - masked} of {total} pictures have no "
            "mask. "
            + ("Those train whole." if masked else "Fizgig refuses such a run."),
            fix="plan_masks makes masks.",
        )
    ]
