"""The form a start would send and everything a launch reads besides it, checked before any start.

lifecycle.py uses it for a start and a resume, search_plan.py for the trials of a search.
Nothing here starts, saves or changes anything: POST /api/plan is Fizgig's dry run.
"""

import os
from pathlib import Path

from . import settings_form
from .client import Problem, digest
from .jobs import check
from .launch_command import (
    check_command,
    command_files,
    model_stamp,
    uses_face_finder,
)
from .training_settings import SavedForm


def texts(value):
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def launch_digest(launch):
    """Everything Fizgig's dry run says a launch would do, its exact warnings included."""
    return digest(
        [launch["stages"], launch.get("dataset_toml"), sorted(launch["warnings"])]
    )


STALE_FORM = (
    "Fizgig's form rules would still change this form. Open it in Fizgig, or save it with "
    "plan_training_settings, then preview again."
)
STALE_SETUP = (
    "Fizgig's form rules would now change this setup. Make a new one with "
    "plan_new_training."
)


class StartForm:
    """Base of Lifecycle, beside TrainingSettings in the Workbench."""

    def startable_form(self, trial=None, setup=None):
        """The saved form exactly as the page would send it, or a refusal. A trial of an
        approved search and a setup for a new folder bring their own values instead, and the
        saved form is not used."""
        if trial:
            return self.checked_form(self.trial_form(trial))
        if setup:
            return self.checked_form(self.setup_form(setup), STALE_SETUP)
        return self.checked_form(self.saved_form())

    def checked_form(self, saved, stale=STALE_FORM):
        schema, form_digest = self.form_schema(saved.family)
        values = schema.complete(saved.values)
        self.standard_form(schema, values)
        check(
            not str(values.get(settings_form.RESUME) or "").strip(),
            "The Resume Training box holds a saved state, so a start would carry that run on. "
            "Clear it in Fizgig for a new run.",
        )
        check(
            str(values.get(settings_form.NAME) or "").strip(),
            "The form has no LoRA name. Set one in Fizgig first.",
        )
        _, forced, state = self.settle(schema, saved, values)
        check(not [k for k in forced if not k.startswith("_")], stale)
        return saved, schema, form_digest, values, state

    @staticmethod
    def private_texts(schema, values, folder, trigger):
        paths = [folder]
        paths += [
            values[f.key]
            for f in schema.fields.values()
            if f.is_path and isinstance(values.get(f.key), str)
        ]
        names = [Path(p.replace("\\", "/")).name for p in paths]
        return settings_form.private_text(
            schema, values, (trigger.strip(", "), *paths, *names)
        )

    def dry_run(self, family, values, folder, private):
        """Fizgig's own launch check of exactly these settings. It starts nothing."""
        launch = self.launch_plan(SavedForm(family, folder, values, ""), values)
        check(
            launch is not None,
            "Detail crops are on for this folder, or their switch cannot be read, so Fizgig's "
            "dry run could change the dataset and these settings cannot be checked. Use "
            "Fizgig's own page.",
        )
        self.check_launch(launch, private)
        return launch

    def preferences(self):
        """What every launch, or the trainer itself, reads again from Preferences."""
        prefs = self.api("prefs")
        names = ("models", "settings", "abs", "output_default", "cuda_device")
        captioner = (prefs.get("captioner") or {}).get("path")
        main = (prefs.get("captioning") or {}).get("main")
        locked = prefs.get("gpu_env_locked")
        return [*(prefs.get(k) for k in names), locked, captioner, main]

    def launch_inputs(self, launch):
        """The command, the preferences behind it and the model files it would read."""
        return [
            launch_digest(launch),
            self.preferences(),
            command_files(launch),
            self.face_finder() if uses_face_finder(launch) else None,
        ]

    def face_finder(self):
        """Face Boost finds faces with Image Prep's settings, which no command names."""
        found = self.api("prep/options").get("face_settings")
        check(
            isinstance(found, dict) and isinstance(found.get("detector"), str),
            "Face Boost is on and Fizgig's face settings cannot be read. Use Fizgig's own "
            "page.",
        )
        named = [str(found.get(k) or "") for k in ("yolo_model", "local_model")]
        files = [p for p in named if p]
        check(
            all(map(os.path.isabs, files)),
            "The face finder's YOLO model needs its full path in Fizgig's Image Prep settings.",
        )
        try:
            stamps = [[p, model_stamp(p)] for p in files]
        except OSError:
            raise Problem(
                "A face finder model file cannot be read. Check Image Prep settings in Fizgig."
            ) from None
        return [found["detector"], stamps]

    @staticmethod
    def check_launch(launch, private):
        """Fizgig's dry run must have the known shape and no problem: a missing model file
        would start a download, and a name with files belongs to another run."""
        stages = launch.get("stages")
        check(
            all(texts(launch.get(k)) for k in ("problems", "warnings"))
            and isinstance(stages, list),
            "Fizgig's launch check has an unsupported shape. Use Fizgig's own page.",
        )
        if launch["problems"]:
            found = settings_form.redact(launch["problems"], private)
            raise Problem("Fizgig would not start these settings: " + " ".join(found))
        check(
            any(isinstance(s, dict) and s.get("name") == "Training" for s in stages),
            "Fizgig's launch check names no training step: unsupported. Use "
            "Fizgig's own page.",
        )
        check_command(launch)

    @staticmethod
    def preview_download(values):
        if not values.get("FAMILY_PREVIEW_LOOK"):
            return []
        return [
            "May download the preview look LoRA (about 2 GB) if it is not here yet."
        ]
