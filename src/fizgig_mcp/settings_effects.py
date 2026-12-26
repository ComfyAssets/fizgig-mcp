"""What a proposed training form would really run, from upstream's plan and form rules.

POST /api/plan (server.py 56dfb585) returns the trainer command without starting anything, so its
flags (families/launch.py train_command) show what the form's values become at launch.
"""

import re

from .settings_form import (
    RESUME,
    TRIGGER,
    empty_classes,
    modes,
    number,
    same,
    subjects,
)

TOKEN = re.compile(r"[\w.+-]{1,64}")
BLOCK_LIST = re.compile(r"[\w., -]+")
WORDS = re.compile(r"[\w ,'-]{0,200}")
BLOCK_RANGE = re.compile(r"(\d{1,4})-(\d{1,4})")
ONE_A_STEP = "Batch size becomes 1: DOP and Isolation train one picture a step."
DISTILL = "H3_DISTILL"
# When the run saves and previews: shown only if the trainer command has it.
SCHEDULE = {
    "save_every_epochs": "--save_every_n_epochs",
    "save_until_epoch": "--save_until_epoch",
    "save_every_epochs_after": "--save_every_n_epochs_after",
    "preview_every_epochs": "--sample_every_n_epochs",
    "preview_until_epoch": "--sample_until_epoch",
    "preview_every_epochs_after": "--sample_every_n_epochs_after",
}
# Greyed out by form.py state() above batch size 1, which is never asked with the real batch
# size (training_settings.SAFE). H3_DISTILL is upstream's only batch_off option.
BATCH_OFF = frozenset({"STAGE_MP", "STAGE_UNTIL", "MASK_PRIOR", DISTILL})


def chosen_batch(schema, values):
    """Pictures a step as the form asks for them: a number, or "auto" where the model offers it."""
    text = str(values.get("BATCH_SIZE") or "1").strip().lower()
    if text != "auto":
        return int(number(text) or 1)
    item = schema.fields.get("BATCH_SIZE")
    offered = item and any(str(c).lower() == "auto" for c in item.choices)
    return "auto" if offered else 1


def block_count(text):
    """How many blocks --train_blocks names ("3-12, 22" or ids). None means every block."""
    if text in (None, "hidden"):
        return text
    blocks = set()
    for part in filter(None, (x.strip() for x in text.split(","))):
        if part.lower() == "all":
            return None
        if span := BLOCK_RANGE.fullmatch(part):
            blocks |= {str(n) for n in range(int(span[1]), int(span[2]) + 1)}
        else:
            blocks.add(part)
    return len(blocks) or None


def from_form(schema, values):
    """The switches alone, for when Fizgig returns no trainer command."""
    mode = modes(values)
    reg = mode["regularisation"]
    dop = mode["dop"] and not reg
    return dict(
        source="form rules",
        dop=dop,
        isolation=mode["isolation"] and not reg,
        regularisation=reg,
        subjects=1 if reg else subjects(values),
        batch=1 if dop else chosen_batch(schema, values),
    )


def from_plan(plan, schema, values):
    """The Training command's flags, or the form rules when upstream reports problems."""
    result = from_form(schema, values)
    stages = plan.get("stages") or [] if plan else []
    cmd = next((s["cmd"] for s in stages if s.get("name") == "Training"), None)
    if not isinstance(cmd, list):
        return result
    cmd = [str(x) for x in cmd]

    def flag(name, pattern=TOKEN):
        """The flag's value, written as two tokens or as --name=value."""
        for token, following in zip(cmd, [*cmd[1:], None], strict=True):
            joined = token.startswith(f"{name}=")
            value = token.partition("=")[2] if joined else following
            if (joined or token == name) and value is not None:
                return value if pattern.fullmatch(value) else "hidden"
        return None

    adaptive = "--adaptive_lr" in cmd
    result.update(
        source="trainer command",
        dop="--dop" in cmd,
        isolation=result["isolation"] and "--dop" in cmd,
        regularisation="--reg_lr_multiplier" in cmd,
        regularisation_per_epoch=flag("--reg_per_epoch"),
        precision=flag("--precision"),
        optimizer=flag("--optimizer_type"),
        learning_rate=None if adaptive else flag("--learning_rate"),
        adaptive_lr=[flag("--adaptive_lr_min"), flag("--adaptive_lr_max")]
        if adaptive
        else None,
        network=flag("--network_type") or "lora",
        rank=flag("--network_dim"),
        alpha=flag("--network_alpha"),
        epochs=flag("--max_train_epochs"),
        ema=flag("--ema_decay"),
        face_boost="--face_weight" in cmd,
        trained_blocks=block_count(flag("--train_blocks", BLOCK_LIST)),
        resumes="--resume" in cmd,
    )
    result.update({k: v for k, name in SCHEDULE.items() if (v := flag(name))})
    # Isolation reads its classes from the captions, so only DOP's own boxes are shown.
    if result["dop"] and not result["isolation"]:
        result["dop_class"] = flag("--dop_class", WORDS) or ""
    batch = re.search(
        r"^\s*batch_size\s*=\s*(\d+)", str(plan.get("dataset_toml")), re.M
    )
    if "--batch_size_auto" in cmd:
        result["batch"] = "auto"
    elif batch:
        result["batch"] = int(batch[1])
    return result


def subject_warnings(values, run):
    mode = modes(values)
    found = []
    if mode["regularisation"]:
        lost = ["Isolation" if mode["isolation"] else "DOP"] if mode["dop"] else []
        lost += ["the extra subjects"] if subjects(values) > 1 else []
        if lost:
            found.append(
                f"Regularisation is on, so {' and '.join(lost)} will not run. "
                "The form keeps those choices."
            )
        return found
    if empty := empty_classes(values):
        found.append(
            f"DOP is on with an empty subject class ({', '.join(empty)}): the trigger word "
            "is removed from the preservation captions, not replaced."
        )
    hidden = [
        n
        for n in range(1, subjects(values) + 1)
        if str(values.get("FAMILY_DOP_TRIGGER" + ("" if n == 1 else str(n))) or "")
    ]
    if mode["dop"] and hidden and not values.get("FAMILY_SUBJECT_FIX"):
        found.append(
            "A hidden trigger word box on the Subjects card is filled in and still used. "
            "Tick FAMILY_SUBJECT_FIX to see it."
        )
    if mode["dop"] and not run["dop"]:
        found.append("DOP is on, but Fizgig would train without it.")
    return found


def replaced_warnings(schema, values, changes, run):
    """Settings the run ignores or replaces without saying so on the page."""
    found = []
    batch = chosen_batch(schema, values)
    if batch != 1 and run["batch"] == 1:
        found.append(
            ONE_A_STEP
            if run["dop"]
            else "Batch size becomes 1 with the current settings."
        )
    elif batch != "auto" and batch > 1:
        found.append(
            "Batch size above 1 turns off the smaller-start and outside-mask options."
        )
        if values.get(DISTILL) and DISTILL in schema.fields:
            found.append("Batch size above 1 turns off reference distillation.")
    precision = schema.fields.get("FAMILY_PRECISION")
    value = values.get("FAMILY_PRECISION")
    if precision and precision.choices and value not in precision.choices:
        found.append(
            "The saved precision is not one Fizgig offers now, so it becomes Auto."
        )
    if run["source"] == "form rules":
        return found
    if run.get("dop_class") == "" and not empty_classes(values):
        found.append(
            "Fizgig found no trigger word for DOP to replace, so the subject class is unused."
        )
    if (
        precision
        and value in precision.choices
        and run["precision"] == "auto"
        and not str(value).lower().startswith("auto")
    ):
        found.append("Fizgig would choose the precision itself (Auto).")
    if run["adaptive_lr"] and "LEARNING_RATE" in changes:
        found.append("Adaptive LR is on, so Learning Rate is ignored.")
    rate = number(values.get("LEARNING_RATE"))
    if run["learning_rate"] and rate != number(run["learning_rate"]):
        found.append(f"Learning Rate runs as {run['learning_rate']}.")
    optimizer = values.get("OPTIMIZER_TYPE")
    if run["optimizer"] and optimizer and run["optimizer"] != optimizer:
        found.append(
            f"The run trains with {run['optimizer']}, not the chosen optimizer."
        )
    if values.get("FACE_BOOST") and not run["face_boost"]:
        found.append("Face Boost is on but would do nothing at these settings.")
    return found


def warnings(schema, values, changes, run, state, folder_trigger):
    found = subject_warnings(values, run)
    found += replaced_warnings(schema, values, changes, run)
    if folder_trigger and folder_trigger != str(values.get(TRIGGER) or "").strip(", "):
        found.append(
            "The trigger word saved for the training folder differs from the form's. "
            "The folder's word is used."
        )
    if values.get(RESUME):
        found.append(
            "The Resume Training box holds a saved state: Start would carry that run on. "
            "Clear it in Fizgig for a new run."
        )
    batched = run["batch"] != "auto" and run["batch"] > 1
    disabled = {*state["disabled"], *(BATCH_OFF if batched else ())}
    for word, keys in (("greyed out", disabled), ("hidden", state["hidden"])):
        off = [k for k in changes if k in keys]
        if off:
            found.append(
                f"{', '.join(off)}: {word} in the form with these settings, so the change "
                "may have no effect."
            )
    stale = [
        k
        for k in changes
        if k in schema.fields
        and schema.fields[k].kind in ("choice", "radio")
        and not any(same(values[k], c) for c in schema.fields[k].choices)
    ]
    if stale:
        found.append(f"{', '.join(stale)} holds a value Fizgig no longer offers.")
    return found
