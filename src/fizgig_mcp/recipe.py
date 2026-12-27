"""What a run actually trained with, read from its LoRA file, against the form it recorded.

A run's history keeps the settings it was asked for. The trainer writes what it did into the file:
fizgig_training_config (training/metadata.py training_metadata() at 56dfb585, its training_spec
built in families/train.py metadata()) beside the older ss_* keys. The file is untrusted text, so
only numbers, switches and single tokens leave here.
"""

import json
import math

from .catalog import Handle
from .client import Problem
from .settings_effects import TOKEN
from .settings_form import REG, TRIGGER, modes, number, subjects
from .training import trigger_word

RECORD = "fizgig_training_config"
RECORD_LIMIT = 2**18  # characters
WHOLE_LIMIT = 2**63
RATE_TOLERANCE = 1e-4  # ss_learning_rate keeps six digits
COMPARED = "compared"
OWN_TRIGGER = "METADATA_TRIGGER_PHRASE"
NO_RECORD = (
    "The file has no Fizgig training record, so DOP, optimizer and precision cannot be "
    "confirmed."
)
# A precision label's words, most specific first (PRECISION_LABELS and the models' own labels).
PRECISIONS = (
    ("hqq", "hqq"),
    ("nf4", "nf4"),
    ("4-bit", "nf4"),
    ("int8", "int8"),
    ("bf16", "bf16"),
)
# Form setting -> recipe field, for plain numbers.
NUMBERS = {
    "MAX_TRAIN_EPOCHS": "epochs",
    "SEED": "seed",
    "GRADIENT_ACCUMULATION": "gradient_accumulation",
}
SIZES = {"NETWORK_DIM": "rank", "NETWORK_ALPHA": "alpha"}
FACTOR = {"LOKR_FACTOR": "lokr_factor"}
SWITCHES = {"FACE_BOOST": "face_boost", "MASKED_TRAINING": "masked_training"}


# -- reading the file


def figure(*values):
    """The first value that is a finite number, as an int when whole."""
    for value in values:
        found = number(value)
        if found is not None:
            return found if abs(found) < WHOLE_LIMIT else float(found)
    return None


def token(value):
    if not isinstance(value, str) or not value:
        return None
    return value if TOKEN.fullmatch(value) else "hidden"


def switch(value):
    return value if isinstance(value, bool) else None


def section(source, name):
    found = source.get(name)
    return found if isinstance(found, dict) else {}


def record(meta):
    """The file's Fizgig training record, or {} when it is absent or malformed."""
    raw = meta.get(RECORD)
    if not isinstance(raw, str) or len(raw) > RECORD_LIMIT:
        return {}
    try:
        found = json.loads(raw)
    except (ValueError, RecursionError):
        return {}
    return found if isinstance(found, dict) else {}


def effective(meta):
    """The public recipe. None means the file does not record it."""
    cfg = record(meta)
    spec = section(cfg, "training_spec")
    features = section(spec, "training_features")
    optimizer = section(spec, "optimizer")
    network = section(spec, "network")
    memory = section(spec, "memory")
    kind = token(network.get("type"))
    if kind is None and "ss_lokr_factor" in meta:
        kind = "lokr"
    lokr = kind == "lokr"  # ss_network_dim then holds the LoKR factor
    images = figure(
        features.get("regularisation_images"), meta.get("ss_fizgig_reg_images")
    )
    adaptive = switch(optimizer.get("adaptive_lr"))
    if adaptive:
        adaptive = [figure(optimizer.get(f"adaptive_lr_{x}")) for x in ("min", "max")]
    return dict(
        source="training record" if spec else "basic metadata",
        dop=switch(features.get("dop")),
        regularisation=None if images is None else images > 0,
        regularisation_images=images,
        face_boost=switch(features.get("face_boost")),
        masked_training=switch(features.get("masked_training")),
        optimizer=token(optimizer.get("type")),
        learning_rate=figure(
            optimizer.get("learning_rate"), meta.get("ss_learning_rate")
        ),
        adaptive_lr=adaptive,
        ema=figure(optimizer.get("ema_decay")),
        network=kind,
        rank=None if lokr else figure(network.get("rank"), meta.get("ss_network_dim")),
        alpha=None
        if lokr
        else figure(network.get("alpha"), meta.get("ss_network_alpha")),
        lokr_factor=figure(network.get("lokr_factor"), meta.get("ss_lokr_factor")),
        base_precision=token(cfg.get("base_precision"))
        or token(memory.get("base_precision"))
        or token(meta.get("ss_base_precision")),
        batch=figure(meta.get("ss_batch_size_per_device")),
        gradient_accumulation=figure(meta.get("ss_gradient_accumulation_steps")),
        seed=figure(meta.get("ss_seed")),
        epoch=figure(cfg.get("epoch"), meta.get("ss_epoch")),
        epochs=figure(cfg.get("epochs"), meta.get("ss_num_epochs")),
        steps=figure(cfg.get("steps"), meta.get("ss_steps")),
        max_steps=figure(cfg.get("max_steps"), meta.get("ss_max_train_steps")),
    )


# -- comparing


def close(a, b):
    return math.isclose(a, b, rel_tol=RATE_TOLERANCE)


def text(value):
    """A recorded or effective value as a warning may carry it."""
    found = figure(value)
    if found is not None:
        return str(found) if isinstance(found, int) else f"{found:g}"
    return token(value) or "another value"


def on(value):
    return "on" if value else "off"


def is_auto(value):
    return str(value or "").strip().lower().startswith("auto")


def differs(label, asked, got, why=""):
    return (
        f"The run requested {label} {text(asked)}, but the file says {text(got)}{why}."
    )


class Comparison:
    """One recorded form against one recipe. Only settings this model offers are compared."""

    def __init__(self, schema, values, ran):
        self.schema = schema
        self.ran = ran
        self.asked = {
            k: v
            for k, v in schema.with_flags(values).items()
            if k in schema.fields or k in schema.setters
        }

    def label(self, key):
        return self.schema.label(key)

    def warnings(self):
        recorded = self.ran["source"] == "training record"
        return [
            *(() if recorded else (NO_RECORD,)),
            *self.subject_card(),
            *self.numbers(NUMBERS),
            *self.network(),
            *self.rates(),
            *self.choices(),
            *self.batch(),
            *self.switches(),
        ]

    def subject_card(self):
        mode, ran, found = modes(self.asked), self.ran, []
        if {"FAMILY_DOP", "FAMILY_MULTI_PERSON"} & set(self.asked):
            if ran["dop"] is not None and ran["dop"] != mode["dop"]:
                name = "Isolation" if mode["isolation"] else "DOP"
                why = ": regularisation was on" if ran["regularisation"] else ""
                found.append(
                    f"The run requested {name} {on(mode['dop'])}, but the file says DOP "
                    f"{on(ran['dop'])}{why if mode['dop'] else ''}."
                )
        wanted, got = mode["regularisation"], ran["regularisation"]
        if REG in self.asked and got is not None and got != wanted:
            count = ran["regularisation_images"] if got else "no"
            found.append(
                f"The run requested regularisation {on(wanted)}, but the file lists "
                f"{count} regularisation pictures."
            )
        return found

    def numbers(self, keys):
        found = []
        for key, field in keys.items():
            asked, got = figure(self.asked.get(key)), self.ran[field]
            if asked is not None and got is not None and asked != got:
                found.append(differs(self.label(key), asked, got))
        return found

    def network(self):
        """LoKR hides the rank and alpha boxes, and a LoRA hides the LoKR factor."""
        label = str(self.asked.get("NETWORK_TYPE") or "").lower()
        wanted = next((x for x in ("lokr", "lora") if label.startswith(x)), None)
        got = self.ran["network"]
        if wanted and got and wanted != got.lower():
            return [differs(self.label("NETWORK_TYPE"), wanted, got)]
        if "lokr" not in (wanted, got):
            return self.numbers(SIZES)
        return self.numbers(FACTOR) if wanted == got else []

    def adaptive_start(self):
        """Adaptive LR starts at the geometric midpoint of its limits (families/train.py)."""
        low, high = self.ran["adaptive_lr"]
        got = self.ran["learning_rate"]
        if None in (low, high, got) or not 0 < low <= high:
            return []
        limits = f"from {text(low)} to {text(high)}"
        if (got < low and not close(got, low)) or (got > high and not close(got, high)):
            return [
                f"Adaptive LR ran {limits}, but the file says it started at {text(got)}, "
                "outside that range."
            ]
        start = math.sqrt(low) * math.sqrt(high)
        if close(start, got):
            return []
        return [
            f"Adaptive LR {limits} starts at {text(start)}, but the file says {text(got)}."
        ]

    def rates(self):
        ran, found = self.ran["adaptive_lr"], []
        asked = bool(self.asked.get("ADAPTIVE_LR"))
        if "ADAPTIVE_LR" in self.asked and ran is not None and bool(ran) != asked:
            found.append(
                f"The run requested {self.label('ADAPTIVE_LR')} {on(asked)}, but the file "
                f"says {on(ran)}."
            )
        if ran and asked:
            for key, got in zip(
                ("ADAPTIVE_LR_MIN", "ADAPTIVE_LR_MAX"), ran, strict=True
            ):
                limit = figure(*str(self.asked.get(key) or "").split()[:1])
                if None not in (limit, got) and not close(limit, got):
                    found.append(differs(self.label(key), limit, got))
        if asked and ran is not False:  # the form hides the Learning Rate box
            return [*found, *(self.adaptive_start() if ran else ())]
        label = self.label("LEARNING_RATE")
        rate, got = figure(self.asked.get("LEARNING_RATE")), self.ran["learning_rate"]
        if rate is None or got is None or close(rate, got):
            return found
        if ran:
            found.append(
                f"The run requested {label} {text(rate)}, but Adaptive LR was on: the run "
                f"started at {text(got)} and that box was ignored."
            )
        else:
            found.append(differs(label, rate, got))
        return found

    def choices(self):
        found = []
        asked, got = self.asked.get("OPTIMIZER_TYPE"), self.ran["optimizer"]
        if asked and got and str(asked).strip().lower() != got.lower():
            found.append(differs(self.label("OPTIMIZER_TYPE"), asked, got))
        asked, got = self.asked.get("FAMILY_PRECISION"), self.ran["base_precision"]
        label = self.label("FAMILY_PRECISION")
        if is_auto(asked) and got:
            found.append(f"{label} was left on Auto: the run trained with {got}.")
        elif got:
            words = str(asked or "").lower()
            wanted = next((key for word, key in PRECISIONS if word in words), None)
            if wanted and wanted != got.lower():
                found.append(differs(label, wanted, got))
        return found

    def batch(self):
        asked, got = self.asked.get("BATCH_SIZE"), self.ran["batch"]
        label = self.label("BATCH_SIZE")
        if got is None:
            return []
        if is_auto(asked):
            return [f"{label} was left on Auto: the run trained with {got}."]
        wanted = figure(asked)
        if wanted is None or wanted == got:
            return []
        why = (
            ": DOP and Isolation train one picture a step"
            if self.ran["dop"] and got == 1
            else ""
        )
        return [differs(label, wanted, got, why)]

    def switches(self):
        found = []
        for key, field in SWITCHES.items():
            got = self.ran[field]
            if key in self.asked and got is not None and bool(self.asked[key]) != got:
                found.append(
                    f"The run requested {self.label(key)} {on(self.asked[key])}, but the "
                    f"file says {on(got)}."
                )
        wanted, got = self.asked.get("FAMILY_EMA"), self.ran["ema"]
        first = str(wanted or "").split()[:1]
        if first == ["Short"] and got == 0:  # its decay depends on the run's length
            label = self.label("FAMILY_EMA")
            found.append(f"The run requested {label} on, but the file says off.")
        decay = 0 if first == ["Off"] else figure(*first)
        if decay is not None and got is not None and not close(decay, got):
            found.append(differs(self.label("FAMILY_EMA"), decay, got))
        return found


def trigger_warnings(values, meta):
    """Whether the file's trigger word is another one. Neither word is ever repeated."""
    theirs = trigger_word(meta.get("modelspec.trigger_phrase"))
    if TRIGGER not in values or not theirs:
        return []
    if modes(values)["isolation"] or subjects(values) > 1:
        return []  # several words, or Isolation's fused ones
    expected = trigger_word(values.get(OWN_TRIGGER)) or trigger_word(values[TRIGGER])
    if theirs == expected:
        return []
    return [
        "The trigger word in the file differs from the recorded form's. The training "
        "folder's word may have replaced it."
    ]


def mismatches(schema, values, ran):
    return Comparison(schema, values, ran).warnings()


class Recipes:
    """Base of TrainingSettings, beside Catalog and TrainingEvidence in the Workbench."""

    def inspect_lora(self, checkpoint: Handle):
        """Identify a LoRA, its block IDs and any matching local Profiler sidecar. effective_recipe is what the file says it trained with (null: not recorded). For a run's own checkpoint, warnings lists every difference from the settings that run recorded."""
        result, meta = self.lora_facts(checkpoint)
        ran = effective(meta)
        status, warnings = self.recorded_check(checkpoint, result["family"], meta, ran)
        return dict(
            **result, effective_recipe=ran, recorded_form=status, warnings=warnings
        )

    def recorded_check(self, checkpoint, family, meta, ran):
        """(status, warnings): the owning run's recorded form against its file."""
        run = self.store.get("ckpt", checkpoint)["run"]
        if not run:
            return "Not compared: this file has no training run here.", []
        try:
            values = self.history(run)[1].get("values")
            if not isinstance(values, dict) or not values:
                return "Not compared: the run recorded no settings.", []
            schema = self.form_schema(family)[0]
        except Problem as e:
            return f"Not compared: {e}", []
        if not schema.standard(schema.complete(values)):
            return "Not compared: the run was not a Standard LoRA.", []
        return COMPARED, mismatches(schema, values, ran) + trigger_warnings(
            schema.with_flags(values), meta
        )

    def run_recipe(self, run):
        """The recipe of a run's newest LoRA, as fields for a comparison reply."""
        checkpoint = None
        try:
            self.history(run)  # the folder's files belong to its newest run
            items = self.list_checkpoints(run=run, limit=50)["items"]
            newest = next((x for x in items if x["kind"] == "lora"), None)
            if newest is None:
                raise Problem("The run has no saved LoRA.")
            checkpoint = newest["checkpoint"]
            path = self.resolve(checkpoint)
            meta = self.api("metadata", path=str(path))["meta"] or {}
        except Problem as e:
            status = f"Not compared: {e}"
            return dict(
                checkpoint=checkpoint, effective_recipe=None, recorded_form=status
            ), []
        ran = effective(meta)
        family = self.store.get("run", run)["family"]
        status, warnings = self.recorded_check(checkpoint, family, meta, ran)
        if None not in (ran["epoch"], ran["epochs"]) and ran["epoch"] < ran["epochs"]:
            warnings = [
                *warnings,
                f"The run's newest file is from epoch {ran['epoch']} of {ran['epochs']}.",
            ]
        found = dict(checkpoint=checkpoint, effective_recipe=ran, recorded_form=status)
        return found, warnings
