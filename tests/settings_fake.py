"""A synthetic Fizgig training form: routes and rules from shootthesound/Fizgig 56dfb585."""

import copy
import json

import httpx
from test_workbench import Fake

# Any of these reaching the fake is a failure, whatever the test asserts.
FORBIDDEN = frozenset(
    {
        "start",
        "stop",
        "resume",
        "runs/continue",
        "queue/add",
        "queue/start",
        "startup",
        "trigger",
        "folder_name",
        "preset/save",
        "captions/write_all",
    }
)
MODES = (
    "Off - a normal LoRA",
    "Leave the rest of the model alone",
    "Fizgig LoRA Isolation",
)
COUNTS = ("1 subject", "2 subjects")
PRIVATE_PROMPT = "zwxem standing in a private garden"
OWN_ARGS = {"muon": "momentum=0.95", "prodigy": "d_coef=1.0"}


def row(key, kind="entry", default="", choices=(), label=None, **extra):
    return dict(
        key=key,
        label=label or key.replace("_", " ").title(),
        kind=kind,
        default=default,
        choices=list(choices),
        hint="",
        **extra,
    )


def form():
    params = [
        row("_when_read", "note"),
        row(
            "FAMILY_KIND",
            "radio",
            "Standard LoRA",
            ["Standard LoRA", "Slider", "Fine-tune the whole model"],
            sets={"Fine-tune the whole model": {"OPTIMIZER_TYPE": "adafactor"}},
        ),
        row("LEARNING_RATE", default="4e-4", label="Learning Rate"),
        row("ADAPTIVE_LR", "check", False),
        row("ADAPTIVE_LR_MIN", "choice", "1e-5", ["1e-5", "5e-5", "1e-4"]),
        row("MAX_TRAIN_EPOCHS", default="12"),
        row("SEED", default="42"),
        row("NETWORK_DIM", default="4", label="Network Dim (Rank)"),
        row("NETWORK_ALPHA", default="4", label="Network Alpha"),
        row(
            "SAVE_EVERY_N_EPOCHS",
            "cadence",
            "1",
            parts=[
                dict(key="SAVE_LATER", default=False),
                dict(key="SAVE_UNTIL_EPOCH", default="10"),
            ],
        ),
        row("DATASET_MEGAPIXELS", "combo", "0.25", ["0.25", "0.5", "1.0"]),
        row("CONTEXT_LORA_PATH", "path"),
        row("CAPTION_TRIGGER_WORD"),
        row("FACE_BOOST", "check", False),
    ]
    subjects = [
        row(
            "FAMILY_SUBJECTS",
            "radio",
            COUNTS[0],
            COUNTS,
            sets={
                COUNTS[0]: {"FAMILY_MULTICONCEPT": False},
                COUNTS[1]: {
                    "FAMILY_MULTICONCEPT": True,
                    "FAMILY_CONCEPT_COUNT": COUNTS[1],
                },
            },
        ),
        row("_subject1_folder", "shown"),
        row(
            "FAMILY_PEOPLE_MODE",
            "radio",
            MODES[0],
            MODES,
            label="Your subject and other people",
            sets={
                MODES[0]: {"FAMILY_DOP": False, "FAMILY_MULTI_PERSON": False},
                MODES[1]: {"FAMILY_DOP": True, "FAMILY_MULTI_PERSON": False},
                MODES[2]: {"FAMILY_DOP": True, "FAMILY_MULTI_PERSON": True},
            },
        ),
        row("FAMILY_SUBJECT_FIX", "check", False),
        row("FAMILY_DOP_TRIGGER"),
        row("FAMILY_DOP_CLASS", label="Subject 1 - what they are"),
        row("FAMILY_DOP_CLASS2", label="Subject 2 - what they are"),
        row(
            "FAMILY_REG_ON",
            "check",
            False,
            label="Train with a regularisation dataset",
        ),
        row("FAMILY_REG_DIR", "folder", label="Regularisation pictures"),
    ]
    other = [
        row(
            "FAMILY_PRECISION",
            "choice",
            "Auto (recommended)",
            ["Auto (recommended)", "bf16", "INT8"],
        ),
        row(
            "OPTIMIZER_TYPE",
            "choice",
            "adamw8bit",
            ["adamw8bit", "muon", "prodigy", "automagic3"],
        ),
        row("OPTIMIZER_ARGS"),
        row("BATCH_SIZE", "combo", "1", ["1", "2", "4"]),
        row("RESUME_TRAINING", "folder"),
    ]
    samples = [
        row("SAMPLE_PROMPT", "text", "A high quality photo"),
        row("FAMILY_PREVIEW_LOOK", "check", False),
    ]
    cards = [
        ("output", "Output", [row("LORA_OUTPUT_DIR", "folder"), row("LORA_NAME")]),
        ("params", "Training Parameters", params),
        ("subjects", "Subjects", subjects),
        ("other", "Other Options", other),
        ("samples", "Samples", samples),
    ]
    return dict(
        sections=[
            dict(id=i, title=t, tab="training", rows=rows, collapsed=False)
            for i, t, rows in cards
        ],
        presets=[],
    )


class TrainingForm(Fake):
    """Upstream's saved form: any POST replaces one model's whole map, unvalidated."""

    def __init__(self, root):
        super().__init__(root)
        self.dataset = str(root / "dataset")
        self.schema = form()
        self.upstream_presets = {"Fast": {"LEARNING_RATE": 0.001, "LORA_NAME": "other"}}
        self.run_state = dict(running=False, state="idle", startup=None)
        self.state = dict(
            family="test",
            image_folder=self.dataset,
            values=dict(
                test=dict(
                    {"__SAMPLE_LIVE": True},
                    LORA_NAME="subject",
                    LORA_OUTPUT_DIR=str(root / "private-output"),
                    LEARNING_RATE="4e-4",
                    OPTIMIZER_TYPE="adamw8bit",
                    FAMILY_REG_ON=True,
                    FAMILY_REG_DIR=str(root / "private-reg"),
                    FAMILY_PEOPLE_MODE=MODES[0],
                    FAMILY_DOP=False,
                    FAMILY_MULTI_PERSON=False,
                    CAPTION_TRIGGER_WORD="zwxem",
                    SAMPLE_PROMPT=PRIVATE_PROMPT,
                    FUTURE_SETTING="kept",
                ),
                second=dict(LORA_NAME="untouched"),
            ),
            captions=dict(note="private captions"),
            prep={},
            last_run=dict(output_dir=str(root)),
        )
        self.run_values = dict(
            {"__opt_args": {}},
            LORA_NAME="earlier",
            LORA_OUTPUT_DIR=str(root / "run-output"),
            LEARNING_RATE="2e-4",
            MAX_TRAIN_EPOCHS="20",
            FAMILY_PEOPLE_MODE=MODES[1],
            FAMILY_DOP=True,
            FAMILY_DOP_CLASS="woman",
            RESUME_TRAINING=str(root / "old-state"),
        )
        self.run_folder = self.dataset
        self.later_runs = []
        self.folder_trigger = "zwxem"
        self.problems = []
        self.warnings = []
        self.lose = ""  # "before" or "after" the write is applied
        self.ack = {"ok": True}
        self.state_reads = 0
        self.on_state_read = None  # called with the number of reads before each answer
        self.after_write = None

    @property
    def saved(self):
        return self.state["values"]["test"]

    @property
    def writes(self):
        return [b for p, b in self.posts if p == "state"]

    def form_state(self, body):
        v = body["values"]
        # Upstream would start a 2 GB download or a planning subprocess here.
        assert v["FAMILY_PREVIEW_LOOK"] is False
        assert v["BATCH_SIZE"] == "1"
        assert v.get("FAMILY_KIND", "Standard LoRA") == "Standard LoRA"
        force, hidden, disabled = {}, [], []
        reg = bool(v.get("FAMILY_REG_ON"))
        if v.get("FAMILY_MULTI_PERSON") and not v.get("FAMILY_MULTICONCEPT"):
            if not reg:
                force.update(FAMILY_MULTI_PERSON=False, FAMILY_DOP=True)
                v = {**v, **force}
        mode = MODES[2 if v.get("FAMILY_MULTI_PERSON") else bool(v.get("FAMILY_DOP"))]
        if v.get("FAMILY_PEOPLE_MODE") != mode:
            force["FAMILY_PEOPLE_MODE"] = mode
        opt, args = v["OPTIMIZER_TYPE"], v.get("OPTIMIZER_ARGS", "")
        others = ["", *(a for k, a in OWN_ARGS.items() if k != opt)]
        if opt in OWN_ARGS and args in others:
            force["OPTIMIZER_ARGS"] = OWN_ARGS[opt]
        elif opt not in OWN_ARGS and args in OWN_ARGS.values():
            force["OPTIMIZER_ARGS"] = ""
        if opt == "prodigy":
            disabled.append("LEARNING_RATE")
            if v["LEARNING_RATE"] != "1.0":
                force["LEARNING_RATE"] = "1.0"
            if v.get("ADAPTIVE_LR"):
                force["ADAPTIVE_LR"] = False
        if v.get("ADAPTIVE_LR"):
            hidden.append("LEARNING_RATE")
        if reg:
            disabled.append("FAMILY_PEOPLE_MODE")
        return dict(
            kind="standard",
            force=force,
            hidden=hidden,
            disabled=disabled,
            notes={"_subject1_folder": self.dataset},
        )

    def plan(self, body):
        v = body["values"]
        if self.problems:
            return dict(problems=self.problems, stages=[], dataset_toml="", warnings=[])
        reg = bool(v.get("FAMILY_REG_ON"))
        dop = bool(v.get("FAMILY_DOP")) and not reg
        swapped = dop and v["OPTIMIZER_TYPE"] == "automagic3"
        cmd = ["python", "train.py", "--dit", str(self.root / "model.safetensors")]
        cmd += ["--learning_rate", str(float(v["LEARNING_RATE"]))]
        cmd += ["--max_train_epochs", str(v["MAX_TRAIN_EPOCHS"])]
        cmd += ["--network_dim", "4", "--network_alpha", "4.0"]
        cmd += ["--optimizer_type", "adamw" if swapped else v["OPTIMIZER_TYPE"]]
        precision = {"bf16": "bf16", "INT8": "int8"}.get(v["FAMILY_PRECISION"], "auto")
        cmd += ["--precision", precision]
        if dop:
            cmd += ["--dop", "--dop_weight", "2", "--dop_every", "2"]
            if v.get("FAMILY_DOP_CLASS") and self.folder_trigger:
                cmd += ["--dop_trigger", "zwxem"]
                cmd += ["--dop_class", "a " + v["FAMILY_DOP_CLASS"]]
        if reg:
            cmd += ["--reg_lr_multiplier", "1", "--reg_per_epoch", "12"]
        if v.get("ADAPTIVE_LR"):
            cmd += ["--adaptive_lr", "--adaptive_lr_min", v["ADAPTIVE_LR_MIN"]]
            cmd += ["--adaptive_lr_max", "4e-4"]
        auto = str(v["BATCH_SIZE"]).lower() == "auto"
        if auto and not dop:
            cmd += ["--batch_size_auto"]
        batch = "1" if dop or auto else v["BATCH_SIZE"]
        return dict(
            problems=[],
            stages=[
                dict(name="Cache Preparation", cmd=["python", "cache.py"]),
                dict(name="Training", cmd=cmd),
            ],
            dataset_toml=f'image_directory = "{self.dataset}"\nbatch_size = {batch}\n',
            warnings=self.warnings,
        )

    def save(self, body):
        assert set(body) == {"model_values"}
        if self.lose == "before":
            raise httpx.ReadTimeout("lost request")
        one = body["model_values"]
        self.state["values"][one["family"]] = copy.deepcopy(one["values"])
        if self.after_write:
            self.after_write()
        if self.lose == "after":
            raise httpx.ReadTimeout("lost response")
        return self.ack

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        if req.method == "POST":
            assert path not in FORBIDDEN, f"dangerous route {path}"
        ours = {
            ("GET", "schema"),
            ("GET", "state"),
            ("GET", "run"),
            ("GET", "runs"),
            ("GET", "trigger"),
            ("POST", "state"),
            ("POST", "form/state"),
            ("POST", "plan"),
            ("POST", "preset"),
            ("POST", "runs/settings"),
        }
        if (req.method, path) not in ours or self.expire or path in self.deny:
            return super().__call__(req)
        assert req.headers["X-Fizgig-Token"] == "fake-token"
        self.calls.append((req.method, path))
        if req.method == "GET":
            self.gets.append(path)
            return httpx.Response(200, json=self.read(path))
        body = json.loads(req.content)
        self.posted(path, copy.deepcopy(body))
        if path == "state":
            return httpx.Response(200, json=self.save(body))
        if path == "form/state":
            return httpx.Response(200, json=self.form_state(body))
        if path == "plan":
            return httpx.Response(200, json=self.plan(body))
        if path == "runs/settings":
            return httpx.Response(
                200,
                json=dict(
                    family="test", values=self.run_values, image_folder=self.run_folder
                ),
            )
        if body["name"] not in self.upstream_presets:
            return httpx.Response(400, json=dict(error="unknown preset"))
        values = {**body["values"], **self.upstream_presets[body["name"]]}
        return httpx.Response(200, json=dict(values=values))

    def read(self, path):
        if path == "state":
            self.state_reads += 1
            if self.on_state_read:
                self.on_state_read(self.state_reads)
            return copy.deepcopy(self.state)
        if path == "run":
            return dict(dict(web_queue=dict(items=[])), **self.run_state)
        if path == "trigger":
            return dict(word=self.folder_trigger)
        if path == "schema":
            return dict(
                families=[
                    dict(key="test", lora_name_suffix="test", form=self.schema),
                    dict(key="second", lora_name_suffix="second", form=form()),
                ]
            )
        return dict(
            runs=[
                *self.later_runs,
                dict(
                    id="run01",
                    output_dir=str(self.root),
                    image_folder=self.run_folder,
                    family="test",
                    lora="subject",
                    result="finished",
                    values=self.run_values,
                ),
            ]
        )
