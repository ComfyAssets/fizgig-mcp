"""A synthetic Fizgig with picture folders it never trained (server.py 56dfb585 and bf6ccddc).

As upstream: the trigger word is kept per folder, a start records the last run and the folder's LoRA
name but no form, makes the output folder, and a missing model file or caption is a launch problem.
The preview rows and the outdated defaults are MOSS-Image's (families/moss_image.py).
"""

import copy
import json
import os
from pathlib import Path

import httpx
from lifecycle_fake import GRANTS, Trainer, reopen
from settings_fake import form, row

from fizgig_mcp import lifecycle

OLD_WORD = "oldzwx"
OLD_PROMPT = f"{OLD_WORD} woman in a private garden"
FULL = {"SAMPLE_STEPS": "30", "SAMPLE_CFG_SCALE": "4"}
# moss_image.py value_moves: key, old default, new one, only while this other key is above 0
MOVES = (
    ("MOSS_LOWNOISE_PCT", "60", "30"),
    ("SAMPLE_STEPS", "8", "12", "FAMILY_TURBO_STRENGTH"),
    ("FAMILY_TURBO_STRENGTH", "0", "0.6"),
    ("SAMPLE_CHECKPOINT", "True", False),
    ("FAMILY_PREVIEW_LOOK", "False", True),
)
SCHEDULE = {
    "SAVE_EVERY_N_EPOCHS": "--save_every_n_epochs",
    "SAMPLE_EVERY_N_EPOCHS": "--sample_every_n_epochs",
}


def more_rows(schema):
    """Rows of upstream's form that settings_fake.py does not need."""
    schema["sections"].append(
        dict(
            id="more",
            title="More",
            tab="training",
            collapsed=False,
            rows=[
                row("MASKED_TRAINING", "check", False),
                row("TRAIN_SUBFOLDERS", "check", False),
                row("DATASET_CAPTION_EXT", default=".txt"),
                row("FAMILY_CONCEPT_DIR", "folder"),
                row("FAMILY_DOP_TRIGGER2"),
                row(
                    "FAMILY_SUBJECT_KIND",
                    "choice",
                    "From its captions",
                    ["From its captions", "A person"],
                ),
                row("FAMILY_REG_MULT", "combo", "1.0", ["1.0", "0.5"]),
                row("FAMILY_MP_FACECROPS_FIRST", "check", True),
                row("SAMPLE_NEGATIVE", "text"),
                row("SAMPLE_REFERENCE", "path"),
                row("METADATA_TITLE"),
                row("TRAINING_BLOCKS", "blocks", {}),
                row("METADATA_AUTHOR"),
                row("METADATA_TRIGGER_PHRASE"),
                row("MOSS_LOWNOISE_PCT", default="11:7:40:8"),
                row("SAMPLE_EVERY_N_EPOCHS", default="1"),
                row("SAMPLE_STEPS", default="30"),
                row("SAMPLE_CFG_SCALE", default="4"),
                row("FAMILY_TURBO_ON", "check", True),
                row(
                    "FAMILY_TURBO_STRENGTH",
                    default="0.6",
                    turbo=dict(
                        on={"SAMPLE_STEPS": "8", "SAMPLE_CFG_SCALE": "2"}, off=FULL
                    ),
                ),
                row(
                    "SAMPLE_CHECKPOINT", "check", False, follow=dict(on=FULL, off=FULL)
                ),
            ],
        )
    )
    return schema


class Fresh(Trainer):
    def __init__(self, root):
        super().__init__(root)
        self.schema = more_rows(self.schema)
        self.other_schema = more_rows(form())
        self.sets = root / "sets"
        self.fresh = self.pictures("alice", word="newzwx")
        self.words = {}  # folder -> the word on Fizgig's Captions tab
        self.look = str(
            root / "look.safetensors"
        )  # the preview look LoRA, not here yet
        self.look_named = True  # a run that previews on a checkpoint does not name it
        self.downloads = []
        self.turbo_file = False  # the preview Turbo LoRA is set in Preferences
        self.names = {}  # folder -> the LoRA name last used with it
        self.run_family = "test"
        old = root / "old-person-folder"
        old.mkdir()
        self.run_folder = str(old)
        self.words[str(old)] = OLD_WORD
        self.run_values = dict(
            {"__opt_args": {}, "__SAMPLE_LIVE": True},
            LORA_NAME="old_person_v3",
            LORA_OUTPUT_DIR=str(root / "old-output"),
            LEARNING_RATE="2e-4",
            NETWORK_DIM="16",
            MAX_TRAIN_EPOCHS="20",
            CAPTION_TRIGGER_WORD=OLD_WORD,
            SAMPLE_PROMPT=OLD_PROMPT,
            SAMPLE_NEGATIVE=f"blurry, {OLD_WORD}",
            SAMPLE_REFERENCE=str(old / "face.png"),
            CONTEXT_LORA_PATH=str(root / "old-context.safetensors"),
            FAMILY_SUBJECTS="2 subjects",
            FAMILY_MULTICONCEPT=True,
            FAMILY_CONCEPT_COUNT="2 subjects",
            FAMILY_CONCEPT_DIR=str(root / "old-second-person"),
            FAMILY_PEOPLE_MODE="Leave the rest of the model alone",
            FAMILY_DOP=True,
            FAMILY_DOP_TRIGGER=OLD_WORD,
            FAMILY_DOP_CLASS="woman",
            FAMILY_DOP_TRIGGER2="oldsecond",
            FAMILY_REG_ON=True,
            FAMILY_REG_DIR=str(root / "old-reg"),
            RESUME_TRAINING=str(root / "old-state"),
            METADATA_TITLE="Old Person",
            METADATA_AUTHOR=f"the {OLD_WORD} studio",
            METADATA_TRIGGER_PHRASE=OLD_WORD,
        )

    def pictures(self, name, count=3, word="", captions=True, masks=0):
        folder = self.sets / name
        folder.mkdir(parents=True)
        for n in range(count):
            (folder / f"p{n}.png").write_bytes(f"{name} {n}".encode())
            if captions:
                text = f"{word} person, picture {n}".strip()
                (folder / f"p{n}.txt").write_text(text, encoding="utf-8")
            if n < masks:
                (folder / f"p{n}-masklabel.png").write_bytes(b"mask")
        return folder

    @property
    def forms(self):
        """Everything a person has open in the browser, as saved bytes."""
        kept = {k: self.state[k] for k in ("family", "image_folder", "values")}
        return json.dumps(kept).encode()

    def launch_problems(self, body):
        folder, found = Path(body["image_folder"]), []
        if not os.path.exists(self.model):
            found.append(f"Base model file does not exist: {self.model}")
        bare = [p for p in folder.glob("p?.png") if not p.with_suffix(".txt").exists()]
        if bare:
            found.append(f"{len(bare)} file(s) have no .txt caption: {bare[0].name}")
        return found

    def form_state(self, body):
        """form.py state(): an outdated default moves once per form, which then has the mark."""
        reply, values = super().form_state(body), body["values"]
        for key, old, new, *when in MOVES:
            if values.get(f"_moved_{key}"):
                continue
            reply["force"][f"_moved_{key}"] = True
            on = not when or float(values.get(when[0]) or 0) > 0
            if on and str(values.get(key, "")).strip() == old:
                reply["force"][key] = new
        return dict(reply, turbo_file=self.turbo_file, checkpoint_file=False)

    def plan(self, body):
        reply = super().plan(body)
        if found := self.launch_problems(body):
            return dict(problems=found, stages=[], dataset_toml="", warnings=[])
        if body["values"].get("FAMILY_PREVIEW_LOOK") and self.look_named:
            # launch.py names the file whether it is there or not.
            reply["stages"][-1]["cmd"] += ["--preview_lora", self.look]
        for key, name in SCHEDULE.items():
            if str(value := body["values"].get(key) or ""):
                reply["stages"][-1]["cmd"] += [name, str(value)]
        for stage in reply["stages"]:
            cmd = stage["cmd"]
            if "--dop_trigger" in cmd:  # launch.py _dop_folders(): the typed word wins
                word = body["values"].get("FAMILY_DOP_TRIGGER")
                word = word or self.words.get(body["image_folder"]) or "guessed"
                cmd[cmd.index("--dop_trigger") + 1] = word
        return reply

    def act(self, route, body):
        reply = super().act(route, body)
        if route == "start" and reply.get("ok"):
            if body["values"].get("FAMILY_PREVIEW_LOOK") and not os.path.isfile(
                self.look
            ):
                self.downloads.append(self.look)  # _look_fetch()
            out = body["values"].get("LORA_OUTPUT_DIR") or self.prefs["output_default"]
            Path(out, "sample").mkdir(parents=True, exist_ok=True)
            self.history[0].update(output_dir=out, family=body["family"])
            self.live.update(output_dir=out, family=body["family"])
            self.state["last_run"] = copy.deepcopy(body)
            self.names[body["image_folder"]] = body["values"]["LORA_NAME"]
        return reply

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        if req.method == "GET" and path == "trigger":
            self.log.append((req.method, path))
            word = self.words.get(req.url.params["folder"], "")
            return httpx.Response(200, json=dict(word=word))
        if req.method == "POST" and path == "runs/settings":
            reply = dict(
                family=self.run_family,
                values=self.run_values,
                image_folder=self.run_folder,
            )
            return httpx.Response(200, json=reply)
        return super().__call__(req)

    def read(self, path):
        found = super().read(path)
        if path == "schema":
            found["families"][1]["form"] = self.other_schema
        return found


def make_fresh(tmp_path, monkeypatch, enable=GRANTS, outputs=()):
    for name, value in dict(
        FIZGIG_PASSWORD="fake-pw",
        FIZGIG_STATE=str(tmp_path / "store"),
        FIZGIG_ENABLE=enable,
        FIZGIG_URL="http://localhost:9101",
        FIZGIG_LIBRARIES="{}",
        FIZGIG_REFERENCES="[]",
        FIZGIG_DATASETS=json.dumps([str(tmp_path / "sets")]),
        FIZGIG_OUTPUTS=json.dumps([str(x) for x in outputs]),
    ).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(lifecycle, "READ_DELAY", 0)
    f = Fresh(tmp_path)
    return f, reopen(f)
