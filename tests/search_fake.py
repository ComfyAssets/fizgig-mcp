"""A synthetic Fizgig that also finishes runs and keeps their LoRA files, for searches."""

import copy
import hashlib
import json
import os
import re
import time
from pathlib import Path

import httpx
from lifecycle_fake import GRANTS, Trainer, reopen
from test_recipe import metadata
from waiting import settled

from fizgig_mcp import lifecycle

HOUR = 3600
BENCHMARK = dict(prompts=["zwxem on a beach", "a person on a beach"], seeds=[11, 12])
HOLDOUT = dict(prompts=["zwxem in a library", "a person in a library"], seeds=[21, 22])
GOAL = dict(metric="likeness_alone")


class Lab(Trainer):
    """Trainer whose command and LoRA files follow the searched settings."""

    def __init__(self, root):
        super().__init__(root)
        self.saved["FAMILY_REG_ON"] = False
        self.schema["sections"][1]["rows"].append(
            dict(
                key="ADAPTIVE_LR_MAX",
                label="Max LR",
                kind="choice",
                default="4e-4",
                choices=["2e-4", "4e-4"],
                hint="",
            )
        )
        self.metas = {}
        self.starts = 0
        self.previews = True
        self.hide_files = (
            False  # upstream lists no file written in the last five seconds
        )

    def plan(self, body):
        reply = super().plan(body)
        v = body["values"]
        for stage in reply["stages"]:
            if stage["name"] == "Training":
                cmd = stage["cmd"]
                if self.previews:
                    cmd += ["--sample_prompts", str(self.prompts(v))]
                cmd += [
                    "--dataset_config",
                    str(self.root / f"{v['LORA_NAME']}_web.toml"),
                ]
                for flag, key in (
                    ("--network_dim", "NETWORK_DIM"),
                    ("--network_alpha", "NETWORK_ALPHA"),
                ):
                    cmd[cmd.index(flag) + 1] = str(v[key])
                cmd += ["--save_every_n_epochs", str(v["SAVE_EVERY_N_EPOCHS"])]
                if v.get("SAVE_LATER"):
                    cmd += ["--save_until_epoch", str(v["SAVE_UNTIL_EPOCH"])]
                    cmd += ["--save_every_n_epochs_after", str(v["SAVE_EVERY_AFTER"])]
                # launch.py: the form's own phrase, else the folder's word.
                if word := v.get("METADATA_TRIGGER_PHRASE") or self.folder_trigger:
                    cmd += ["--metadata_trigger_phrase", word]
                if v.get("ADAPTIVE_LR"):
                    cmd[cmd.index("--adaptive_lr_max") + 1] = v["ADAPTIVE_LR_MAX"]
        return reply

    def folder(self, values):
        """As _plan(): the form's folder, else Preferences'. A relative one lies under
        Fizgig's own, so the fake never writes into the folder the tests run in."""
        return Path(self.prefs["output_default"], values.get("LORA_OUTPUT_DIR") or "")

    def prompts(self, values):
        return self.folder(values) / "sample" / "test_prompts.txt"

    def act(self, route, body):
        """Upstream writes plan.files at every start: one prompt file for all runs."""
        reply = super().act(route, body)
        if route == "start" and reply.get("ok"):
            self.starts += 1
            prompts = self.prompts(body["values"])
            prompts.parent.mkdir(parents=True, exist_ok=True)
            prompts.write_text(f"start {self.starts}", encoding="utf-8")
            folder = str(self.folder(body["values"]))
            self.history[0]["output_dir"] = self.live["output_dir"] = folder
            name = f"{body['values']['LORA_NAME']}_web.toml"
            (self.root / name).write_text("batch_size = 1", encoding="utf-8")
        return reply

    def train_to_end(self, hours=1.0, ago=60, **recipe):
        """The live run finishes after so many hours and leaves its LoRA file."""
        row = next(r for r in self.history if r["id"] == self.live["history_id"])
        v = row["values"]
        epochs = int(v["MAX_TRAIN_EPOCHS"])
        self.finish_run()
        ended = time.time() - ago
        row.update(started_at=ended - hours * HOUR, ended_at=ended)
        found = dict(
            network=dict(rank=int(v["NETWORK_DIM"]), alpha=float(v["NETWORK_ALPHA"])),
            optimizer=dict(learning_rate=float(v["LEARNING_RATE"])),
            features=dict(dop=False),
            epoch=epochs,
            epochs=epochs,
            seed=str(v["SEED"]),
        )
        for key, value in recipe.items():
            if isinstance(value, dict):
                found[key] = found[key] | value
            else:
                found[key] = value
        # families/train.py: the schedule's epochs, the bare final file and its numbered copy.
        every, last = int(v["SAVE_EVERY_N_EPOCHS"]), found["epoch"]
        saved = [(e, f"-{e:06d}") for e in range(every, epochs, every)]
        for epoch, suffix in [*saved, (last, ""), (last, f"-{epochs:06d}")]:
            path = Path(row["output_dir"]) / f"{row['lora']}{suffix}.safetensors"
            path.write_bytes(f"{row['lora']} {epoch}".encode())
            self.metas[str(path)] = metadata(**found | dict(epoch=epoch)) | dict(
                ss_epoch=str(epoch),
                ss_training_started_at=str(row["started_at"]),
                ss_num_train_images="3",
                ss_num_datasets="1",
            )
        return row

    def files_in(self, folder):
        """[(run name, number or None, path)] of a folder's LoRAs, oldest first."""
        found = []
        for path in self.metas:
            if os.path.dirname(path) == folder:
                m = re.fullmatch(r"(.+?)(?:-(\d{6}))?", Path(path).stem)
                found.append((m[1], m[2] and int(m[2]), path))
        return found

    def scan(self, folder):
        """lora_royale/scan.py scan_checkpoints: epochs only for one run alone in its folder."""
        files = self.files_in(folder)
        numbered = {n for n, epoch, _ in files if epoch}
        if len(numbered) == 1 and {n for n, _, _ in files} == numbered:
            rows = {epoch: p for _, epoch, p in files if epoch}
            for _, epoch, p in files:
                if not epoch:
                    rows.setdefault(int(self.metas[p]["ss_epoch"]), p)
            items = [[e, rows[e]] for e in sorted(rows)]
        else:
            items = sorted([Path(p).stem, p] for _, _, p in files)
        return dict(items=items, run=max(numbered, default=""), starred=[])

    def fail(self, ago=300, **extra):
        """The live run failed so many seconds ago."""
        row = next(r for r in self.history if r["id"] == self.live["history_id"])
        self.finish_run("failed")
        row.update(started_at=time.time() - 600, ended_at=time.time() - ago, **extra)
        return row

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        params = req.url.params
        if req.method == "GET" and path == "checkpoints" and self.metas:
            items = [
                dict(path=p, kind="lora", size=9, run=name)
                for name, _, p in reversed(self.files_in(params["dir"]))
                if not self.hide_files and name == params["run"]
            ]
            return httpx.Response(200, json=dict(items=items))
        if path == "royale/scan":
            return httpx.Response(200, json=self.scan(params["folder"]))
        if path == "royale/info":
            families = [dict(key="test", video=False)]
            return httpx.Response(200, json=dict(families=families))
        if path == "royale/status":
            return httpx.Response(200, json=dict(state="idle", gen=0))
        if req.method == "GET" and path == "metadata" and params["path"] in self.metas:
            return httpx.Response(200, json=dict(meta=self.metas[params["path"]]))
        return super().__call__(req)


def make_search_lab(tmp_path, monkeypatch, enable="search," + GRANTS):
    for name, value in dict(
        FIZGIG_PASSWORD="fake-pw",
        FIZGIG_STATE=str(tmp_path / "store"),
        FIZGIG_ENABLE=enable,
        FIZGIG_URL="http://localhost:9101",
        FIZGIG_LIBRARIES="{}",
        FIZGIG_REFERENCES="[]",
    ).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(lifecycle, "READ_DELAY", 0)
    f = Lab(tmp_path)
    return f, reopen(f)


def ask(**change):
    """Arguments of a small valid search."""
    return copy.deepcopy(
        dict(
            trials=[dict(NETWORK_DIM=8, NETWORK_ALPHA=8), dict(LEARNING_RATE="2e-4")],
            objectives=[GOAL],
            benchmark=BENCHMARK,
            holdout=HOLDOUT,
            max_trials=3,
            gpu_hours=10.0,
            wall_hours=20.0,
        )
        | change
    )


def wait(w, search):
    """The start in flight has settled; the search is read again."""
    record = w.store.get("srch", search)
    for t in record["trials"]:
        if t["state"] == "starting" and t.get("plan_id"):
            settled(w, t["plan_id"].replace("plan-", "exp-", 1))
    return w.get_search(search)


def approve(w, **change):
    """(search handle, view) once the first start has settled."""
    reply = w.run_experiment(w.plan_hyperparameter_search(**ask(**change))["plan_id"])
    return reply["search"], wait(w, reply["search"])


def go_on(w, search):
    w.continue_search(search)
    return wait(w, search)


def statuses(view):
    return [t["status"] for t in view["trials"]]


def lora_sha(w, handle):
    return hashlib.sha256(w.resolve(handle).read_bytes()).hexdigest()


def store_test(w, key, loras, benchmark=None, role="A", **plan):
    """A finished full-quality test of these LoRA handles on every benchmark picture."""
    benchmark = benchmark or BENCHMARK
    prompts = [
        dict(prompt=f"P{i}", label=None, text=p, role=role)
        for i, p in enumerate(benchmark["prompts"], 1)
    ]
    cases, results = [], []
    for i in range(1, len(loras) + 1):
        for p in prompts:
            for seed in benchmark["seeds"]:
                case = dict(
                    render=len(cases) + 1, lora=f"L{i}", prompt=p["prompt"], seed=seed
                )
                cases.append(case)
                image = w.store.image(json.dumps([key, case]).encode())
                results.append(dict(case, status="complete", sha256=image))
    rows = [
        dict(lora=f"L{i}", name=f"n{i}", epoch=1, sha256=lora_sha(w, h))
        for i, h in enumerate(loras, 1)
    ]
    whole = dict(
        operation="full_quality",
        width=256,
        height=256,
        strength=1.0,
        negative="",
        comfyui_version="1",
        comfyui_commit="abc",
        comfyui_dirty=False,
        settings={},
        loras=rows,
        prompts=prompts,
        cases=cases,
    )
    w.store.put(
        key,
        dict(experiment_id=key, state="complete", plan=whole | plan, results=results),
    )
