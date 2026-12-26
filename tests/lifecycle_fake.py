"""A synthetic Fizgig that starts, pauses, resumes and stops runs (server.py 56dfb585).

/api/pause and /api/stop take no run id: they act on whatever is live when they arrive, and stop
falls through to a paused run. Resume uses the server's own paused run and carries on its record.
"""

import copy
import json
import time
from pathlib import Path

import httpx
from settings_fake import TrainingForm

from fizgig_mcp import lifecycle
from fizgig_mcp.client import Client
from fizgig_mcp.runner import Workbench
from fizgig_mcp.settings_form import FormSchema
from fizgig_mcp.store import Store

ROUTES = ("start", "pause", "resume", "stop")
GRANTS = "train_start,train_pause,train_resume,train_stop"


class Trainer(TrainingForm):
    def __init__(self, root):
        super().__init__(root)
        folder = Path(self.dataset)
        folder.mkdir(exist_ok=True)
        for n in range(3):
            (folder / f"pic{n}.png").write_bytes(b"picture%d" % n)
            (folder / f"pic{n}.txt").write_text(f"zwxem caption {n}", encoding="utf-8")
        self.output = Path(self.saved["LORA_OUTPUT_DIR"])
        self.output.mkdir()
        self.live = dict(
            state="idle",
            running=False,
            stage="",
            lora="",
            output_dir="",
            family="",
            values={},
            image_folder="",
            pause=False,
            resume="",
            startup=None,
            move=None,
            web_queue=dict(items=[], held=False, reason="", waiting="", failed=""),
        )
        self.history = []  # newest first, as GET /api/runs
        self.fetch = dict(state="idle", then_start=False)
        self.reply = {}  # route -> the whole reply, instead of acting
        self.before = {}  # route -> callback just before Fizgig acts
        self.lost = {}  # route -> "before" or "after" Fizgig acts
        self.code = {}  # route -> HTTP error status
        self.on_run_read = None
        self.on_plan = None  # called with the number of dry runs before each answer
        self.plans = 0
        self.model = str(root / "model.safetensors")  # a preference
        Path(self.model).write_bytes(b"weights")
        self.flags = []  # more of the trainer command
        self.prefs = dict(output_default=str(self.output), cuda_device="GPU-a")
        self.faces = dict(detector="insightface", yolo_model="", local_model="")
        self.run_reads = 0
        self.clock = 1000.0
        self.log = []  # every request in order, as (method, route)

    # -- what a test arranges

    def record(self, name="earlier", result="finished", **extra):
        self.clock += 100
        row = dict(
            id=f"run{len(self.history):02d}x",
            source="web",
            family="test",
            lora=name,
            output_dir=str(self.output),
            image_folder=self.dataset,
            values=FormSchema(self.schema).complete(dict(LORA_NAME=name)),
            started_at=self.clock,
            ended_at=None,
            result=result,
            progress=None,
        )
        row.update(extra)
        self.history.insert(0, row)
        return row

    def train(self, name="active", row=None, **extra):
        """A run is training."""
        row = row or self.record(name, "running")
        row["result"] = "running"
        self.live.update(
            state="running",
            running=True,
            stage="Training",
            lora=row["lora"],
            output_dir=row["output_dir"],
            family=row["family"],
            values=row["values"],
            image_folder=row["image_folder"],
            pause=False,
            resume="",
            history_id=row["id"],
            started_at=row["started_at"],
            progress=dict(epoch=5, total_epochs=12),
        )
        self.live.update(extra)
        return row

    def save_state(self, row, epoch):
        folder = self.output / f"{row['lora']}-{epoch:06d}-state"
        folder.mkdir()
        (folder / "training_state.json").write_text("{}", encoding="utf-8")
        return folder

    def park(self, row=None):
        """The run reached its pause."""
        row = row or self.train()
        row.update(result="paused", ended_at=self.clock + 50)
        self.live.update(
            state="paused",
            running=False,
            stage="",
            resume=str(self.save_state(row, 6)),
            resume_mode="state",
        )
        return row

    def finish_run(self, result="finished"):
        row = next(r for r in self.history if r["id"] == self.live["history_id"])
        row.update(result=result, ended_at=self.clock + 60)
        state = {"finished": "completed"}.get(result, result)
        self.live.update(state=state, running=False, stage="")

    @property
    def sent(self):
        return [p for p, _ in self.posts if p in ROUTES]

    def restart(self):
        """Fizgig restarted: a paused run comes back from its files, without a record id."""
        self.live.pop("history_id")

    def plan(self, body):
        self.plans += 1
        if self.on_plan:
            self.on_plan(self.plans)
        reply = copy.deepcopy(super().plan(body))
        for stage in reply["stages"]:
            if stage["name"] == "Training":
                values, cmd = body["values"], stage["cmd"]
                cmd[cmd.index("--dit") + 1] = self.model
                # As _plan(): the form's folder, else the one in Preferences now.
                out = values.get("LORA_OUTPUT_DIR") or self.prefs["output_default"]
                cmd += ["--output_dir", out, "--output_name", values["LORA_NAME"]]
                cmd += self.flags
                if state := values.get("RESUME_TRAINING"):
                    cmd += ["--resume", state]
        return reply

    # -- what Fizgig does

    def act(self, route, body):
        live = self.live
        if route == "start":
            assert set(body) <= {"family", "values", "image_folder", "anyway"}
            if live["running"]:
                return dict(error="A run is already going. Stop or pause it first.")
            if self.warnings and not body.get("anyway"):
                return dict(warnings=self.warnings)
            row = self.record(
                body["values"]["LORA_NAME"],
                "running",
                values=copy.deepcopy(body["values"]),
                image_folder=body["image_folder"],
                started_at=time.time(),
            )
            self.train(row=row)
            return dict(ok=True, stages=["Cache Preparation", "Training"])
        assert body == {}
        if route == "pause":
            if not live["running"]:
                return httpx.Response(400, json=dict(error="Nothing is running."))
            live["pause"] = True
            return dict(ok=True)
        if route == "resume":
            if live["state"] != "paused" or not live["resume"]:
                return httpx.Response(400, json=dict(error="No paused run to resume."))
            row = next(
                r
                for r in self.history
                if r["lora"] == live["lora"] and r["result"] == "paused"
            )
            row.update(ended_at=None, resumed_at=time.time())
            self.train(row=row)
            return dict(ok=True, stages=["Training"])
        if live["running"]:
            self.finish_run("stopped")
        elif live["state"] == "paused":
            row = next(r for r in self.history if r["lora"] == live["lora"])
            row["result"] = "stopped"
            live.update(state="stopped", resume="")
        else:
            return dict(ok=False)
        return dict(ok=True)

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        self.log.append((req.method, path))
        if req.method == "GET" and path == "fetch":
            self.gets.append(path)
            return httpx.Response(200, json=self.fetch)
        if req.method == "GET" and path == "stats":
            return httpx.Response(200, json=dict(vram=[0, 1], ram=[0, 1], vram_peak=0))
        if req.method == "GET" and path == "prefs":
            return httpx.Response(
                200, json={**super().__call__(req).json(), **self.prefs}
            )
        if req.method == "GET" and path == "prep/options":
            return httpx.Response(200, json=dict(face_settings=self.faces))
        if req.method != "POST" or path not in ROUTES:
            return super().__call__(req)
        assert req.headers["X-Fizgig-Token"] == "fake-token"
        body = json.loads(req.content)
        self.posted(path, copy.deepcopy(body))
        if hook := self.before.pop(path, None):
            hook()
        if self.lost.get(path) == "before":
            raise httpx.ReadTimeout("lost request")
        if path in self.code:
            return httpx.Response(self.code[path], json=dict(error="refused"))
        reply = self.reply[path] if path in self.reply else self.act(path, body)
        if self.lost.get(path) == "after":
            raise httpx.ReadTimeout("lost response")
        return (
            reply
            if isinstance(reply, httpx.Response)
            else httpx.Response(200, json=reply)
        )

    def read(self, path):
        if path == "run":
            self.run_reads += 1
            if self.on_run_read:
                self.on_run_read(self.run_reads)
            return copy.deepcopy(self.live)
        if path == "runs":
            return dict(runs=copy.deepcopy(self.history))
        return super().read(path)


def make_track(tmp_path, monkeypatch, enable=GRANTS):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", enable)
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", "{}")
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    monkeypatch.setattr(lifecycle, "READ_DELAY", 0)
    f = Trainer(tmp_path)
    return f, reopen(f)


def reopen(f):
    """An MCP process on the same state folder."""
    c = Client(httpx.MockTransport(f))
    return Workbench(c, Store(c.url))
