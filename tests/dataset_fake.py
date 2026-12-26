"""A synthetic Fizgig training folder: dataset routes from shootthesound/Fizgig 56dfb585.

Pictures live on disk in tmp_path/dataset; the routes read and change them as upstream does
(web/server.py, web/prep_jobs.py, web/duplicates.py, web/captions.py, dataset/prep.py).
"""

import hashlib
import json
import os
import re
import shutil
import threading
from pathlib import Path

import httpx
from test_workbench import Fake
from waiting import settled

GiB = 2**30
# The switches of a run that reads its training folder only, as Fizgig's form saves them.
ONE_FOLDER = dict(
    TRAIN_SUBFOLDERS=False,
    FAMILY_MULTI_PERSON=False,
    FAMILY_MULTICONCEPT=False,
    FAMILY_DOP=False,
    FAMILY_REG_ON=False,
    FAMILY_KIND="Standard",
)
PRIVATE = "zwxem-private"  # appears in every caption: must never reach a reply


def body_of(req):
    return json.loads(req.content) if req.content else {}


class DatasetLab(Fake):
    GETS = frozenset(
        {
            "state",
            "runs",
            "run",
            "stats",
            "prep/status",
            "look/status",
            "queue/item",
            "captions/status",
            "captions/options",
            "captioners/status",
            "masks/info",
            "masks/edit/list",
            "prep/options",
            "prep/summary",
            "captions/loss",
            "runs/loss",
            "runs/image_loss",
            "runs/train_maps",
            "trigger",
            "extract/status",
            "helper/info",
        }
    )
    POSTS = frozenset(
        {
            "dupes/status",
            "dupes/scan",
            "masks/make",
            "prep/run",
            "look/scan",
            "look/move",
            "dupes/move",
            "captions/replace",
            "captions/add",
            "captions/save",
            "captions/remove",
            "captions/restore",
            "captions/ai",
            "captions/unload",
        }
    )

    def __init__(self, root):
        super().__init__(root)
        self.folder = root / "dataset"
        self.folder.mkdir()
        for i, stem in enumerate("abcdef"):
            (self.folder / f"{stem}.png").write_bytes(b"picture-%d" % i)
            if stem != "f":
                text = "" if stem == "e" else f"{PRIVATE}, photo {stem}, red jacket"
                (self.folder / f"{stem}.txt").write_text(
                    text, encoding="utf-8", newline=""
                )
            if stem in "abcd":
                (self.folder / f"{stem}-masklabel.png").write_bytes(
                    b"mask-" + stem.encode()
                )
        self.run_state = dict(
            running=False,
            state="idle",
            stage="",
            lora="",
            output_dir="",
            family="",
            image_folder="",
            values={},
            progress=None,
            web_queue=dict(items=[], held=False, reason="", waiting="", failed=""),
        )
        self.queued_values = {}  # queue item id: its settings, None when it left the queue
        self.result = "finished"
        self.image_loss = True  # the runs flag
        self.image_loss_log = True  # false: the route answers 404
        self.maps = True
        self.job = dict(state="idle", folder="", log="")
        self.look = dict(state="idle", folder="", rows=[], median=None, cutoff=None)
        self.extract = "idle"
        self.helper = dict(training="", worker=dict(state="", text=""), sharing=[])
        # What this run's trainer has written (step_log.py, loss_logger.py), dated now.
        (root / "loss_log").mkdir()
        self.logs = dict(
            step=root / ".fizgig_loss_subject.jsonl",
            picture=root / "loss_log" / "per_image_loss.jsonl",
        )
        for log in self.logs.values():
            log.touch()
        self.times = {}  # started_at, resumed_at and ended_at of the run record
        self.more_runs = []
        self.epoch_means = [[10 * e, e, 0.5 - 0.02 * e] for e in range(1, 8)]
        self.dupes = {}
        self.caption_state = "idle"
        # The captioners Fizgig offers (fizgig/captioners/registry.py) and what it says of them.
        self.qwen = True
        self.downloaded = {"florence2_base": True, "joycaption_beta_one": True}
        self.cap = dict(job="", done=0, total=0, ok=0, fail=0, model="", loaded=False)
        self.ai_text = "a person outdoors"  # what the captioner writes
        self.ai_drops_trigger = False
        self.ai_skips = set()  # stems whose file Fizgig no longer finds
        self.ai_fails = set()  # stems the captioner fails on
        self.ai_steps = []  # (state, phase) replies of captions/status before the job ends
        self.ai_stop_after = None  # stopped in Fizgig after this many pictures
        self.instruction = "Describe the person."
        self.trigger = "zwxem"
        self.comfy_queue = []  # prompt ids in ComfyUI's queue
        self.comfy_running = True  # false: the connection is refused
        self.comfy_error = None  # an exception ComfyUI's queue request raises
        self.faces = True
        self.sam = ""
        self.litert = True
        self.fault = ""  # timeout_after_send | timeout_before | error_400 | no_ok
        self.fault_route = ""
        self.fault_at = 1  # the nth POST to fault_route faults
        self.after_write = None  # called with the route after a write is applied
        # Called once, at the experiment worker's first read: the state flips after
        # run_experiment's own checks and before the worker's POST.
        self.on_worker_read = None

    # -- helpers

    def train_here(self, paused=False):
        self.run_state.update(
            running=not paused,
            state="paused" if paused else "running",
            stage="Training",
            lora="subject",
            output_dir=str(self.root),
            family="test",
            image_folder=str(self.folder),
            values=dict(ONE_FOLDER),
            progress=dict(
                epoch=3,
                total_epochs=10,
                step=30,
                total_steps=100,
                percent=30.0,
                eta="0:42:00",
            ),
        )
        self.result = "paused" if paused else "running"

    def train_elsewhere(self):
        other = self.root / "other"
        other.mkdir(exist_ok=True)
        self.train_here()
        self.run_state["image_folder"] = str(other)

    def pictures(self, folder=None):
        return sorted(
            p
            for p in (folder or self.folder).iterdir()
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg"}
            and not p.stem.endswith("-masklabel")
        )

    def mask_of(self, p):
        m = p.with_name(p.stem + "-masklabel.png")
        return m if m.exists() else None

    def respond_fault(self, path):
        if self.fault_route != path:
            return None
        count = sum(1 for p, _ in self.posts if p == path)
        if count != self.fault_at:
            return None
        if self.fault == "error_400":
            return httpx.Response(400, json={"error": f"refused {self.folder}"})
        if self.fault == "timeout_before":
            raise httpx.ReadTimeout("lost before applying")
        return None

    # -- dispatch

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        mine = (req.method == "GET" and path in self.GETS) or (
            req.method == "POST" and path in self.POSTS
        )
        if not mine:
            return super().__call__(req)
        assert req.headers["X-Fizgig-Token"] == "fake-token"
        self.calls.append((req.method, path))
        q = dict(req.url.params)
        if req.method == "GET":
            self.gets.append(path)
            if self.on_worker_read and threading.current_thread() is not (
                threading.main_thread()
            ):
                hook, self.on_worker_read = self.on_worker_read, None
                hook()
            if path == "runs/image_loss" and not self.image_loss_log:
                return httpx.Response(
                    404, json={"error": "This run has no per-image loss log."}
                )
            if (
                path == "queue/item"
                and self.queued_values.get(q["id"], ONE_FOLDER) is None
            ):
                return httpx.Response(
                    404, json={"error": "That run has left the queue."}
                )
            # As the upstream handler: json.dumps, which writes NaN and Infinity.
            return httpx.Response(200, content=json.dumps(self.get(path, q)))
        b = body_of(req)
        self.posted(path, b)
        if (fault := self.respond_fault(path)) is not None:
            return fault
        reply = self.post(path, b)
        if (
            self.after_write
            and path not in ("dupes/status",)
            and not (path.startswith("captions/") and b.get("apply") is False)
        ):
            self.after_write(path)
        if (
            self.fault_route == path
            and sum(1 for p, _ in self.posts if p == path) == self.fault_at
        ):
            if self.fault == "timeout_after_send":
                raise httpx.ReadTimeout("lost response")
            if self.fault == "no_ok":
                return httpx.Response(200, json={})
        return httpx.Response(200, json=reply)

    def get(self, path, q):
        if path == "state":
            return dict(family="test", image_folder=str(self.folder), values={})
        if path == "runs":
            return dict(runs=[*self.more_runs, self.run_record()])
        if path == "run":
            return self.run_state
        if (
            path == "queue/item"
        ):  # GET /api/queue/item: the only place a queued run's settings are
            item = next(
                i for i in self.run_state["web_queue"]["items"] if i["id"] == q["id"]
            )
            assert item.get("kind") != "captions"
            return dict(
                id=q["id"],
                image_folder=item.get("image_folder"),
                values=self.queued_values.get(q["id"], ONE_FOLDER),
                continues=False,
            )
        if path == "stats":
            return dict(
                vram=[6 * GiB, 24 * GiB], ram=[16 * GiB, 64 * GiB], vram_peak=8 * GiB
            )
        if path == "prep/status":
            since = int(q.get("since") or 0)
            log = self.job["log"]
            return dict(
                state=self.job["state"],
                folder=self.job["folder"],
                log=log[since:],
                size=len(log),
            )
        if path == "look/status":
            return self.look
        if path == "extract/status":
            return dict(state=self.extract)
        if path == "helper/info":
            return self.helper
        if path == "captions/status":
            state, phase = self.caption_state, "loading"
            if self.ai_steps:
                state, phase = self.ai_steps.pop(0)
            return dict(
                self.cap, state=state, phase=phase, log=[f"{self.folder}/a.txt"]
            )
        if path == "captions/options":  # web/captions.py options()
            return self.caption_options()
        if path == "captioners/status":  # web/captions.py other_captioners()
            return dict(
                others=[
                    dict(key=k, label=LABELS[k], downloaded=v, state="", error="")
                    for k, v in self.downloaded.items()
                ]
            )
        if path == "masks/info":  # server.py 56dfb585: any folder, top level only
            folder = Path(q["folder"])
            pics = self.pictures(folder)
            return dict(
                kinds={"person": "The person", "head": "Just the face and hair"},
                available=self.litert,
                model_here=True,
                pictures=len(pics),
                with_mask=sum(1 for p in pics if self.mask_of(p)),
                baselines=(folder / "fizgig_look_scores.json").exists(),
                faces=self.faces,
                sam=dict(path=self.sam, fetch={}, gb=1.75),
            )
        if path == "masks/edit/list":
            return dict(
                pictures=[
                    dict(name=p.name, mask=bool(self.mask_of(p)))
                    for p in self.pictures()
                ]
            )
        if path == "prep/options":
            return dict(modes=[], face_tools=self.faces, face_settings={})
        if path == "prep/summary":
            n = len(self.pictures())
            return dict(
                lines=[
                    f"your {n} images → resized. Your originals are moved to the 'originals' subfolder — nothing is deleted.",
                    f"Working in {self.folder}",
                ],
                warn="",
                count=n,
            )
        if path == "captions/loss":
            return dict(
                run=dict(
                    id="run01", lora="subject", live=self.result == "running", epoch=4
                ),
                items={"a": dict(verdict="stuck"), "b": dict(verdict="easy")},
            )
        if path == "runs/loss":
            if q.get("live") == "1" and self.result != "running":
                return dict(points=[], epochs=[], steps=0)
            return dict(
                points=[
                    [s, s // 10, 0.4, 1e-4 if s % 20 == 0 else None]
                    for s in range(1, 71)
                ],
                epochs=[[e, 10 * e - 9] for e in range(1, 8)],
                steps=70,
                epoch_mean=self.epoch_means,
                running_avg=[[70, 0.37]],
            )
        if path == "runs/image_loss":
            imgs = [
                dict(
                    key="a",
                    verdict="stuck",
                    multiplier=1.5,
                    recent=0.2,
                    mean=0.1,
                    n=8,
                    path=str(self.folder / "a.png"),
                    queued=False,
                    applied=None,
                ),
                dict(
                    key="b",
                    verdict="suspect",
                    multiplier=1.0,
                    recent=0.1,
                    mean=0.1,
                    n=8,
                    path=str(self.folder / "b.png"),
                    queued=True,
                    applied=3,
                ),
                dict(
                    key="c",
                    verdict="easy",
                    multiplier=1.0,
                    recent=-0.1,
                    mean=-0.1,
                    n=8,
                    path=str(self.folder / "c.png"),
                    queued=False,
                    applied=None,
                ),
            ]
            return dict(
                epochs=[1, 2], images=imgs, report={}, live=self.result == "running"
            )
        if path == "runs/train_maps":
            grid = dict(w=2, h=1, v=[0.25, 0.75])
            if "key" in q:
                k, t = q["key"], q["t"]
                return dict(
                    keys=["a", "b"],
                    timesteps=[0.25, 0.5, 0.75],
                    epochs=[
                        dict(epoch=e, maps={k: {t: dict(loss=grid, effect=grid)}})
                        for e in (1, 2)
                    ],
                    images={"a": str(self.folder / "a.png")},
                )
            return dict(
                keys=["a", "b"],
                timesteps=[0.25, 0.5, 0.75],
                epochs=[dict(epoch=1, maps={}), dict(epoch=2, maps={})],
                images={
                    "a": str(self.folder / "a.png"),
                    "b": str(self.folder / "b.png"),
                },
            )
        if path == "trigger":
            return dict(word=self.trigger)
        raise AssertionError(path)

    def run_record(self):
        return dict(
            id="run01",
            output_dir=str(self.root),
            image_folder=str(self.folder),
            family="test",
            lora="subject",
            result=self.result,
            image_loss=self.image_loss,
            train_maps=self.maps,
            loss_graph=True,
            **(dict(started_at=1_600_000_000.0) | self.times),
        )

    # -- writes

    def post(self, path, b):
        if path == "dupes/status":
            return self.dupes.get(
                os.path.realpath(b["folder"]),
                dict(
                    stage="idle",
                    processed=0,
                    total=0,
                    strictness=b.get("strictness", 4),
                ),
            )
        if path == "captions/unload":  # web/captions.py unload()
            was = self.cap["loaded"]
            self.cap.update(loaded=False, model="")
            self.caption_state = "idle"
            return dict(ok=was)
        assert Path(b["folder"]) == self.folder
        return getattr(self, "do_" + path.replace("/", "_"))(b)

    def do_masks_make(self, b):
        written = kept = 0
        for p in self.pictures():
            m = self.mask_of(p)
            if m and not b["overwrite"]:
                kept += 1
                continue
            p.with_name(p.stem + "-masklabel.png").write_bytes(
                b"new-mask-" + p.stem.encode()
            )
            written += 1
        line = (
            f"Done: {written} mask(s) written"
            + (f", {kept} already there kept" if kept else "")
            + ". Check them."
        )
        self.job = dict(
            state="done",
            folder=str(self.folder),
            log=f"Making masks in {self.folder}\n\n{line}\n",
        )
        return dict(ok=True)

    def do_prep_run(self, b):
        assert b["replace"] is False
        originals = self.folder / "originals"
        originals.mkdir(exist_ok=True)
        for p in self.pictures():
            shutil.move(p, originals / p.name)
            (self.folder / (p.stem + ".png")).write_bytes(b"resized-" + p.name.encode())
            if b["mode"] == "Auto Prep (Face Crops)":
                (self.folder / (p.stem + "_face.png")).write_bytes(
                    b"face-" + p.name.encode()
                )
        self.job = dict(state="done", folder=str(self.folder), log="Prep\nDone.\n")
        return dict(ok=True)

    def do_look_scan(self, b):
        assert len(b["baselines"]) == 3
        rows = []
        for i, p in enumerate(self.pictures()):
            score = 0.2 if p.stem == "f" else 0.6 + 0.01 * i
            rows.append(
                dict(
                    path=os.path.normpath(p),
                    name=p.name,
                    score=score,
                    verdict="drift" if score < 0.3 else "match",
                    baseline=str(p) in b["baselines"],
                    suggest=score < 0.3,
                )
            )
        (self.folder / "fizgig_look_scores.json").write_text(
            json.dumps(dict(baselines=[Path(x).name for x in b["baselines"]])),
            encoding="utf-8",
        )
        self.look = dict(
            state="done",
            folder=b["folder"],
            rows=rows,
            median=0.62,
            cutoff=0.4,
            embedder="AdaFace",
            baselines=b["baselines"],
        )
        return dict(ok=True)

    def do_dupes_scan(self, b):
        root = os.path.realpath(b["folder"])
        a, c = (os.path.realpath(self.folder / n) for n in ("a.png", "c.png"))
        group = dict(
            id=hashlib.sha1(a.encode()).hexdigest()[:16],
            distance=2,
            identical=False,
            count=2,
            items=[dict(path=a, name="a.png"), dict(path=c, name="c.png")],
        )
        self.dupes[root] = dict(
            stage="done",
            processed=6,
            total=6,
            scanned=6,
            strictness=4,
            groups=[group],
            group_count=1,
            pair_count=1,
            failures=[],
            truncated=False,
            offset=0,
            next_offset=None,
        )
        return dict(stage="scanning", processed=0, total=6)

    def move(self, paths, dest_name):
        dest = self.folder / dest_name
        dest.mkdir(exist_ok=True)
        moved = 0
        for raw in paths:
            p = Path(raw)
            if not p.exists():
                continue
            shutil.move(p, dest / p.name)
            for extra in (p.with_suffix(".txt"), self.mask_of(p)):
                if extra and extra.exists():
                    shutil.move(extra, dest / extra.name)
            moved += 1
        return moved

    def do_look_move(self, b):
        known = {r["path"] for r in self.look["rows"]}
        paths = [
            os.path.normpath(p) for p in b["paths"] if os.path.normpath(p) in known
        ]
        n = self.move(paths, "excluded_by_look")
        self.look["rows"] = [r for r in self.look["rows"] if r["path"] not in paths]
        return dict(
            moved=n,
            errors=[],
            dest=str(self.folder / "excluded_by_look"),
            left=len(self.look["rows"]),
        )

    def do_dupes_move(self, b):
        job = self.dupes.get(os.path.realpath(b["folder"]))
        assert job and job["stage"] == "done"
        known = {i["path"] for g in job["groups"] for i in g["items"]}
        paths = [
            os.path.realpath(p) for p in b["paths"] if os.path.realpath(p) in known
        ]
        return dict(
            moved=self.move(paths, "excluded_duplicates"),
            errors=[],
            dest=str(self.folder / "excluded_duplicates"),
        )

    def captions(self, ext):
        return sorted(self.folder.glob("*" + ext))

    def do_captions_replace(self, b):
        pat = re.compile(re.escape(b["find"]), re.IGNORECASE)
        changes = []
        for fp in self.captions(b.get("ext") or ".txt"):
            old = fp.read_bytes().decode("utf-8-sig")
            if not pat.search(old):
                continue
            new = pat.sub(lambda _m: b["replace"], old)
            changes.append(dict(name=fp.name, old=old[:300], new=new[:300]))
            if b["apply"]:
                fp.write_text(new, encoding="utf-8", newline="")
        return dict(changes=changes, applied=b["apply"])

    def do_captions_add(self, b):
        # Adapted from Fizgig's web/captions.py add_text at 56dfb585 (Copyright 2026 Peter Neill,
        # Apache License 2.0; see THIRD_PARTY_NOTICES.md). Changed: top-level captions only.
        start, end, trigger = (
            str(x or "").strip().strip(",").strip()
            for x in (b.get("start"), b.get("end"), b.get("trigger"))
        )

        def has(cap, t):
            return re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", cap, re.IGNORECASE)

        changes = []
        for fp in self.captions(b.get("ext") or ".txt"):
            old = fp.read_bytes().decode("utf-8-sig")

            def one(new):
                if start and not has(new, start):
                    m = (
                        re.match(
                            r"\s*" + re.escape(trigger) + r"(?!\w)\s*,?\s*",
                            new,
                            re.IGNORECASE,
                        )
                        if trigger
                        else None
                    )
                    new = (
                        new[: m.end()].rstrip(" ,")
                        + ", "
                        + start
                        + (", " + new[m.end() :] if new[m.end() :] else "")
                        if m
                        else start + (", " + new if new else "")
                    )
                if end and not has(new, end):
                    new = (new.rstrip(" .,") + ", " if new else "") + end
                return new

            lines = [ln.strip() for ln in old.splitlines() if ln.strip()]
            multi = b.get("each_line") and len(lines) > 1
            new = "\n".join(one(ln) for ln in lines) if multi else one(old.strip())
            if new == ("\n".join(lines) if multi else old.strip()):
                continue
            changes.append(dict(name=fp.name, old=old[:300], new=new[:300]))
            if b["apply"]:
                fp.write_text(new, encoding="utf-8", newline="")
        return dict(changes=changes, applied=b["apply"])

    def do_captions_save(self, b):
        stem = Path(b["name"]).stem
        (self.folder / (stem + (b.get("ext") or ".txt"))).write_text(
            b["text"], encoding="utf-8", newline=""
        )
        return dict(ok=True, queued="")

    # web/server.py remove_from_dataset and restore_to_dataset

    def do_captions_remove(self, b):
        name = os.path.basename(b["name"])
        assert (self.folder / name).is_file()
        stem = os.path.splitext(name)[0]
        names = [name]
        for ext in {b.get("ext") or ".txt", ".txt"}:
            if (self.folder / (stem + ext)).is_file():
                names.append(stem + ext)
        for ext in (".png", ".webp", ".jpg"):
            if (self.folder / f"{stem}-masklabel{ext}").is_file():
                names.append(f"{stem}-masklabel{ext}")
                break
        dest = self.folder / "removed"
        dest.mkdir(exist_ok=True)
        moved = []
        for n in names:
            s, e = os.path.splitext(n)
            target, k = n, 2
            while (dest / target).exists():
                target, k = f"{s} ({k}){e}", k + 1
            os.replace(self.folder / n, dest / target)
            moved.append([n, target])
        return dict(moved=moved)

    def do_captions_restore(self, b):
        back = []
        for orig, there in b["moved"]:
            src = self.folder / "removed" / os.path.basename(there)
            dst = self.folder / os.path.basename(orig)
            if src.is_file() and not dst.exists():
                os.replace(src, dst)
                back.append(orig)
        return dict(restored=back)

    # web/captions.py options() and ai_captions(); scripts/batch_caption.py

    def caption_options(self):
        def one(key, kind, instruction, tasks):
            return dict(
                key=key,
                label=LABELS[key],
                kind=kind,
                instruction=instruction,
                tasks=tasks,
                default_task=tasks[0] if tasks else "",
            )

        offered = [
            one("florence2_base", "sentences", False, ["<CAPTION>", "<DETAILED>"]),
            one("joycaption_beta_one", "sentences", True, []),
        ]
        if self.qwen:
            offered.append(one("qwen3vl", "sentences", True, []))
        return dict(
            models=[d["label"] for d in offered],
            captioners=offered,
            default_model=LABELS["qwen3vl" if self.qwen else "florence2_base"],
            instruction_tasks=[
                dict(
                    key="training", label="T", tokens=120, instruction=self.instruction
                ),
                dict(key="short", label="S", tokens=60, instruction="Be brief."),
                dict(
                    key="concept", label="C", tokens=120, instruction="Not {concept}."
                ),
            ],
            default_instruction_task="T",
            qwen_available=self.qwen,
        )

    def do_captions_ai(self, b):
        inside = {os.path.abspath(self.folder)}
        only = [p for p in b["only"] if os.path.dirname(os.path.abspath(p)) in inside]
        # As upstream: when nothing valid is left the whole folder is captioned.
        paths = [Path(p) for p in only] or self.pictures()
        paths = [p for p in paths if p.stem not in self.ai_skips]
        assert b["overwrite"] is True and not b.get("add_line")
        self.cap = dict(
            job="",
            done=len(paths),
            total=len(paths),
            ok=0,
            fail=0,
            model=LABELS[b["model"]],
            loaded=True,
        )
        for i, p in enumerate(paths):
            if i == self.ai_stop_after:
                break
            if p.stem in self.ai_fails:
                self.cap["fail"] += 1
                continue
            text = f"{self.ai_text} {p.stem}"
            if b["trigger"] and not self.ai_drops_trigger:
                text = f"{b['trigger']}, {text}"
            p.with_suffix(b["ext"]).write_text(text, encoding="utf-8", newline="")
            self.cap["ok"] += 1
        self.caption_state = "loaded"
        return dict(files=len(paths))

    def comfy(self, req):
        """ComfyUI's GET /queue: all a dataset write may ask of it."""
        assert (req.method, req.url.path) == ("GET", "/queue")
        if self.comfy_error:
            raise self.comfy_error
        if not self.comfy_running:
            raise httpx.ConnectError("refused") from ConnectionRefusedError()
        rows = [[0, x, {}, {}, []] for x in self.comfy_queue]
        return httpx.Response(200, json=dict(queue_running=rows, queue_pending=[]))


LABELS = {
    "florence2_base": "Florence base",
    "joycaption_beta_one": "JoyCaption",
    "qwen3vl": "Qwen3-VL",
}


def make_lab(
    tmp_path, monkeypatch, enable="masks,prep,screen,captions,remove,recaption"
):
    from fizgig_mcp.client import Client
    from fizgig_mcp.comfy_client import ComfyClient
    from fizgig_mcp.runner import Workbench
    from fizgig_mcp.store import Store

    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", enable)
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", json.dumps({"local": str(tmp_path)}))
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    monkeypatch.setenv("FIZGIG_DATASETS", json.dumps([str(tmp_path)]))
    monkeypatch.setenv("FIZGIG_COMFY_URL", "http://127.0.0.1:9188")
    f = DatasetLab(tmp_path)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    w.comfy = ComfyClient(httpx.MockTransport(f.comfy))  # never the real port
    return f, w


def finish(w, plan_id):
    return settled(w, w.run_experiment(plan_id)["experiment_id"])


def writes(f):
    """POSTs that change something: every POST but the dry runs and dupes/status."""
    return [
        (p, b)
        for p, b in f.posts
        if p != "dupes/status"
        and not (p.startswith("captions/") and b.get("apply") is False)
    ]


def private(f, reply):
    """No folder, file name, caption text, run name or log line in a reply."""
    text = json.dumps(reply)
    for secret in (str(f.root), PRIVATE, "a.png", '"subject"', "Making masks", "Done:"):
        assert secret not in text, secret
