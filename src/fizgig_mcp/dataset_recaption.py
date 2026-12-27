"""plan_recaption and plan_caption_restore: caption chosen pictures again, review, keep or undo.

Upstream facts (Fizgig 56dfb585, web/server.py _start_ai_captions, web/captions.py ai_captions,
scripts/batch_caption.py): POST /api/captions/ai {folder, model, task, instruction, max_tokens,
trigger, overwrite, only, ext, ...} starts the caption worker and answers {files: n}. only holds
full paths; without a valid one the WHOLE folder is captioned, so client.py refuses such a
request. The worker reads its pictures from a text file, one path a line. GET captions/status
gives {state, job, done, total, ok, fail, model, phase, loaded, log}: loading or running while it
works, then loaded (the model stays on the GPU) or idle (the worker ended). A finished caption is
"<trigger>, <text>" and replaces the whole file.

Is the model on this computer? A captioner downloads itself on first use and nothing upstream
prevents that, so it is refused unless one of these holds:
- captions/status says that model is loaded now;
- it is qwen3vl and captions/options offers it, which needs its weights file to exist;
- captioners/status says downloaded and its weights are a single file. That flag only means that
  the snapshot folder holds some weights file (huggingface_hub's local_files_only does not check
  for completeness), so for a model in several files an interrupted download passes too.
Small extra files (a tokenizer, a processor) are not covered by any of them.

POST /api/captions/unload {} ends the worker, even in the middle of a job. It is sent once, after
this module's own job, and only when that job loaded the model and nobody has used it since.
"""

from typing import Annotated

from pydantic import Field

from .client import Problem, Uncertain, digest
from .dataset_captions import (
    add_note,
    caption_bytes,
    caption_shas,
    has_trigger,
    read_text,
    sha_bytes,
    written,
)
from .dataset_crops import crop_files
from .dataset_remove import Images
from .dataset_screen import ExperimentHandle
from .dataset_writes import job_polls
from .datasets import CaptionExt, DatasetRef, chosen_pictures, file_sha
from .jobs import check

# registry.py: captioners whose weights are one file, so "downloaded" can be believed.
SINGLE_FILE = frozenset(
    {"florence2_promptgen", "florence2_base", "florence2_large", "wd_eva02_large_v3"}
)
QWEN = "qwen3vl"
DEFAULT_TOKENS = 120  # captions.py ai_captions
TAG_THRESHOLD = 0.35  # the page's default for a tagger
BUSY = frozenset({"loading", "running"})
# What captions/status keeps of the last job until another one starts.
JOB = ("done", "total", "ok", "fail", "model")
Model = Annotated[str, Field(pattern=r"^[a-z0-9_]{1,40}$")]
Task = Annotated[str, Field(pattern=r"^[\w<>-]{1,40}$")]
Instruction = Annotated[str, Field(min_length=1, max_length=4000, pattern=r"\S")]
MaxTokens = Annotated[int, Field(ge=16, le=512)]


def rows(reply, key):
    return [x for x in reply.get(key) or [] if isinstance(x, dict)]


def pick_task(options, captioner, task, instruction):
    """(public task name, task label, instruction text, default token limit)."""
    if not captioner.get("instruction"):
        check(not instruction, "This captioner follows no instruction. Use a task.")
        tasks = captioner.get("tasks") or []
        if not tasks:
            check(not task, "This captioner has no tasks.")
            return None, "", "", DEFAULT_TOKENS
        task = task or captioner.get("default_task")
        check(task in tasks, f"Choose a task of this captioner: {', '.join(tasks)}.")
        return task, task, "", DEFAULT_TOKENS
    check(not (task and instruction), "Give a task or your own instruction, not both.")
    if instruction:
        return "own", "", instruction.strip(), DEFAULT_TOKENS
    offered = {t.get("key"): t for t in rows(options, "instruction_tasks")}
    default = next(
        (
            k
            for k, t in offered.items()
            if t.get("label") == options.get("default_instruction_task")
        ),
        None,
    )
    task = task or default
    check(
        task in offered,
        "Choose one of Fizgig's instruction tasks: "
        + ", ".join(k for k in offered if isinstance(k, str))
        + ".",
    )
    text = str(offered[task].get("instruction") or "").strip()
    check(text, "That task has no instruction in Fizgig.")
    check(
        "{concept}" not in text,
        "That task needs a concept filled in. Give the full text as instruction instead.",
    )
    return task, "", text, offered[task].get("tokens") or DEFAULT_TOKENS


class DatasetRecaption:
    def plan_recaption(
        self,
        dataset: DatasetRef,
        images: Images,
        model: Model | None = None,
        task: Task | None = None,
        instruction: Instruction | None = None,
        max_tokens: MaxTokens | None = None,
        caption_ext: CaptionExt = ".txt",
    ):
        """Preview new AI captions for 1-50 chosen pictures (img- ids), written by a Fizgig captioner on the GPU. model is a captioner key (default Fizgig's own default, normally qwen3vl) that must already be on this computer. task is one of its tasks (such as training or short); instruction replaces it with your own text. The folder's trigger word goes first. Refused while a run is active or queued, or Fizgig or ComfyUI uses the GPU. Each chosen caption is replaced whole, after a local backup of every caption. Submit the plan_id with run_experiment under the recaption grant, review with get_experiment(include_text=true), then keep or use plan_caption_restore."""
        check(len(set(images)) == len(images), "List each picture once.")
        handle, _ = self.dataset(dataset)
        return self.preview_dataset(
            dict(
                operation="recaption",
                dataset=handle,
                images=images,
                model=model,
                task=task,
                instruction=instruction,
                max_tokens=max_tokens,
                caption_ext=caption_ext,
            )
        )

    # -- refusals

    def captioner(self, key):
        """(options, the offered captioner, whether it is loaded now), refused unless its
        model is on this computer."""
        options = self.api("captions/options")
        offered = rows(options, "captioners")
        field, value = ("key", key) if key else ("label", options.get("default_model"))
        found = next((c for c in offered if c.get(field) == value), None)
        keys = ", ".join(str(c.get("key")) for c in offered)
        check(found, f"Fizgig offers no such captioner. It offers: {keys}.")
        key = found["key"]
        now = self.api("captions/status")
        if now.get("loaded") is True and now.get("model") == found.get("label"):
            return options, found, True
        if key == QWEN:
            check(options.get("qwen_available") is True, "Its file is not there.")
            return options, found, False
        entry = next(
            (
                o
                for o in rows(self.api("captioners/status"), "others")
                if o.get("key") == key
            ),
            {},
        )
        check(
            entry.get("downloaded") is True and entry.get("state") != "downloading",
            "That captioner is not downloaded. Download it in Fizgig's Preferences first; "
            "these tools never start a download.",
        )
        check(
            key in SINGLE_FILE,
            "Fizgig cannot tell whether every file of that captioner is here, and a missing "
            "one would be downloaded. Caption one picture with it in Fizgig first and leave "
            "it loaded, or choose another captioner.",
        )
        return options, found, False

    # -- planning

    def draft_recaption(self, args, folder, snap):
        ext = args["caption_ext"]
        pictures = chosen_pictures(snap, args["images"])
        options, captioner, _ = self.captioner(args["model"])
        task, label, instruction, tokens = pick_task(
            options, captioner, args["task"], args["instruction"]
        )
        tokens = args["max_tokens"] or tokens
        only = [str(folder / p.name) for p in pictures]
        check(
            all(p == p.strip() and len(p.splitlines()) == 1 for p in only),
            "A picture's path has a line break or outer spaces, which Fizgig's captioner "
            "cannot read. Rename it first.",
        )
        word = self.api("trigger", folder=str(folder)).get("word") or ""
        trigger = word.strip().rstrip(",").strip()  # the captioner adds its own comma
        chosen = []
        multi = 0
        for picture in pictures:
            path = snap.caption_path(picture)
            raw = caption_bytes(path)
            text = read_text(raw) if raw is not None else ""
            multi += len([ln for ln in text.splitlines() if ln.strip()]) > 1
            chosen.append(
                dict(
                    image=picture.id,
                    picture=picture.name,
                    file=path.name,
                    before_sha=sha_bytes(raw),
                    had_trigger=has_trigger(text, trigger),
                )
            )
        every = caption_shas(folder, ext)
        crops = [[rel, file_sha(folder / rel)] for rel in crop_files(folder, ext)]
        missing = sum(1 for c in chosen if c["before_sha"] is None)
        effects = [
            f"Loads {captioner['key']} on the GPU and replaces {len(chosen)} caption(s) "
            "whole. Every caption of the folder is backed up locally first.",
            "Afterwards the model is unloaded, unless it was already loaded when the run "
            "started.",
            "Fizgig may still fetch small files (a tokenizer or processor) that are not "
            "cached.",
        ]
        if multi:
            effects.append(f"{multi} caption(s) hold several lines; all are replaced.")
        if not trigger:
            effects.append(
                "Fizgig has no trigger word saved for this folder, so the new captions "
                "will have none. Set it on the Captions tab first if you use one."
            )
        plan = dict(
            images=args["images"],
            pictures=len(chosen),
            without_caption=missing,
            several_lines=multi,
            model=captioner["key"],
            task=task,
            max_tokens=tokens,
            trigger_set=bool(trigger),
            caption_ext=ext,
            backup_mb=self.backup_mb(folder, [n for n, _ in every + crops]),
            gpu=True,
            effects=effects,
        )
        body = dict(
            folder=str(folder),
            model=captioner["key"],
            task=label,
            instruction=instruction,
            max_tokens=tokens,
            trigger=trigger,
            overwrite=True,
            add_line=False,
            first_line=False,
            threshold=TAG_THRESHOLD,
            ext=ext,
            only=only,
        )
        private = dict(chosen=chosen, every=every, crops=crops, body=body)
        return plan, dict(private, bound=digest([chosen, every, crops, body]))

    # -- executing

    def execute_recaption(self, r, p, private, folder):
        self.recheck(p, private, folder, gpu=True)
        ext, every, crops = p["caption_ext"], private["every"], private["crops"]
        shas = self.backup(r, folder, [n for n, _ in every + crops])
        check(
            shas == dict(every + crops)
            and caption_shas(folder, ext) == every
            and crop_files(folder, ext) == [n for n, _ in crops],
            "A caption changed since the preview. Nothing was written; preview again.",
        )
        # The backup took time: the same refusals again, right before the POST.
        self.recheck(p, private, folder, gpu=True)
        _, _, was_loaded = self.captioner(p["model"])
        self.refuse_busy(folder, gpu=True, captions=True)
        # The way back: kept before the request, but only once nothing refuses it.
        saved = dict(
            dataset=p["dataset"],
            caption_ext=ext,
            chosen=[dict(c, after_sha=None) for c in private["chosen"]],
        )
        key = "dsc-" + r["experiment_id"]
        self.store.put(key, saved)
        body = private["body"]
        reply = self.send(r, "captions/ai", body)
        if reply["files"] != len(body["only"]):
            add_note(r, "Fizgig reported another number of files than was asked for.")
        # Fizgig's status counts the files it accepted, not the ones asked for.
        status = self.wait_captions(r, private, reply["files"])
        try:
            self.verify_recaption(r, p, private, folder, status, saved, key)
        finally:
            self.free_captioner(r, private, status, was_loaded)

    def free_captioner(self, r, private, status, was_loaded):
        """Unload the caption model this finished job loaded. One request, never repeated;
        whatever goes wrong only adds a note."""
        if was_loaded:
            r["model_unloaded"] = False
            return
        r["model_unloaded"] = None
        try:
            now = self.api("captions/status")
            same = self.client.session == private["session"]
            if same and now.get("loaded") is not True:
                r["model_unloaded"] = True
                return
            if (
                not same
                or now.get("state") != "loaded"
                or any(now.get(k) != status.get(k) for k in JOB)
            ):
                r["model_unloaded"] = False
                add_note(
                    r,
                    "Fizgig restarted or used a caption model again after this job, so "
                    "any loaded one was left loaded.",
                )
                return
            self.api("captions/unload", {})
            r["model_unloaded"] = True
        except Problem:
            add_note(
                r,
                "Fizgig did not confirm that the caption model was unloaded. Check its "
                "Captions tab.",
            )

    def wait_captions(self, r, private, total):
        downloading = False
        for _ in job_polls("The caption job"):
            s = self.api("captions/status")
            if self.client.session != private["session"]:
                raise Uncertain("Fizgig restarted during the caption job.")
            if s.get("total") != total:
                raise Uncertain(
                    "Fizgig's caption status now belongs to another job. Check it."
                )
            if s.get("state") not in BUSY:
                # Fizgig's done is the picture it had reached; these are finished.
                ended = (s.get("ok") or 0) + (s.get("fail") or 0)
                r["progress"] = dict(done=ended, total=total)
                return s
            r["progress"] = dict(done=s.get("done"), total=total)
            if s.get("phase") == "downloading" and not downloading:
                downloading = True
                add_note(r, "Fizgig began to download files for this captioner.")
            self.save(r)

    def verify_recaption(self, r, p, private, folder, status, saved, key):
        chosen = private["chosen"]
        trigger = private["body"]["trigger"]
        images, lost = [], 0
        for c, keep in zip(chosen, saved["chosen"], strict=True):
            raw = caption_bytes(folder / c["file"])
            keep["after_sha"] = sha_bytes(raw)
            text = read_text(raw) if raw is not None else ""
            dropped = c["had_trigger"] and not has_trigger(text, trigger)
            lost += dropped
            images.append(
                dict(
                    image=c["image"],
                    before_sha256=(c["before_sha"] or "")[:12] or None,
                    after_sha256=(keep["after_sha"] or "")[:12] or None,
                    trigger_lost=dropped if trigger else None,
                )
            )
        self.store.put(key, saved)
        ext, mine = p["caption_ext"], {c["file"] for c in chosen}
        before = {n: s for n, s in private["every"] + private["crops"] if n not in mine}
        now = {
            **dict(caption_shas(folder, ext)),
            **{rel: file_sha(folder / rel) for rel in crop_files(folder, ext)},
        }
        others = sum(
            1
            for n in (before.keys() | now.keys()) - mine
            if before.get(n) != now.get(n)
        )
        changed = sum(1 for c in saved["chosen"] if c["after_sha"] != c["before_sha"])
        failed = status.get("fail") or 0
        r["images"] = images
        r["result"] = dict(
            changed=changed,
            unchanged=len(chosen) - changed,
            failed=failed,
            others_changed=others,
            trigger_lost=lost if trigger else None,
            backup=bool(r["backup"]["files"]),
        )
        r["partial"] = changed > 0
        check(
            not others,
            f"{others} caption(s) outside the choice changed during the job. Their earlier "
            "versions are in the local backup.",
        )
        finished = (status.get("ok") or 0) + failed
        check(
            not failed and finished == len(chosen),
            f"{status.get('ok') or 0} of {len(chosen)} pictures were captioned: the job "
            "stopped or failed on the others. See its log in Fizgig.",
        )
        r["partial"] = False

    # -- review and restore

    def recaptioned(self, experiment):
        """(what a finished recaption wrote and replaced, the folder of its backup)."""
        record = self.store.get("exp", experiment)
        check(
            record["plan"]["operation"] == "recaption"
            and record["state"] not in ("submitted", "running"),
            "Choose a finished recaption experiment.",
        )
        saved = self.store.get("dsc", "dsc-" + experiment, True)
        # Failed without an acknowledgement: Fizgig refused the request.
        refused = record["state"] == "failed" and record.get("write") != "acknowledged"
        check(saved and not refused, "That recaption experiment wrote nothing.")
        return saved, self.store.root / "backups" / experiment

    def earlier_text(self, backup, c):
        """(bytes, text) of a caption before the recaption, (None, None) without one."""
        if c["before_sha"] is None:
            return None, None
        raw = caption_bytes(backup / c["file"])
        check(
            sha_bytes(raw) == c["before_sha"],
            "The local backup of a caption is missing or damaged.",
        )
        return raw, read_text(raw)

    def recaption_texts(self, experiment):
        """Each chosen caption before the recaption and as it reads now."""
        saved, backup = self.recaptioned(experiment)
        _, folder = self.dataset(saved["dataset"])
        texts = []
        for c in saved["chosen"]:
            raw = caption_bytes(folder / c["file"])
            texts.append(
                dict(
                    image=c["image"],
                    before=self.earlier_text(backup, c)[1],
                    after=read_text(raw) if raw is not None else None,
                    edited_since=edited(c, raw),
                )
            )
        return texts

    def plan_caption_restore(
        self,
        recaption_experiment: ExperimentHandle,
        images: Images | None = None,
        include_text: bool = False,
    ):
        """Preview putting back the captions a plan_recaption replaced, from its local backup: all of them, or the img- ids in images. A picture that had no caption before keeps its new one. edited_since lists captions changed after the recaption, whose edits would be lost; edits_unknown lists those where that cannot be told. Caption text only with include_text. Execution backs up the current captions first and verifies every file. Submit the plan_id with run_experiment under the recaption grant."""
        check(not images or len(set(images)) == len(images), "List each picture once.")
        saved, _ = self.recaptioned(recaption_experiment)
        return self.preview_dataset(
            dict(
                operation="caption_restore",
                dataset=saved["dataset"],
                recaption_experiment=recaption_experiment,
                images=images,
                caption_ext=saved["caption_ext"],
            ),
            text=include_text,
        )

    def draft_caption_restore(self, args, folder, snap):
        saved, backup = self.recaptioned(args["recaption_experiment"])
        chosen = {c["image"]: c for c in saved["chosen"]}
        wanted = args["images"] or list(chosen)
        check(
            all(i in chosen for i in wanted), "A picture is not part of that recaption."
        )
        by_id = snap.by_id
        here = [i for i in wanted if i in by_id]
        changes, texts, since, unsure = [], [], [], []
        none = direct = 0
        for c in (chosen[i] for i in here):
            raw, text = self.earlier_text(backup, c)
            if raw is None:
                none += 1
                continue
            now = caption_bytes(folder / c["file"])
            if now == raw:
                continue
            since_then = edited(c, now)
            if since_then is not False:
                (unsure if since_then is None else since).append(c["image"])
            # Where Fizgig's save would change the original bytes, they come from the backup.
            by_mcp = written(text) != raw
            direct += by_mcp
            changes.append(
                dict(
                    image=c["image"],
                    file=c["file"],
                    picture=c["picture"],
                    before_sha=sha_bytes(now),
                    after=text,
                    after_sha=c["before_sha"],
                    direct=by_mcp,
                )
            )
            texts.append(
                dict(
                    image=c["image"],
                    before=read_text(now) if now is not None else None,
                    after=text,
                )
            )
        check(changes, "There is nothing to restore: no chosen caption differs.")
        planned = {c["file"] for c in changes}
        every = caption_shas(folder, args["caption_ext"])
        effects = [
            f"Gives {len(changes)} caption file(s) their earlier bytes back after a local "
            "backup of the current ones."
        ]
        if direct:
            effects.append(
                f"Fizgig would change the original bytes of {direct} of them when saving, so the "
                "MCP puts those files back itself."
            )
        if since:
            effects.append(
                f"Overwrites {len(since)} caption(s) edited after the recaption "
                "(edited_since). Leave them out with images to keep the edits."
            )
        if unsure:
            effects.append(
                f"The recaption's end was not seen, so this cannot tell whether "
                f"{len(unsure)} caption(s) were edited since (edits_unknown). Compare the "
                "texts with include_text first."
            )
        plan = dict(
            edit="restore",
            recaption_experiment=args["recaption_experiment"],
            caption_ext=args["caption_ext"],
            changes=len(changes),
            images=[c["image"] for c in changes],
            no_earlier_caption=none,
            pictures_gone=len(wanted) - len(here),
            edited_since=since,
            edits_unknown=unsure,
            written_directly=direct,
            backup_mb=self.backup_mb(folder, sorted(planned)),
            gpu=False,
            effects=effects,
        )
        private = dict(
            changes=changes,
            untouched={n: s for n, s in every if n not in planned},
            texts=texts,
            bound=[changes, every],
        )
        return plan, private

    def execute_caption_restore(self, r, p, private, folder):
        self.execute_captions(r, p, private, folder)


def edited(c, raw):
    """Whether a caption changed after the recaption, None when its result is not known."""
    return None if c["after_sha"] is None else sha_bytes(raw) != c["after_sha"]
