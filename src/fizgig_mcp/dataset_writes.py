"""Shared machinery for the dataset write plans (masks, prep, screen, captions, picture
removal and restore, recaption and caption restore).

Every plan is previewed with plan_* and executed once by run_experiment under its own grant.
Before any write, here and again in the worker just before the POST: the folder must be inside
FIZGIG_DATASETS; no run that is starting, running, paused or queued may read it, as its training
folder or a further one (run_folders.py; upstream refuses only a running one, captions/save would queue an edit into a live run, and the queue can start a run
mid-write); a GPU step is refused while any run is active, paused or queued and for every other
reason in gpu_busy.py; no prep or Look Filter job may be running (upstream runs one at a time);
and the folder's pictures, captions and masks must be unchanged since the preview. A refusal that
passes with time is Busy: when the worker meets one before its first POST, the record goes to busy
and the plan stays usable. A lost POST is never sent again: the record goes to unknown.

Private plan data (paths, file names, planned caption text) stays in the local store under a
dsp- key and never reaches a reply.
"""

import logging
import os
import shutil
import time
from pathlib import Path

from .client import Problem, Uncertain, digest
from .curate_record import NAME as CURATE_RECORD
from .datasets import file_sha, same_path, snapshot
from .gpu_busy import AI_CAPTIONS, CAPTION_MODEL, PAUSED_RUN, Busy, is_paused, refuse
from .jobs import check, poll
from .review_files import is_link
from .run_folders import use_of
from .training_status import NO_LOG, active_use, any_active

# Operations that an AI caption job in Fizgig could collide with.
CAPTION_OPERATIONS = frozenset(
    {"captions", "picture_removal", "picture_restore", "recaption", "caption_restore"}
)
OPERATIONS = CAPTION_OPERATIONS | {"masks", "prep", "screen"}
# Plan fields that describe the moment, not the change: left out of the binding.
VOLATILE = frozenset({"notes", "warnings"})
MB = 1024**2
FROZEN = (
    "Curate froze this folder (curate-snapshot.json). After this change it no longer matches "
    "its record, and Curate refuses it. Better make the change in Curate and freeze again."
)


def size_text(n):
    return f"{n / MB:.1f} MB" if n >= MB // 10 else f"{n} bytes"


def folder_id(folder):
    """The folder's identity, None when it is gone or reached through a link."""
    try:
        s = os.stat(folder)
        return [s.st_dev, s.st_ino] if folder.resolve() == folder else None
    except OSError:
        return None


def check_folder(private, folder):
    """A folder moved, replaced or linked elsewhere since the plan is never written to."""
    check(
        folder_id(folder) == private["folder_id"],
        "The dataset folder was moved or replaced. The rest was not written.",
    )


def refuse_unless(condition, reason, message):
    if not condition:
        raise Busy(message, [reason])


def meets_captions(plan):
    """Whether an AI caption job in Fizgig is in the way: the step edits captions, or its
    route (masks/make, look/scan) calls captions.unload(), which ends that job midway."""
    op = plan["operation"]
    look = op == "screen" and plan["action"] == "scan" and "look" in plan["checks"]
    return op in CAPTION_OPERATIONS or op == "masks" or look


def changes_files(args):
    """Whether the step changes a picture, caption or mask: a scan does not, and a restore
    brings back what was there."""
    op = args["operation"]
    scan = op == "screen" and args["action"] == "scan"
    return not scan and op not in ("picture_restore", "caption_restore")


# Why a run forbids a write, by how it uses the folder (run_folders.use_of).
FURTHER = (
    "reads this dataset too, as another subject, regularisation, edit or slider folder, or as "
    "part of its training folder."
)
POSSIBLE = (
    "may read this dataset: Fizgig does not say for certain which further folders it reads, "
    "and this one is named in its settings or lies beside or inside its training folder."
)
IN_USE = dict(
    training="A run is starting, training or paused on this dataset.",
    further=f"A run that is starting, training or paused {FURTHER}",
    possible=f"A run that is starting, training or paused {POSSIBLE}",
)
QUEUED = dict(
    training="A run is queued on this dataset.",
    further=f"A queued run {FURTHER}",
    possible=f"A queued run {POSSIBLE}",
)
UNSAID = (
    "Fizgig does not say which folders an active or queued run reads, or names one only by a "
    "relative path. If this dataset is one of them, wait until that run has finished."
)
# A queued caption job works in its own folder and that folder's detail crops.
CAPTION_JOB = dict(TRAIN_SUBFOLDERS=False)


def job_polls(what):
    """poll(), whose deadline says the job may still be running and writing."""
    try:
        yield from poll()
    except Uncertain:
        raise Uncertain(
            f"{what} is still running in Fizgig at the polling deadline, so its result "
            "is unknown and it may still be writing. Check it in Fizgig."
        ) from None


class DatasetWrites:
    """Workbench mixin: prepare, guard and run dataset write plans."""

    # -- planning

    def preview_dataset(self, args, text=False):
        plan, binding, busy, guard = self.prepare_dataset(args)
        result = self.register(args, plan, binding, busy)
        if text:
            result["texts"] = self.store.get("dsp", guard).get("texts", [])
        return result

    def prepare_dataset(self, args):
        op = args["operation"]
        handle, folder = self.dataset(args["dataset"])
        check(handle == args["dataset"], "Resolve the dataset to a ds- handle first.")
        self.writable(folder)
        identity = folder_id(
            folder
        )  # taken once: the preview and the submission must agree
        check(identity, "The dataset folder is missing or reached through a link.")
        remarks = self.refuse_busy(
            folder, gpu=self.needs_gpu(args), captions=meets_captions(args)
        )
        snap = snapshot(folder, args.get("caption_ext", ".txt"))
        draft, private = getattr(self, "draft_" + op)(args, folder, snap)
        if changes_files(args) and os.path.lexists(folder / CURATE_RECORD):
            remarks["warnings"] = [*remarks.get("warnings", []), FROZEN]
        plan = dict(operation=op, dataset=handle, **draft, **remarks)
        stable = {k: v for k, v in plan.items() if k not in VOLATILE}
        binding = digest(
            [
                self.client.session,
                stable,
                identity,
                snap.binding,
                private.pop("bound", None),
            ]
        )
        guard = "dsp-" + binding[:24]
        self.store.put(
            guard,
            dict(
                private,
                folder=str(folder),
                folder_id=identity,
                snapshot=snap.binding,
                session=self.client.session,
            ),
        )
        return plan, binding, [], guard

    def needs_gpu(self, args):
        return args["operation"] == "recaption" or (
            args["operation"] == "masks" and bool(args.get("sam_include"))
        )

    def refuse_busy(self, folder, gpu=False, captions=False):
        """Busy for every state that forbids this write; the VOLATILE plan fields for what
        merely matters."""
        run = self.run_status()
        use = active_use(run, folder)
        refuse_unless(
            use not in IN_USE,
            "run on this dataset",
            f"{IN_USE.get(use)} Dataset changes wait until it has finished or been stopped.",
        )
        uses = {use}
        for item in (run.get("web_queue") or {}).get("items") or []:
            use = self.queued_use(item, folder) if isinstance(item, dict) else None
            refuse_unless(
                use not in QUEUED,
                "queued run on this dataset",
                f"{QUEUED.get(use)} Fizgig's queue could start it during the write. Remove "
                "it from the queue or wait until it has finished.",
            )
            uses.add(use)
        unsaid = [UNSAID] if "unknown" in uses else []
        prep = self.api("prep/status", since=NO_LOG).get("state")
        look = self.api("look/status").get("state")
        refuse_unless(
            prep != "running" and look != "running",
            "image prep" if prep == "running" else "look filter",
            "Image Prep or the Look Filter is busy in Fizgig. Wait for it to finish.",
        )
        if captions:
            refuse_unless(
                self.api("captions/status").get("state") in ("idle", "loaded"),
                AI_CAPTIONS,
                "An AI caption job is busy in Fizgig. Wait for it to finish.",
            )
        if gpu:  # a loaded caption model is used by a recaption and unloaded for SAM
            _, busy, warnings = self.gpu_use(frees={CAPTION_MODEL}, run=run)
            refuse(([PAUSED_RUN] if is_paused(run) else []) + busy)
            warnings = unsaid + warnings
            return dict(warnings=warnings) if warnings else {}
        remarks = dict(warnings=unsaid) if unsaid else {}
        if any_active(run):
            note = "A run is training on another folder. This step uses the CPU only."
            remarks["notes"] = [note]
        return remarks

    def queued_use(self, item, folder):
        """use_of() for one queue entry. The queue's list has no settings, queue/item has.
        When they cannot be read the entry may be the run that is starting now: refuse."""
        main = item.get("image_folder")
        use = use_of(folder, main, CAPTION_JOB)
        if item.get("kind") == "captions" or use == "training":
            return use
        try:
            values = self.api("queue/item", id=item.get("id")).get("values")
        except Problem:
            raise Busy(
                "The settings of a queued run could not be read, or Fizgig's queue changed "
                "during the check. Try again.",
                ["queue unclear"],
            ) from None
        return use_of(folder, main, values, item.get("family"))

    # -- executing

    def dataset_work(self, r, guard):
        """Run one dataset plan; sets the record's final state itself."""
        p = r["plan"]
        try:
            private = self.store.get("dsp", guard)
            getattr(self, "execute_" + p["operation"])(
                r, p, private, Path(private["folder"])
            )
            if r["state"] == "running":
                # One plan is one step; done, result and progress hold the pictures.
                r.update(state="complete", completed=r["total"])
        except Uncertain as e:
            r.update(state="partial" if r.get("partial") else "unknown", detail=str(e))
        except Problem as e:
            if "write" not in r:
                self.drop_backup(r)
            if isinstance(e, Busy) and "write" not in r:
                raise  # nothing was sent: the plan stays usable
            detail = str(e)
            if r.get("write") == "acknowledged":
                detail += " A write was confirmed, so files did change: check them."
            r.update(state="partial" if r.get("partial") else "failed", detail=detail)
        except Exception as e:
            logging.getLogger(__name__).error(
                "Dataset worker failed (%s)", type(e).__name__
            )
            r.update(
                state="unknown",
                detail="Unexpected response or local error. Check the dataset in Fizgig.",
            )
        r["partial"] = r["state"] == "partial"  # the flag never contradicts the state

    def recheck(self, p, private, folder, gpu=False):
        """Immediately before the POST: the same refusals, the same session and files. The
        session comes after the status calls: one of them may log in to a restarted Fizgig."""
        check_folder(private, folder)
        self.writable(folder)
        self.refuse_busy(folder, gpu=gpu, captions=meets_captions(p))
        check(
            self.client.session == private["session"],
            "Fizgig restarted after the preview. Nothing was written; preview again.",
        )
        check_folder(private, folder)
        snap = snapshot(folder, p.get("caption_ext", ".txt"))
        check(
            snap.binding == private["snapshot"],
            "The dataset changed since the preview. Nothing was written; preview again.",
        )
        return snap

    def still_allowed(self, p, private, folder):
        """Between the POSTs of one plan: the session, the refusals and the folder itself,
        not its files (the plan's own earlier POSTs changed them)."""
        self.refuse_busy(folder, captions=p["operation"] in CAPTION_OPERATIONS)
        check(
            self.client.session == private["session"],
            "Fizgig restarted during the plan. The rest was not sent.",
        )
        check_folder(private, folder)

    def send(self, r, route, body):
        """One POST, never repeated. A lost reply raises Uncertain (state unknown)."""
        r["write"] = "sent"
        self.save(r)
        reply = self.api(route, body)
        r["write"] = "acknowledged"
        return reply

    def wait_prep(self, r, folder):
        """Poll Fizgig's one prep job (masks and Image Prep share it) to its end state."""
        for _ in job_polls("The prep job"):
            s = self.api("prep/status", since=NO_LOG)
            if s.get("state") == "running":
                r["progress"] = "running"
                continue
            if "progress" in r:
                r["progress"] = "finished"  # however it ended: state says that
            if not same_path(s.get("folder"), folder):
                raise Uncertain(
                    "Fizgig's prep job now belongs to another folder. Check it."
                )
            return s.get("state")

    def prep_log(self):
        """The finished job's log, read once and never stored or returned."""
        log = self.api("prep/status", since=0).get("log")
        return log if isinstance(log, str) else ""

    # -- local backups

    def backup_need(self, folder, names):
        """(regular files among names, their bytes); refused when they exceed what is left of
        the FIZGIG_STORAGE_MB budget after the earlier backups, or when the backups folder is a
        link: the copies would leave the state folder through it."""
        names = [n for n in names if not is_link(folder / n) and (folder / n).is_file()]
        root = self.store.root / "backups"
        check(
            not is_link(root),
            "The backups folder in the MCP's state folder is a link. Replace it with a plain "
            "folder first. Nothing was written.",
        )
        used = 0
        if root.is_dir():
            for p in root.rglob("*"):
                try:
                    if p.is_file():
                        used += p.stat().st_size
                except OSError:
                    pass
        need = sum((folder / n).stat().st_size for n in names)
        check(
            used + need <= self.store.limit,
            f"The local backup needs {size_text(need)}, more than the "
            f"{size_text(max(0, self.store.limit - used))} left of the backup budget. "
            "Raise FIZGIG_STORAGE_MB or clear old backups. Nothing was written.",
        )
        return names, need

    def backup_mb(self, folder, names):
        """The preview's backup size in MB, refused there when over the budget."""
        _, need = self.backup_need(folder, names)
        return max(0.001, round(need / MB, 3)) if need else 0.0

    def drop_backup(self, r):
        """Remove this run's own backup: it wrote nothing, and a later run makes a new one."""
        if r.pop("backup", None):
            shutil.rmtree(
                self.store.root / "backups" / r["experiment_id"], ignore_errors=True
            )

    def backup(self, r, folder, names):
        """Copy files (paths relative to folder) into FIZGIG_STATE/<instance>/backups/
        <experiment>/ before an overwrite. Links are never followed."""
        names, _ = self.backup_need(folder, names)
        if not names:
            r["backup"] = dict(files=0)
            return {}
        root = self.store.root / "backups"
        root.mkdir(mode=0o700, exist_ok=True)
        os.chmod(root, 0o700)
        dest = root / r["experiment_id"]
        dest.mkdir(mode=0o700, exist_ok=True)
        shas = {}
        try:
            for n in names:
                src = folder / n
                check(
                    not is_link(src),
                    "A file became a link during backup. Nothing was written.",
                )
                (dest / n).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copy2(src, dest / n)
                shas[n] = file_sha(dest / n)
                check(
                    shas[n] is not None and shas[n] == file_sha(src),
                    "Backup copy failed. Nothing was written.",
                )
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        r["backup"] = dict(
            files=len(names),
            sha256=[s[:12] for s in sorted(shas.values())][:200],
            created_unix=int(time.time()),
        )
        self.save(r)
        return shas
