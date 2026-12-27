"""Start, pause, resume and stop training: one reviewed plan, one request, then reads only.

Each action has its own grant and its own plan tool; run_experiment sends it. The plan binds the
Fizgig session and commit, the run slot and, for a start or resume, the settings, the trainer's
command and every training file. The worker prepares it all again, reads the run slot a last time
and sends one POST. Upstream takes no run id and has no conditional request, so a change in the
moment after that read cannot be prevented, only reported.

A POST is never repeated. After a lost reply, a restart of this MCP or a start that Fizgig
postponed, submitting the same plan again only reads. lifecycle_facts.py holds the upstream facts.
"""

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

from filelock import Timeout
from pydantic import Field

from . import settings_effects, settings_form
from .client import Problem, Uncertain, digest
from .datasets import same_path, snapshot
from .gpu_busy import STUDIO_FREES, Busy, is_paused, refuse, run_reasons, with_warnings
from .history import RunHandle
from .jobs import check
from .launch_command import writes_to
from .lifecycle_facts import (
    MOVES,
    OPERATIONS,
    PAUSE,
    REFMOD,
    RESUME_RUN,
    ROUTES,
    START,
    STOP,
    checked_run,
    complete_state,
    files_digest,
    inputs_digest,
    paused_slot,
    phase,
    resume_cost,
    saved_epoch,
    slot,
    start_cost,
    state_epoch,
    supported,
)
from .new_training import EFFECTS as SETUP_EFFECTS
from .new_training import SetupHandle
from .start_form import StartForm, launch_digest
from .training_log import old_logs
from .training_status import number, safe_text, slot_record

WarningId = Annotated[str, Field(pattern=r"^warn-[a-f0-9]{12}$")]

READ_DELAY = 2.0  # seconds between the reads after a request
READ_TRIES = 15
DOWNLOAD = "model download, then a run"
BETWEEN = "run between two steps"
NOTHING = "Nothing was sent."
RACE = (
    "Fizgig's request carries no run id. The run is read again immediately before the "
    "request, but a change in the moment between the two still goes through: the request "
    "then acts on whatever Fizgig is running or has paused."
)
CHECKPOINTS = {
    START: "Writes checkpoints and saved states under the form's LoRA name on its own save "
    "schedule. Fizgig refuses a name that already has files in the output folder.",
    PAUSE: "A pause is a request. The run trains on to the end of the current epoch (a "
    "fine-tune: its rotation), then tries to save its state and end. It can be resumed only if "
    "a saved state is there: if that save fails, a resume starts from an older one, and with "
    "none the run simply ends.",
    RESUME_RUN: "Trains on from the saved state in the same run record and output folder. "
    "Later epochs save beside the earlier ones.",
    STOP: "Ends the run at once. Everything trained since its last save is lost. Saved "
    "checkpoints and states stay, and Continue in Fizgig can carry on from the newest state. "
    "saved_epoch is that state, not the newest LoRA: when Fizgig saves both, it writes the LoRA "
    "first and the state after it, so a save of the last moments may not show yet; a pause can "
    "save a state alone.",
}
SETUP_CHECKPOINTS = (
    "Writes checkpoints and saved states under this setup's LoRA name and on its save schedule, "
    "into its own new output folder."
)
EFFECTS = {
    START: (
        "Uses the GPU until the run ends, is paused or is stopped.",
        "Unloads Studio's model and the caption model, and pauses Studio's queue. A training "
        "share or previews for a helper computer are not cut off: the start waits for them.",
        "Replaces Fizgig's last run on its page. Open pages keep their own form values.",
    ),
    PAUSE: ("Holds Fizgig's queue, if it has entries, until the run is resumed.",),
    RESUME_RUN: (
        "Uses the GPU until the run ends, is paused or is stopped.",
        "Unloads Studio's model and the caption model, and pauses Studio's queue. A training "
        "share or previews for a helper computer are not cut off: the resume waits for them.",
        "Uses the settings the run had. Later edits in the form, such as preview prompts or "
        "the learning rate, are not taken; resume in Fizgig if you want them.",
    ),
    STOP: (
        "Holds Fizgig's queue, if it has entries, until someone presses Start queue.",
    ),
}
RETRIES = (
    "If the run ends out of memory, Fizgig may start it again by itself, from its newest save "
    "or from the beginning, with the same or lighter settings than the ones shown here."
)
ANYWAY = (
    ' Fizgig\'s "start anyway" covers every warning, not only the ones listed: one that '
    "first appears in that last moment is accepted with them."
)
CLAIM_WINDOW = (
    120  # seconds after the request in which a new start or resume counts as its own
)
UNBOUND = frozenset({"cost", "old_logs"})  # shown with a start, but no part of it
DONE = {
    "started": "Fizgig started the run.",
    "resumed": "Fizgig resumed the run.",
    "pause_requested": "Fizgig accepted the pause. The run trains to the end of its epoch and "
    "then pauses: get_training_status shows whether it has.",
    "paused": "The run is paused.",
    "stopped": "The run is stopped.",
}
WAITING = {
    "queued": "Fizgig accepted the start but waits for the GPU first. It starts by itself.",
    "downloading": "Fizgig is downloading the model's files and starts the run afterwards.",
}


@dataclass(frozen=True)
class Draft:
    """A prepared action: the public plan plus what the request and the reads after it need."""

    plan: dict
    binding: str
    slot: str
    target: dict  # what the reads after the request look for
    dry_run: tuple = ()  # a start or resume: (family, values, folder) and its expected digest
    body: dict = field(default_factory=dict)
    busy: tuple = ()
    warnings: tuple = ()
    private: tuple = ()  # texts that must not leave in an upstream message

    def public(self):
        return with_warnings(self.plan, list(self.warnings))


def warning_id(text):
    return "warn-" + digest(text)[:12]


class Lifecycle(StartForm):
    """Workbench mixin: the four training actions."""

    def plan_training_start(
        self,
        accept_warnings: Annotated[list[WarningId], Field(max_length=20)] | None = None,
        setup: SetupHandle | None = None,
    ):
        """Preview starting training with the form saved in Fizgig for the selected model and folder, or with a setup from plan_new_training, which leaves that form alone. Shows the settings that would really run, recorded cost, what gets unloaded and every warning Fizgig raises. With warnings there is no plan_id until accept_warnings names exactly the ids listed in warnings_to_accept: show them to the user first. Standard LoRA forms only. Starts nothing itself: after the user approves, call run_experiment once (grant train_start)."""
        accepted = sorted(set(accept_warnings or []))
        args = dict(operation=START, accept_warnings=accepted)
        if setup:
            args["setup"] = setup
        draft = self.draft_start(args)
        listed = sorted(x["id"] for x in draft.plan["warnings_to_accept"])
        if listed != accepted:
            return dict(
                draft.public(),
                state="warnings" if listed else "no_such_warning",
                plan_id=None,
                busy=list(draft.busy),
                **self.upstream_warning(),
            )
        return self.register(args, draft.public(), draft.binding, list(draft.busy))

    def plan_training_pause(self, run: RunHandle):
        """Preview pausing one training run, named by its handle from get_training_status. The run saves its state at the end of the current epoch and can be resumed. Works while the GPU is busy. Pauses nothing itself: after the user approves, call run_experiment once (grant train_pause)."""
        return self.preview(dict(operation=PAUSE, run=run))

    def plan_training_resume(self, run: RunHandle):
        """Preview resuming the paused run, named by its handle from get_training_status, from its saved state with the settings it had. Resumes nothing itself: after the user approves, call run_experiment once (grant train_resume)."""
        return self.preview(dict(operation=RESUME_RUN, run=run))

    def plan_training_stop(self, run: RunHandle):
        """Preview stopping one running or paused run, named by its handle from get_training_status. Work since its last save is lost; prefer a pause to keep it. Works while the GPU is busy. Stops nothing itself: after the user approves, call run_experiment once (grant train_stop)."""
        return self.preview(dict(operation=STOP, run=run))

    # -- preparing

    def prepare_lifecycle(self, args):
        """Workbench.prepare() for these actions: the binding is also the worker's guard."""
        draft = self.draft_lifecycle(args)
        return draft.public(), draft.binding, list(draft.busy), draft.binding

    def draft_lifecycle(self, args):
        if args["operation"] != START:
            return self.draft_control(args)
        draft = self.draft_start(args)
        listed = sorted(x["id"] for x in draft.plan["warnings_to_accept"])
        check(
            listed == args["accept_warnings"],
            "Fizgig's warnings changed since the preview. Preview again.",
        )
        return draft

    def live_run(self):
        """The run slot, once Fizgig's version and reply are ones this action was checked on."""
        run = checked_run(self.run_status())
        # After that read, so a new session is asked for its own commit.
        supported(self.upstream()["observed"])
        return run

    def bind(self, *parts):
        return digest([self.client.session, self.upstream()["observed"], *parts])

    def refuse_unsettled(self, run):
        """Work of Fizgig's own that a start or resume would cut across."""
        check(
            not run["startup"],
            "Fizgig is asking what to do with an interrupted run. Answer it there first.",
        )
        check(
            (run.get("move") or {}).get("state") not in MOVES,
            "A run is moving to or from another computer. Finish that in Fizgig first.",
        )

    def draft_start(self, args):
        run = self.live_run()
        self.refuse_unsettled(run)
        check(
            not is_paused(run),
            "A run is paused, and a start would replace it. Resume or stop it first.",
        )
        session = self.client.session
        _, busy, notes = self.gpu_use(STUDIO_FREES, run=run)
        if self.api("fetch").get("then_start"):
            busy.append(DOWNLOAD)
        saved, schema, form_digest, values, state = self.startable_form(
            args.get("trial"), args.get("setup")
        )
        folder = Path(saved.folder)
        check(
            folder.is_absolute() and folder.is_dir(), "The training folder is missing."
        )
        trigger = str(self.api("trigger", folder=saved.folder).get("word") or "")
        private = self.private_texts(schema, values, saved.folder, trigger)
        asked = (saved.family, values, saved.folder)
        launch = self.dry_run(*asked, private)
        paths = [f.key for f in schema.fields.values() if f.is_path]
        files = inputs_digest(saved.folder, values, paths)
        inputs = self.launch_inputs(launch)
        if trial := args.get("trial"):
            self.check_trial(trial, inputs, files)
        setup = args.get("setup")
        facts = self.setup_facts(setup, launch) if setup else {}
        will_run = settings_effects.from_plan(launch, schema, values)
        listed = {warning_id(t): t for t in launch["warnings"]}
        rows = self.api("runs")["runs"]
        plan = dict(
            operation=START,
            accept_warnings=args["accept_warnings"],
            **({"trial": trial} if trial else {}),
            **facts,
            gpu=True,
            family=saved.family,
            name=settings_form.shown(schema, settings_form.NAME, values["LORA_NAME"]),
            dataset=self.dataset_handle(folder),
            dataset_pictures=len(snapshot(folder).pictures),
            will_run=will_run,
            settings_sha256=digest(values),
            warnings_to_accept=[
                dict(id=k, text=settings_form.redact([t], private)[0])
                for k, t in listed.items()
            ],
            settings_notes=settings_effects.warnings(
                schema, values, {}, will_run, state, trigger.strip(", ")
            ),
            cost=start_cost(rows, saved.family, saved.folder, values),
            old_logs=old_logs(1),
            checkpoints=SETUP_CHECKPOINTS if setup else CHECKPOINTS[START],
            effects=[
                *(SETUP_EFFECTS if setup else ()),
                *EFFECTS[START],
                RETRIES,
                *(() if setup else self.preview_download(values)),
            ],
            race="Fizgig cannot reserve the GPU or its run slot. They are read again "
            "immediately before the request, but another page can still act in between."
            + (ANYWAY if listed else ""),
        )
        body = dict(family=saved.family, values=values, image_folder=saved.folder)
        check(
            self.client.session == session, "Fizgig restarted meanwhile. Preview again."
        )
        return Draft(
            plan=plan,
            binding=self.bind(
                {k: v for k, v in plan.items() if k not in UNBOUND},
                body,
                form_digest,
                trigger,
                inputs,
                files,
            ),
            slot=slot(run),
            target=dict(
                operation=START,
                known=[r.get("id") for r in rows],
                family=saved.family,
                folder=saved.folder,
                values=digest(values),
            ),
            dry_run=(asked, launch_digest(launch)),
            body=dict(body, anyway=True) if listed else body,
            busy=tuple(busy),
            warnings=tuple(notes),
            private=tuple(private),
        )

    def draft_control(self, args):
        op = args["operation"]
        origin = self.store.get("run", args["run"])
        rows = self.api("runs")["runs"]
        run = self.live_run()
        row = next(
            (
                r
                for r in rows
                if r.get("id") == origin["id"] and r.get("lora") == origin["lora"]
            ),
            None,
        )
        check(row, "That run is no longer in Fizgig's history.")
        now = phase(run)
        check(now != "none", f"Fizgig has no run to {ROUTES[op]} now.")
        check(
            slot_record(run, rows) is row
            and (now == "paused" or run.get("history_id")),
            "That is not the run Fizgig has now, or Fizgig's history does not tell clearly. "
            "Take the handle from get_training_status, or use Fizgig's own page.",
        )
        if now == "between":
            raise Busy(
                "The run is between two steps, when Fizgig ignores this request. Try again "
                "in a moment.",
                [BETWEEN],
            )
        plan = dict(
            operation=op,
            run=args["run"],
            gpu=op == RESUME_RUN,
            family=safe_text(run["family"]),
            target_state=now,
            checkpoints=CHECKPOINTS[op],
            effects=list(EFFECTS[op]),
            race=RACE,
        )
        extra = getattr(self, "draft_" + ROUTES[op])(run, row, plan)
        busy, notes, bound, dry_run, private = extra or ((), (), None, (), ())
        progress = run.get("progress") if isinstance(run.get("progress"), dict) else {}
        # Progress moves on while the plan is reviewed, so it is shown but not bound.
        moment = dict(
            epoch=number(progress.get("epoch")),
            total_epochs=number(progress.get("total_epochs")),
            saved_epoch=saved_epoch(row),
        )
        logs = dict(old_logs=old_logs(1)) if op == RESUME_RUN else {}
        return Draft(
            plan=dict(plan, now=moment, **logs),
            binding=self.bind(plan, slot(run), row["id"], bound),
            slot=slot(run),
            target=dict(operation=op, id=row["id"], resumed_at=row.get("resumed_at")),
            dry_run=dry_run,
            private=tuple(private),
            busy=tuple(busy),
            warnings=tuple(notes),
        )

    def draft_pause(self, run, row, plan):
        check(plan["target_state"] == "running", "The run is already paused.")
        check(
            not run["pause"],
            "A pause is already requested. The run stops at the end of this epoch.",
        )
        check(
            run["family"] != REFMOD,
            "Fizgig cannot pause a RefMod: it is made in one go.",
        )

    def draft_stop(self, run, row, plan):
        if plan["target_state"] == "paused":
            plan["checkpoints"] = (
                "The paused run is set aside. Its checkpoints and saved states stay, but it "
                "can no longer be resumed: Continue in Fizgig carries it on instead."
            )

    def draft_resume(self, run, row, plan):
        check(plan["target_state"] == "paused", "The run is not paused.")
        self.refuse_unsettled(run)
        state = run.get("resume")
        check(
            run.get("resume_mode") == "state",
            "This paused run is not resumed from a saved state (a fine-tune, for example), so "
            "what it would train cannot be checked. Resume it in Fizgig.",
        )
        check(
            isinstance(state, str) and os.path.isabs(state) and complete_state(state),
            "The paused run's saved state is missing or incomplete, so it cannot be resumed.",
        )
        folder = run["image_folder"]
        check(
            os.path.isabs(folder) and os.path.isdir(folder),
            "The run's training folder is missing.",
        )
        # As upstream's _plan() does for a resume.
        values = dict(run["values"], RESUME_TRAINING=state)
        schema, _ = self.form_schema(run["family"])
        trigger = str(self.api("trigger", folder=folder).get("word") or "")
        asked = (run["family"], values, folder)
        private = self.private_texts(schema, values, folder, trigger)
        launch = self.dry_run(*asked, private)
        check(
            writes_to(launch, run, row),
            "A resume would not write to this run's own output folder and name, or that "
            "cannot be checked. Fizgig takes the folder in Preferences when the run's form "
            "names none. Set it back there, or resume in Fizgig.",
        )
        done, total = state_epoch(state), values.get("MAX_TRAIN_EPOCHS")
        plan.update(
            dataset=self.dataset_handle(Path(folder)),
            from_epoch=done,
            to_epoch=settings_form.number(total),
            will_run=settings_effects.from_plan(launch, schema, values),
            settings_sha256=digest(run["values"]),
        )
        plan["cost"] = resume_cost(row)
        plan["effects"] += [RETRIES, *self.preview_download(values)]
        if held_queue(run):
            plan["effects"].append(
                "Fizgig's queue has entries: they can start by themselves after this run."
            )
        paths = [f.key for f in schema.fields.values() if f.is_path]
        bound = [
            self.launch_inputs(launch),
            files_digest([state]),
            inputs_digest(folder, values, paths),
        ]
        busy, notes = self.launch_busy(run)
        return busy, notes, bound, (asked, launch_digest(launch)), private

    def launch_busy(self, run):
        """(reasons, warnings) of the GPU check. A queue held for the pause does not block its
        resume: it cannot start anything before the run is back."""
        if held_queue(run):
            run = dict(run, web_queue={})
        return self.gpu_use(STUDIO_FREES, run=run)[1:]

    # -- acting

    def lifecycle_work(self, r, guard):
        """Send the reviewed request once and record what the reads after it show."""
        op = r["plan"]["operation"]
        try:
            draft = self.ready(r["plan"], guard)
            if trial := r["plan"].get("trial"):  # its limits, after everything slow
                self.trial_gate(trial)
            if setup := r["plan"].get(
                "setup"
            ):  # its folders and look file, just as late
                self.setup_gate(setup)
        except Busy:
            raise
        except Problem as e:
            raise Problem(f"{e} {NOTHING}") from None
        target = dict(draft.target, sent_at=time.time())
        self.store.put(target_key(r), target)
        r["request"] = "sent"
        self.save(r)
        reply = None
        try:
            reply = self.api(ROUTES[op], draft.body)
        except Uncertain:
            pass
        except Problem as e:
            r["request"] = "rejected"
            raise Problem(f"{e} The request was refused.") from None
        if reply is not None:
            r["request"] = "acknowledged"
            if self.postponed_or_refused(r, reply, draft.private):
                return
        self.follow(r, target)

    def ready(self, plan, guard):
        """Everything again. Then, as the last reads before the request, the GPU, Fizgig's dry
        run with its warnings, and the run slot."""
        known = ("operation", "run", "accept_warnings", "trial", "setup")
        args = {k: plan[k] for k in known if k in plan}
        draft = self.draft_lifecycle(args)
        refuse(draft.busy)
        check(
            draft.binding == guard,
            "Session, run, settings or files changed. Preview again.",
        )
        session = self.client.session
        if draft.dry_run:
            refuse(self.launch_busy(self.run_status())[0])
            asked, expected = draft.dry_run
            launch = self.dry_run(*asked, draft.private)
            check(
                launch_digest(launch) == expected,
                "Fizgig's launch check or its warnings changed just now. Preview again.",
            )
        run = checked_run(self.run_status())
        if args["operation"] == START:
            refuse(run_reasons(run))
        check(
            slot(run) == draft.slot and self.client.session == session,
            "The run changed just before the request. Preview again.",
        )
        return draft

    def postponed_or_refused(self, r, reply, private):
        """Replies that did not act at once. True when the record is final."""
        if reply.get("ok") is False:
            raise Problem("Fizgig found nothing to stop. The run was left as it is.")
        for key, what in (("problems", "problems"), ("warnings", "new warnings")):
            if reply.get(key) and not reply.get("ok"):
                found = " ".join(settings_form.redact(reply[key], private))
                raise Problem(f"Fizgig started nothing because of {what}: {found}")
        waiting = (
            "downloading"
            if reply.get("fetching")
            else "queued"
            if reply.get("queued")
            else None
        )
        if waiting:
            r.update(state="partial", outcome=waiting, detail=WAITING[waiting])
        return bool(waiting)

    def follow(self, r, target):
        """Read until the effect shows. Never another request."""
        lost = r["request"] != "acknowledged"
        seen = None
        for n in range(READ_TRIES):
            if n:
                time.sleep(READ_DELAY)
            try:
                seen = self.observe(target)
            except Problem:
                continue
            if seen[0]:
                break
        if seen and seen[0] in ("started", "resumed"):
            time.sleep(READ_DELAY)  # a run that cannot train often ends within seconds
            try:
                seen = self.observe(target)
            except Problem:
                pass  # the earlier read already shows that the run began
        self.conclude(r, seen, lost)

    def conclude(self, r, seen, lost):
        outcome, observed = seen or (None, None)
        if observed:
            r["observed"] = observed
        if outcome == "later":
            raise Uncertain(
                f"{state_now(observed)} It began too long after the request, so this record "
                "cannot tell whether the request or someone else began it. The request was not "
                "sent again."
            )
        if outcome is None:
            raise Uncertain(
                "The reply was lost and Fizgig does not show the effect. The request was not "
                "sent again. Check get_training_status."
                if lost
                else "Fizgig accepted the request, but its effect does not show yet. Check "
                "get_training_status."
            )
        if outcome == "ended":
            raise Uncertain(
                f"The run ended by itself ({observed['result']}) around the request. If "
                "another run was active at that moment, the request may have acted on it. "
                "Check get_training_status."
            )
        began = outcome in ("started", "resumed")
        r.update(
            state="failed" if began and observed["result"] == "failed" else "complete",
            outcome=outcome,
            completed=1,
            detail=DONE[outcome] + (f" {state_now(observed)}" if began else ""),
        )
        if lost:
            r["note"] = "The reply was lost; the outcome comes from reads afterwards."

    def observe(self, target):
        """(outcome or None while nothing shows, the run as read)."""
        rows = self.api("runs")["runs"]
        run = checked_run(self.run_status())
        op = target["operation"]
        if op == START:
            row = next((r for r in rows if same_start(r, target)), None)
        else:
            row = next((r for r in rows if r.get("id") == target["id"]), None)
        if not row:
            return None, None
        result = safe_text(row.get("result"))
        live = slot_record(run, rows) is row and phase(run) in ("running", "between")
        observed = dict(run=self.run_handle(row), result=result, live=live)
        # A record can still say running, or unknown after a week, when nothing trains. And a
        # run can go on, or come back paused, between the two reads. Neither settles anything.
        unsettled = live != (result in ("running", "unknown", None))
        unsettled |= paused_slot(run, row) != (result == "paused")
        if op == START:
            began = row.get("started_at")
            outcome = "started" if in_window(began, target) else "later"
        elif op == RESUME_RUN:
            began = row.get("resumed_at")
            if began == target["resumed_at"]:
                return None, observed
            outcome = "resumed" if in_window(began, target) else "later"
        elif op == STOP:
            if result == "stopped":
                outcome = "stopped"
            else:
                outcome = None if live or result == "paused" else "ended"
        elif result == "paused":
            outcome = "paused"
        elif live:
            outcome = "pause_requested" if run["pause"] else None
        else:
            outcome = "ended"
        return None if unsettled else outcome, observed

    # -- submitting a settled plan again

    def reconcile(self, record):
        """An unfinished action after a lost reply, a restart or a wait: read, never send."""
        if record["plan"].get("operation") not in OPERATIONS or record["state"] not in (
            "unknown",
            "partial",
        ):
            return record
        lock = self.store.lock(record["plan"]["operation"])
        try:
            lock.acquire()
        except Timeout:
            return record  # its worker is still reading
        try:
            if "request" not in record:
                record.update(
                    state="failed",
                    detail=f"The action ended before its request. {NOTHING} Preview again.",
                )
            else:
                target = self.store.get("life", target_key(record))
                try:
                    seen = self.observe(target)
                    self.conclude(record, seen, record["request"] != "acknowledged")
                except Uncertain as e:
                    if "observed" not in record:
                        return record
                    record["detail"] = str(e)
                except Problem:
                    return record
            self.save(record)
            return record
        finally:
            lock.release()


def target_key(record):
    return record["experiment_id"].replace("exp-", "life-", 1)


def held_queue(run):
    queue = run.get("web_queue") or {}
    return bool(is_paused(run) and queue.get("items") and queue.get("held"))


def in_window(began, target):
    """Whether a run began soon enough after the request to be its effect. Fizgig records no
    sender, and both programs read the same computer's clock."""
    began = number(began)
    return began is not None and -1 <= began - target["sent_at"] <= CLAIM_WINDOW


def state_now(observed):
    if observed["live"]:
        return "It is training now: follow it with get_training_status."
    if observed["result"] == "paused":
        return "It is paused now."
    return f"It has since ended: {observed['result']}."


def same_start(row, target):
    """A record that appeared after the preview with exactly the settings that were sent."""
    return (
        row.get("id") not in target["known"]
        and row.get("family") == target["family"]
        and same_path(row.get("image_folder"), target["folder"])
        and digest(row.get("values")) == target["values"]
    )
