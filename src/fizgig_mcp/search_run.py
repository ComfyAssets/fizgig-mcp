"""Run an approved search: one step per call, one training at a time, nothing by itself.

A step reads what became of the trial in flight, checks the limits and then starts at most one
trial through lifecycle.py, so every rule of a start holds. There is no background loop: when no
client calls, nothing is scheduled.

Never twice: a trial is saved as starting, with a fresh token and then its plan, before the start
is submitted, all under one lock across processes. A trial goes back to pending only when its
start ended without a request. trial_gate() reads the search again when
a start is prepared and once more as the last thing before its request is recorded as sent: an
older token, a cancelled search, a withdrawn grant or a used-up budget ends the start there.
"""

import time
import uuid

from filelock import FileLock, Timeout

from .client import Problem, Uncertain, digest
from .jobs import check
from .lifecycle_facts import START, inputs_digest
from .recipe import effective
from .search_facts import (
    MAX_FAILURES,
    OUTPUT,
    SEED,
    SETTLE,
    SearchHandle,
    check_unused,
    hours_of,
    output_parent,
    over_budget,
    recipe_problems,
    trial_cost,
)
from .training_settings import SavedForm
from .training_status import number, safe_text

NEXT = {
    "pending": "Call continue_search to start the next trial.",
    "starting": "A trial is being started. Call continue_search again in a moment.",
    "waiting": "Fizgig accepted a trial but has not begun it. Call continue_search later.",
    "running": "A trial is training. Call continue_search when get_training_status shows that "
    "it ended.",
    "paused": "The trial is paused. Resume it with plan_training_resume or stop it with "
    "plan_training_stop.",
    "settling": "The trial has only just ended. Fizgig lists its last file after a few seconds, "
    "and may start a failed one again by itself. Call continue_search in about a minute.",
    "ended": "A trial ended. Call continue_search to check it and go on.",
    "unknown": "It is not known whether the trial's start reached Fizgig. It is never sent "
    "again. Check get_training_status, then call continue_search to read again, or "
    "cancel_search.",
    "over": "Test the finished trials and the baseline on the benchmark, then call get_search "
    "with those tests.",
    "nothing": "No trial finished, so there is nothing to compare with the baseline.",
}
ENDED = frozenset({"finished", "failed", "invalid"})
IN_FLIGHT = frozenset(NEXT) - {"pending", "over", "nothing"}
NOT_BEGUN = frozenset({"pending", "starting", "waiting"})  # no GPU time yet


class Changed(Problem):
    """The approval no longer covers what would run, so the search ends."""


class SearchRun:
    """Workbench mixin: approve, advance and cancel a search."""

    def continue_search(self, search: SearchHandle):
        """Advance an approved search by one step: check the trial that ended and, if every limit still holds, start the next one. Budgets, dataset, preferences, model files, Fizgig's version and the GPU are checked again. Starts at most one training per call, each trial at most once, and never repeats a start whose outcome is unknown. While a trial trains it only reads. Needs the grants search and train_start for a start."""
        return self.step(search)

    def cancel_search(self, search: SearchHandle):
        """Cancel a search: no further trial is started. This does not stop a trial that is already training or being started; to end it, use plan_training_stop with its run handle. A cancelled search cannot be continued, and its finished trials stay available in get_search."""
        record = self.store.get("srch", search)
        if record["state"] == "active":
            # A row of its own: a step that is under way saves the search and would undo it.
            self.store.put(cancel_key(search), dict(cancelled_at=time.time()))
        return self.search_view(record)

    def cancelled(self, search):
        return self.store.get("srchx", cancel_key(search), True) is not None

    def search_lock(self):
        return FileLock(self.store.root / "search.lock", timeout=0, thread_local=False)

    # -- approving

    def approve_search(self, plan_id, entry):
        """run_experiment for a search plan: keep the reviewed trials, then take the first step."""
        search = plan_id.replace("plan-", "srch-", 1)
        if record := self.store.get("srch", search, True):
            return self.search_view(record)
        self.check_grants()
        check(time.time() < entry["expires"], "Plan expired. Preview again.")
        draft = self.draft_search(entry["args"])
        check(
            draft.binding == entry["binding"],
            "Session, settings or files changed. Preview again.",
        )
        now, budget = time.time(), draft.plan["budget"]
        record = dict(
            draft.secret,
            search=search,
            state="active",
            approved_at=now,
            deadline=now + budget["wall_hours"] * 3600,
            plan=draft.plan,
            holdout=entry["args"]["holdout"],
            benchmark=entry["args"]["benchmark"],
        )
        try:
            with self.search_lock():
                if not self.store.get("srch", search, True):
                    self.store.put(search, record)
        except Timeout:
            return dict(state="busy", detail="Another search step is under way.")
        return self.step(search)

    def check_grants(self):
        missing = self.missing_grants()
        check(
            not missing,
            "Execution disabled. Locally enable this operation through FIZGIG_ENABLE: "
            f"{', '.join(missing)}.",
        )

    # -- one step

    def step(self, search):
        self.store.get("srch", search)
        try:
            with self.search_lock():
                record = self.store.get("srch", search)
                note = self.advance(record)
        except Timeout:
            return dict(state="busy", detail="Another search step is under way.")
        return self.search_view(record, note)

    def advance(self, record):
        """Settle the trial in flight and start the next one. Returns why nothing was started
        for now, or None."""
        rows = self.api("runs")["runs"]
        for trial in record["trials"]:
            if trial["state"] == "starting":
                self.settle_trial(record, trial, rows, time.time())
        self.store.put(record["search"], record)
        if record["state"] != "active":
            return None
        if self.cancelled(record["search"]):
            return self.end(record, "cancelled", "cancel_search was called.")
        if any(t["state"] == "starting" for t in record["trials"]):
            return None
        trial = next((t for t in record["trials"] if t["state"] == "pending"), None)
        if why := failure(record["trials"]):
            return self.end(record, "stopped", why)
        if not trial:
            return self.end(record, "complete", "Every listed trial has ended.")
        family, folder = record["family"], record["folder"]
        trial["cost"] = trial_cost(rows, family, folder, trial["values"])
        return self.launch_trial(record, trial)

    def end(self, record, state, reason):
        record.update(state=state, reason=reason)
        self.store.put(record["search"], record)

    def launch_trial(self, record, trial):
        """One start through its own plan. What cannot begin now leaves the trial pending."""
        search = record["search"]
        self.check_grants()
        trial.update(state="starting", start=uuid.uuid4().hex, plan_id=None)
        self.store.put(search, record)
        named = {k: trial[k] for k in ("trial", "start")}
        args = dict(
            operation=START,
            accept_warnings=trial["warnings"],
            trial=dict(search=search, **named),
        )
        note = None
        try:
            draft = self.draft_lifecycle(args)
            plan = self.register(args, draft.public(), draft.binding, list(draft.busy))
            trial["plan_id"] = plan["plan_id"]
            self.store.put(search, record)
            reply = self.run_experiment(plan["plan_id"])
            if reply["state"] == "busy":
                note = reply["detail"]
        except Changed as e:
            trial["state"] = "pending"
            state = "cancelled" if self.cancelled(search) else "stopped"
            return self.end(record, state, str(e))
        except Problem as e:
            note = f"Not started: {e}"
        start = self.start_record(trial)
        if unsent(start):
            put_back(trial, start and start.get("detail") or note)
        self.store.put(search, record)
        return note

    # -- the gate every start of a trial passes, up to the last moment before its request

    def trial_form(self, trial):
        """The approved form of a trial, or a refusal (start_form.startable_form)."""
        record, row = self.trial_gate(trial)
        if self.upstream()["observed"] != record["commit"]:
            raise Changed("Fizgig's version changed since the approval.")
        return SavedForm(record["family"], record["folder"], row["values"], "")

    def trial_gate(self, trial):
        """(search, trial) as saved now, if this start may still be sent. Local reads only, so
        nothing slow lies between the last call and the request."""
        search = trial["search"]
        record = self.store.get("srch", search)
        self.check_grants()
        row = next(t for t in record["trials"] if t["trial"] == trial["trial"])
        if (row["state"], row.get("start")) != ("starting", trial["start"]):
            raise Changed("This start of the trial was replaced or has ended.")
        if record["state"] != "active" or self.cancelled(search):
            raise Changed("The search was cancelled or has ended.")
        folder = row["values"][OUTPUT]
        if output_parent(folder) != row["parent"]:
            raise Changed("The output folder leads elsewhere since the approval.")
        check_unused(folder)
        if why := over(record, row):
            raise Changed(why)
        return record, row

    def check_trial(self, trial, inputs, files):
        """The launch and every training file must be the ones that were approved."""
        record = self.store.get("srch", trial["search"])
        row = next(t for t in record["trials"] if t["trial"] == trial["trial"])
        if files != record["files"]:
            raise Changed("The training files changed since the approval.")
        if digest(inputs) != row["inputs"]:
            raise Changed(
                "Fizgig would launch this trial differently now: a preference, a model file or "
                "a warning changed since the approval."
            )

    # -- reading a trial

    def start_record(self, trial):
        """The record of a trial's start as it is now, None when it was never submitted."""
        if not trial.get("plan_id"):
            return None
        key = trial["plan_id"].replace("plan-", "exp-", 1)
        if not self.store.get("exp", key, True):
            return None
        return self.get_experiment(key)  # also notices a worker that died

    def trial_status(self, trial, rows, now):
        """(status, history record or None, detail) of a trial. Reads only."""
        if trial["state"] != "starting":
            return trial["state"], None, trial.get("detail")
        start = self.start_record(trial)
        detail = start and start.get("detail")
        if unsent(start):
            return "pending", None, detail
        if start["state"] in ("submitted", "running"):
            last = trial.get("detail")
            return "starting", None, last and f"The last attempt did not start. {last}"
        if start["state"] in ("partial", "unknown"):
            waiting = start["state"] == "partial" and "observed" not in start
            return "waiting" if waiting else "unknown", None, detail
        if "observed" not in start:
            return "failed", None, detail
        run = self.store.get("run", start["observed"]["run"])
        row = next((r for r in rows if r.get("id") == run["id"]), None)
        if not row:  # rows may have been read before the run began
            rows = self.api("runs")["runs"]
            row = next((r for r in rows if r.get("id") == run["id"]), None)
        if not row:
            return "ended", None, "The trial's run is no longer in Fizgig's history."
        result = row.get("result")
        if result in (
            "running",
            "unknown",
            None,
        ):  # unknown: listed so after a week of training
            return "running", row, None
        if result == "paused":
            return "paused", row, None
        ended = number(row.get("ended_at")) or 0
        if now - ended < SETTLE.get(result, 0):
            return "settling", row, None
        return "ended", row, None

    def settle_trial(self, record, trial, rows, now):
        """Give a trial whose run ended its final state. An unknown start is read again."""
        start = self.start_record(trial)
        if start and start["state"] in ("unknown", "partial"):
            self.run_experiment(trial["plan_id"])  # a used plan only reads
        status, row, detail = self.trial_status(trial, rows, now)
        if row:
            trial.update(
                run=self.run_handle(row), hours=hours_of(row, now), detail=None
            )
        if status == "pending":
            put_back(trial, detail)
        elif status == "failed":  # Fizgig refused the request
            trial.update(state="failed", detail=detail, hours=0.0)
        elif status == "ended" and not row:
            trial.update(state="invalid", detail=detail)
        elif status == "ended" and row.get("result") == "finished":
            self.check_evidence(record, trial, row)
        elif status == "ended" and row.get("oom"):
            trial.update(state="invalid", detail=RECOVERED)
        elif status == "ended":
            outcome = safe_text(row.get("result")) or "unknown"
            trial.update(state="failed", detail=f"The run {outcome}.")

    def check_evidence(self, record, trial, row):
        """A finished trial counts only if it trained what was approved on the same files."""
        problems, unconfirmed, checkpoint = [], [], None
        if row.get("oom"):
            problems.append(RECOVERED)
        if digest(row.get("values")) != digest(trial["values"]):
            problems.append("Its recorded settings are not the approved ones.")
        try:
            files = inputs_digest(record["folder"], trial["values"], record["paths"])
            if files != record["files"]:
                problems.append("The training files changed since the approval.")
            checkpoint, meta = self.final_lora(trial["run"])
            wrong, unconfirmed = recipe_problems(
                trial["will_run"], trial["values"][SEED], effective(meta)
            )
            if wrong:
                problems.append(
                    f"Its LoRA file records other values for {', '.join(wrong)}."
                )
        except Uncertain:
            raise
        except Problem as e:
            problems.append(str(e))
        trial.update(
            state="invalid" if problems else "finished",
            detail=" ".join(problems) or None,
            checkpoint=checkpoint,
            unconfirmed=unconfirmed,
        )

    # -- showing

    def search_view(self, record, note=None):
        """The search as it is now. Reads only."""
        now = time.time()
        rows = self.api("runs")["runs"]
        plans = {t["trial"]: t for t in record["plan"]["trials"]}
        shown, current = [], None
        for t in record["trials"]:
            status, row, detail = self.trial_status(t, rows, now)
            if status in IN_FLIGHT:
                current = status
            hours = hours_of(row, now) if row else t.get("hours")
            planned = plans[t["trial"]]
            shown.append(
                dict(
                    trial=t["trial"],
                    role=planned["role"],
                    name=planned["name"],
                    changes=planned["changes"],
                    status=status,
                    detail=detail,
                    run=self.run_handle(row) if row else t.get("run"),
                    checkpoint=t.get("checkpoint"),
                    gpu_hours=None if hours is None else round(hours, 3),
                    unconfirmed=t.get("unconfirmed", []),
                )
            )
        state, reason = record["state"], record.get("reason")
        if state == "active" and self.cancelled(record["search"]):
            state, reason = "cancelled", "cancel_search was called."
        idle = "pending"
        if state != "active":
            candidates = [t["status"] for t in shown if t["trial"]]
            idle = "over" if "finished" in candidates else "nothing"
        spent = [t["gpu_hours"] for t in shown if t["status"] not in NOT_BEGUN]
        budget = record["plan"]["budget"]
        return dict(
            search=record["search"],
            state=state,
            reason=reason,
            trials=shown,
            budget=dict(
                budget,
                gpu_hours_used=None if None in spent else round(sum(spent), 3),
                wall_hours_used=round((now - record["approved_at"]) / 3600, 3),
                trainings_started=sum(t["run"] is not None for t in shown),
            ),
            **({"waiting_for": note} if note else {}),
            next=NEXT[current or idle],
        )


RECOVERED = (
    "Fizgig recovered this run from running out of memory by itself, possibly with lighter "
    "settings, and may be training it again now."
)


def unsent(start):
    """Whether a trial's start ended without a request, so the trial is not used up. The worker
    saves "request" before it sends anything; a worker still at work settles nothing."""
    return not start or (
        start["state"] in ("busy", "failed") and "request" not in start
    )


def put_back(trial, reason):
    """The trial can be tried again. Why this attempt sent nothing stays until it really starts."""
    trial.update(state="pending", detail=reason or trial.get("detail"))


def cancel_key(search):
    return search.replace("srch-", "srchx-", 1)


def used_hours(trials):
    """GPU hours of every trial that ended, None when one of them is not recorded. A trial that
    is only being started has used none."""
    hours = [t.get("hours") for t in trials if t["state"] in ENDED]
    return None if None in hours else sum(hours)


def over(record, trial):
    """Why the budget does not allow this trial now, or None."""
    used = used_hours(record["trials"])
    budget, deadline = record["plan"]["budget"], record["deadline"]
    return over_budget(budget, used, time.time(), deadline, trial["cost"])


def failure(trials):
    """Why the trials so far end the search, or None."""
    if bad := next((t for t in trials if t["state"] == "invalid"), None):
        return f"Trial {bad['trial']} is not valid evidence. {bad['detail']}"
    failed = [t["trial"] for t in trials if t["state"] == "failed"]
    if 0 in failed:
        return "The baseline failed, so nothing can be compared with it."
    if len(failed) >= MAX_FAILURES:
        return f"{len(failed)} trials failed."
    return None
