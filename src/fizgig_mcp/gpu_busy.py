"""One policy for everything that needs the GPU: what uses or holds it now, as plain reasons.

GpuBusy.gpu_use() names all of it: Fizgig's runs, queue, jobs and loaded models, and ComfyUI's
queue when ComfyUI is configured and running. An operation passes in `frees` the loaded models that Fizgig
itself unloads for it, or that it needs; a job that is running is never excused:

    SAM masks             captions.unload()                          CAPTION_MODEL
    recaption             uses the caption model                     CAPTION_MODEL
    Studio load, Profiler captions.unload(), Studio's own worker     STUDIO_FREES
    Studio render         uses the loaded Studio model               STUDIO_MODEL
    LoRA Royale           captions.unload(), takes Studio's worker   STUDIO_FREES
    ComfyUI renders       nothing                                    (none)

It only reads, and it blocks nothing by itself: callers decide. So work that gives the GPU back
(stopping or pausing a run) simply does not ask. A paused run is no reason here, because its
process has ended; dataset writes refuse it on their own (dataset_writes.py). CPU work (other
masks, scoring, weights profiles) does not ask either.

Between this check and the request that follows, another program can still take the GPU: neither
Fizgig nor ComfyUI can reserve it.

Upstream facts (Fizgig 56dfb585, web/): GET /api/run has running (the trainer process lives) and
state; a pause ends the process, so a paused run holds no GPU until someone resumes it. Studio's
worker keeps its base model on the GPU while GET /api/studio/status says "ready" (studio.py
holding_gpu). captions.unload() ends the caption worker even in the middle of a job.
GET /api/extract/status is tools.status("extract"): "running" while an extraction,
which uses CUDA when there is one. GET /api/helper/status answers only for a job id its lead
holds, so GET /api/helper/info is read instead: worker.state is the preview worker for another
computer (its model stays loaded until 15 idle minutes pass) and sharing lists the live
processes training a share of another computer's run.
"""

import os

from .client import Problem
from .comfy_client import NotRunning
from .training_status import NO_LOG, any_active

PAUSED_WARNING = "A paused run is waiting in Fizgig; resuming it while renders run would share the GPU."
COMFY_STOPPED = (
    "ComfyUI is not running at the configured address, so its queue was not checked."
)
PAUSED_RUN = "paused run"
AI_CAPTIONS = "ai captions"
STUDIO_LOADED = "studio model loaded"
COMFY_QUEUE = "comfyui queue"
COMFY_SILENT = "comfyui not answering"
HELPER_LOADED = frozenset({"loading", "ready", "rendering"})
ENDED = frozenset({"idle", "done", "failed", "stopped"})

# Loaded models an operation may find on the GPU, for `frees`.
CAPTION_MODEL = "caption model"
STUDIO_MODEL = "studio model"
STUDIO_FREES = frozenset({STUDIO_MODEL, CAPTION_MODEL})

COMFY_SETTINGS = ("FIZGIG_COMFY_URL", "FIZGIG_COMFY_PROFILES", "FIZGIG_COMFY_LORAS")
WAIT = "Wait for running work to finish."
ADVICE = {
    STUDIO_LOADED: "Unload the model in Fizgig's Studio.",
    AI_CAPTIONS: "Let the caption job finish, or unload its model on the Captions tab.",
    PAUSED_RUN: "Finish or stop the paused run in Fizgig.",
    COMFY_QUEUE: "Let ComfyUI finish its queue.",
    COMFY_SILENT: "Check ComfyUI and FIZGIG_COMFY_URL. Renders need it running; other work "
    "also goes ahead when it is closed.",
}


class Busy(Problem):
    """Something is in the way for now. If nothing was sent yet, the plan stays usable."""

    def __init__(self, message, reasons):
        super().__init__(message)
        self.reasons = list(reasons)


def busy_with(reasons):
    """The reasons and what to do about them, to end a sentence for a person."""
    tips = dict.fromkeys(ADVICE.get(r, WAIT) for r in reasons)
    return f"busy with {', '.join(reasons)}. {' '.join(tips)} Then try again."


def refuse(reasons):
    """Raise Busy unless reasons is empty."""
    if reasons:
        raise Busy(f"This step needs the GPU: {busy_with(reasons)}", reasons)


def with_warnings(plan, warnings):
    """The plan with its warnings, added after its digest: they never void it."""
    return dict(plan, warnings=warnings) if warnings else plan


def is_paused(run):
    return run.get("state") == "paused" and not run.get("running")


def run_reasons(run):
    """Why the training side needs the GPU. A paused run does not; an unknown state does."""
    reasons = []
    if run.get("running") or run.get("state") == "running":
        reasons.append("training")
    elif run.get("state") == "starting":
        reasons.append("training starting")
    elif any_active(run) and not is_paused(run):
        reasons.append("unknown training state")
    if (run.get("web_queue") or {}).get("items"):
        reasons.append("queued run")
    return reasons


def studio_reasons(api):
    """(Studio's status, active jobs of the Profiler, Royale, RefMod and Studio)."""
    q = api("studio/queue")
    reasons = [
        x
        for x in ("profile", "royale", "refmod")
        if api(x + "/status")["state"] not in ENDED
    ]
    s = api("studio/status")
    if q["job"] or q["left"] or q["waiting"]:
        reasons.append("studio queue")
    if s["state"] not in ("ready", "idle") or any(
        s[k]
        for k in (
            "pending",
            "rendering",
            "worker_busy",
            "nolora_busy",
            "page_waiting",
            "frank_saving",
        )
    ):
        reasons.append("studio")
    return s, reasons


def job_reasons(api, frees=frozenset()):
    """(Studio's status, Fizgig's GPU work and loaded models other than training)."""
    others = []
    if api("prep/status", since=NO_LOG).get("state") == "running":
        others.append("image prep")  # SAM masks run here too
    if api("look/status").get("state") == "running":
        others.append("look filter")
    captions = api("captions/status").get("state")
    if captions != "idle" and not (captions == "loaded" and CAPTION_MODEL in frees):
        others.append(AI_CAPTIONS)  # "loaded" keeps the caption model on the GPU
    if api("extract/status").get("state") == "running":
        others.append("lora extraction")
    helper = api("helper/info")
    if (helper.get("worker") or {}).get("state") in HELPER_LOADED:
        others.append("helper previews")
    if helper.get("sharing"):
        others.append("helper training share")
    studio, reasons = studio_reasons(api)  # last: callers compare this status too
    if studio["state"] == "ready" and STUDIO_MODEL not in frees:
        reasons.append(STUDIO_LOADED)
    return studio, reasons + others


def comfy_configured():
    """Whether this MCP was told about a ComfyUI. FIZGIG_COMFY_URL has a default, so an
    unset one alone says nothing."""
    return any(os.getenv(x, "").strip() not in ("", "[]") for x in COMFY_SETTINGS)


class GpuBusy:
    """Workbench mixin: the one place that says whether the GPU is free."""

    def gpu_use(self, frees=frozenset(), run=None, needs_comfy=False):
        """(Studio's status, every reason the GPU is needed or held now, warnings).
        needs_comfy: a ComfyUI that is not running is in the way too."""
        runs = run_reasons(run or self.run_status())
        studio, jobs = job_reasons(self.api, frees)
        comfy, warnings = self.comfy_use(needs_comfy)
        return studio, runs + jobs + comfy, warnings

    def studio_use(self):
        """gpu_use for what loads Studio's worker or replaces it: Studio, Profiler, Royale."""
        return self.gpu_use(STUDIO_FREES)

    def comfy_use(self, needed=False):
        """(reasons, warnings) about ComfyUI's queue. A closed port means no ComfyUI, so
        nothing of it uses the GPU. Any other unclear answer is never taken for idle."""
        if not comfy_configured():
            return [], []
        try:
            return ([COMFY_QUEUE] if self.comfy.queue() else []), []
        except Problem as e:
            if isinstance(e, NotRunning) and not needed:
                return [], [COMFY_STOPPED]
            return [COMFY_SILENT], []
