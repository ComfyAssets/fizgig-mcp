import logging
import os
import re
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated, Literal

from filelock import Timeout
from pydantic import Field

from . import adaptive
from .analysis import ProfileTools
from .catalog import Catalog, Handle, report_path, sha, sidecar
from .client import Problem, Uncertain, digest
from .comfy_client import NotRunning
from .comfy_loras import ComfyLoras
from .comfy_render import ComfyRender
from .dataset_captions import DatasetCaptions
from .dataset_inspect import DatasetInspect
from .dataset_prep import DatasetPrep
from .dataset_recaption import DatasetRecaption
from .dataset_remove import DatasetRemove
from .dataset_screen import DatasetScreen
from .dataset_writes import OPERATIONS as DATASET_OPERATIONS
from .dataset_writes import DatasetWrites
from .datasets import Datasets
from .evaluation import Evaluation
from .face_scoring import FaceScoring
from .gpu_busy import (
    COMFY_SILENT,
    ENDED,
    STUDIO_FREES,
    STUDIO_MODEL,
    Busy,
    GpuBusy,
    busy_with,
    refuse,
    with_warnings,
)
from .grants import enabled, grant
from .history import History
from .jobs import Dimension, Prompt, Seed, check, poll
from .lifecycle import Lifecycle
from .lifecycle_facts import OPERATIONS as LIFECYCLE_OPERATIONS
from .lifecycle_facts import RELEASES
from .mask_info import MaskInfo
from .new_training import NewTraining
from .recommend import Recommendations
from .replay import Replay, SetupName
from .review_candidates import DatasetReview
from .royale import Royale
from .run_compare import RunCompare
from .search_facts import SEARCH
from .search_plan import SearchPlan
from .search_results import SearchResults
from .search_run import SearchRun
from .setup import setup_body
from .stopping_advice import StoppingAdvice
from .studio import capture, identity, png
from .studio_compare import StudioCompare, required_blocks
from .training_settings import TrainingSettings
from .training_status import TrainingStatus
from .trigger_results import TriggerResults
from .trigger_test import TriggerTest
from .trigger_tokens import TriggerTokens

RELEASE_WAIT = 2  # seconds
Strength = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]


def summary(status):
    result = status.get("result") or {}
    # Preserve numeric render counts and labels containing slashes without echoing paths.
    lines = [
        line[:500]
        for line in (result.get("lines") or [])[:100]
        if isinstance(line, str) and not re.search(r"(?:^|\s)(?:/\S|[A-Za-z]:\\)", line)
    ]
    match = re.search(
        r"Rank: (\d+) .*?95% .*?rank (\d+), 99% in rank (\d+)", " ".join(lines)
    )
    return dict(
        state=status["state"],
        progress=status.get("progress"),
        lines=lines,
        rank=dict(zip(("stored", "p95", "p99"), map(int, match.groups()), strict=True))
        if match
        else None,
        report_name=Path(result.get("report") or "").name,
    )


class Workbench(
    ProfileTools,
    Recommendations,
    Evaluation,
    Royale,
    Replay,
    SearchPlan,
    SearchRun,
    SearchResults,
    Lifecycle,
    NewTraining,
    TrainingSettings,
    TriggerTest,
    TriggerResults,
    StudioCompare,
    History,
    TrainingStatus,
    DatasetReview,
    StoppingAdvice,
    FaceScoring,
    RunCompare,
    TriggerTokens,
    MaskInfo,
    ComfyRender,
    ComfyLoras,
    DatasetInspect,
    DatasetPrep,
    DatasetScreen,
    DatasetCaptions,
    DatasetRemove,
    DatasetRecaption,
    DatasetWrites,
    Datasets,
    GpuBusy,
    Catalog,
):
    def __init__(self, client, store):
        super().__init__(client, store)
        self.enabled = enabled()
        self.submit_lock = threading.Lock()

    def profile_lora(
        self,
        checkpoint: Handle,
        mode: Literal["weights", "quick", "thorough"] = "weights",
        prompt: Prompt | None = None,
        class_prompt: Prompt | None = None,
        references: Annotated[list[Handle], Field(max_length=3)] | None = None,
        size: Literal[512, 768, 1024] = 768,
    ):
        """Preview a new profile report. Measured modes require a prompt and optionally three approved photos. Existing reports are protected."""
        refs = references or []
        check(
            len(set(refs)) == len(refs) and len(refs) in (0, 3),
            "Use zero or three different references.",
        )
        if mode == "weights":
            check(
                not (prompt or class_prompt or refs),
                "Weights mode uses no prompts or photos.",
            )
        else:
            check(prompt, "Measured profiling requires a prompt.")
            if not refs:
                gallery = list(self.gallery(checkpoint))
                if len(gallery) == 3:
                    refs = gallery
        return self.preview(
            dict(
                checkpoint=checkpoint,
                operation=mode,
                prompt=prompt or "",
                class_prompt=class_prompt or "",
                references=refs,
                size=size,
            )
        )

    def scoring_refs(self, checkpoint, reference, use_gallery):
        if use_gallery is None and reference is None:
            gallery = list(self.gallery(checkpoint))
            return gallery if len(gallery) == 3 else []
        if not use_gallery:
            return [reference] if reference else []
        check(not reference, "Choose one reference or use_gallery.")
        refs = list(self.gallery(checkpoint))
        check(
            len(refs) == 3,
            "Three valid Fizgig selections required. Check the sample gallery or supply one reference.",
        )
        return refs

    def compare_blocks(
        self,
        checkpoint: Handle,
        prompts: Annotated[list[Prompt], Field(min_length=1, max_length=4)],
        seeds: Annotated[list[Seed], Field(min_length=1, max_length=4)],
        overrides: Annotated[dict[str, Strength], Field(min_length=1, max_length=256)],
        width: Dimension = 768,
        height: Dimension = 768,
        reference: Handle | None = None,
        use_gallery: bool | None = None,
    ):
        """Preview up to four matched still-image pairs. Supply exact primary block IDs and absolute strengths. Defaults to the three training photos when available."""
        check(
            len(prompts) * len(seeds) <= 4
            and len(set(prompts)) == len(prompts)
            and len(set(seeds)) == len(seeds),
            "Use at most four unique prompt/seed combinations.",
        )
        check(any(v != 1 for v in overrides.values()), "Change at least one strength.")
        return self.preview(
            dict(
                checkpoint=checkpoint,
                operation="studio",
                cases=[dict(prompt=p, seed=s) for s in seeds for p in prompts],
                overrides=overrides,
                width=width,
                height=height,
                references=self.scoring_refs(checkpoint, reference, use_gallery),
            )
        )

    def sweep_blocks(
        self,
        checkpoint: Handle,
        trigger_prompt: Prompt,
        class_prompt: Prompt,
        seeds: Annotated[list[Seed], Field(min_length=1, max_length=2)],
        variants: Annotated[
            list[Annotated[dict[str, Strength], Field(min_length=1, max_length=256)]],
            Field(min_length=1, max_length=5),
        ],
        width: Dimension = 768,
        height: Dimension = 768,
        reference: Handle | None = None,
        use_gallery: bool | None = None,
    ):
        """Preview 1–5 sparse block variants across paired prompts and 1–2 seeds. Up to 20 pairs. Ranking requires the three training photos, selected automatically when available."""
        check(
            trigger_prompt.strip().casefold() != class_prompt.strip().casefold(),
            "Use distinct prompts.",
        )
        check(len(set(seeds)) == len(seeds), "Use unique seeds.")
        check(
            all(v != 1 for row in variants for v in row.values()),
            "Use distinct changes and omit unchanged blocks at 1.0.",
        )
        # + 0.0 folds -0.0 into 0.0 so a signed zero is not a distinct variant.
        changes = [{k: float(v) + 0.0 for k, v in row.items()} for row in variants]
        check(
            all(changes) and len(set(map(digest, changes))) == len(changes),
            "Every variant must be distinct from baseline and other variants.",
        )
        labels = dict(zip("ABCDE"[: len(changes)], changes, strict=True))
        cases = [
            dict(role=role, prompt=prompt, seed=seed, variant=label)
            for seed in seeds
            for role, prompt in (("trigger", trigger_prompt), ("class", class_prompt))
            for label in labels
        ]
        return self.preview(
            dict(
                operation="sweep",
                checkpoint=checkpoint,
                trigger_prompt=trigger_prompt,
                class_prompt=class_prompt,
                seeds=seeds,
                variants=labels,
                cases=cases,
                width=width,
                height=height,
                references=self.scoring_refs(checkpoint, reference, use_gallery),
            )
        )

    def save_studio_setup(
        self,
        pair: Handle,
        name: SetupName,
    ):
        """Preview saving one verified tweaked pair as a new Fizgig setup. Requires separate setup permission via run_experiment. Never overwrites."""
        check(name == name.strip(), "Remove trailing spaces.")
        data = self.store.get("pair", pair)
        return self.preview(
            dict(
                operation="setup",
                pair=pair,
                name=name,
                checkpoint=data["settings"]["checkpoint"],
                references=[],
            )
        )

    def setup_plan(self, args, path):
        data = self.store.get("pair", args["pair"])
        record = self.get_experiment(data["experiment_id"])
        p = record["plan"]
        check(
            p["operation"] in ("studio", "sweep"),
            "Save setups from a comparison pair only.",
        )
        check(
            any(x["pair"] == args["pair"] for x in record["pairs"]),
            "No verified source pair.",
        )
        check(sha(path) == p["source_sha256"], "Checkpoint changed.")
        ids = [b["id"] for g in self.layout(p["family"])["groups"] for b in g["blocks"]]
        check(ids == p["block_ids"], "Studio layout changed.")
        name = args["name"]
        check(
            all(
                x["name"].casefold() != name.casefold()
                for x in self.api("studio/setups")["setups"]
            ),
            "Setup name already exists.",
        )
        changes = data["settings"]["overrides"]
        body = setup_body(name, path, p, data["case"], changes)
        plan = dict(
            **args,
            case=data["case"],
            family=p["family"],
            overrides=changes,
            source_sha256=p["source_sha256"],
            width=p["width"],
            height=p["height"],
            gpu=False,
            effects=[
                "Writes one new Fizgig setup with the primary path, prompt, seed and block controls. Opening it in Studio may render. Model preferences remain external."
            ],
        )
        return plan, body

    def prepare(self, args):
        if args["operation"] == "royale":
            return self.prepare_royale(args)
        if args["operation"] == "training_settings":
            return self.prepare_settings(args)
        if args["operation"] in LIFECYCLE_OPERATIONS:
            return self.prepare_lifecycle(args)
        if args["operation"] == "trigger_test":
            return self.prepare_trigger(args)
        if args["operation"] in DATASET_OPERATIONS:
            return self.prepare_dataset(args)
        if args["operation"] == "full_quality":
            return self.prepare_full_quality(args)
        if args["operation"] == "comfy_loras":
            return self.prepare_comfy_loras(args)
        key = args["checkpoint"]
        path = self.resolve(key)
        self.resolve_refs(args)
        if args["operation"] == "setup":
            plan, body = self.setup_plan(args, path)
            binding = digest([self.client.session, body])
            return plan, binding, [], binding
        prefs = self.api("prefs")
        file_sha = sha(path)
        info = self.lora_facts(key, prefs=prefs, digest_hex=file_sha)[0]
        family = info["family"]
        layout = info["layout"]
        op = args["operation"]
        gpu = op != "weights"
        result = dict(
            **args,
            family=family,
            gpu=gpu,
            source_sha256=file_sha,
            images_sent=False,
            base="Fizgig preferences",
            sampler="upstream default",
            effects=[],
        )
        if gpu:
            refs = args["references"]
            result["training_references"] = len(refs) == 3 and all(
                self.store.get("ref", ref).get("checkpoint") == key for ref in refs
            )
            if result["training_references"]:
                result["training_baseline"] = self.training_baseline(key)
            else:
                result["effects"].append(
                    "No verified training reference set. Diagnostic only. Identity ranking disabled."
                )
            result["effects"].append(
                "Can unload Studio and captions and replace the shared display."
            )
        if op == "replay":
            result.update(self.replay_plan(args, path, info))
            self.store.space(2 * result["width"] * result["height"] * 4)
            result.update(
                block_ids=[b["id"] for g in layout["groups"] for b in g["blocks"]],
                renders=2,
                baseline=f"Every block slider at 1.0, LoRA at the setup's primary scale {result['primary_scale']:g}, donor off",
                variant="The setup's block sliders, relative to the primary scale",
                fast=result["controls"]["fast"],
                turbo=result["controls"]["turbo"],
                settings={
                    k: v for k, v in layout.items() if k not in ("groups", "sizes")
                },
            )
            result["effects"].append(
                "Loads Studio with the setup's LoRA and preview settings, renders both panes once and saves both PNGs locally."
            )
            if prefs["studio_autosave"].get(family):
                result["effects"].append(
                    "Fizgig Save every render is enabled and writes additional files."
                )
        elif op in ("studio", "sweep"):
            check(
                info["can_compare"],
                "Studio comparisons require a supported still-image LoRA.",
            )
            ids = [b["id"] for g in layout["groups"] for b in g["blocks"]]
            check(
                required_blocks(args) <= set(ids),
                "Unknown block ID. Check inspect_lora.",
            )
            check(
                all(str(args[k]) in layout["sizes"] for k in ("width", "height")),
                "Unsupported Studio dimensions.",
            )
            n = len(args["cases"])
            self.store.space(n * 2 * args["width"] * args["height"] * 4)
            result.update(
                block_ids=ids,
                renders=2 * n,
                baseline="Original LoRA at 1.0",
                variant="Unspecified blocks at 1.0, donor off",
                fast=True,
                turbo=False,
                settings={
                    k: v for k, v in layout.items() if k not in ("groups", "sizes")
                },
            )
            result["effects"].append(
                "Loads Studio and saves both PNGs locally per case. Previews require a separate request."
            )
            if args["references"]:
                result["effects"].append(
                    f"Score each pair locally against {len(args['references'])} photo(s). Missing comparisons withhold the mean."
                )
            if op == "sweep" and not args["references"]:
                result["effects"].append(
                    "Visual and artifact review only. No reference for likeness ranking."
                )
            if prefs["studio_autosave"].get(family):
                result["effects"].append(
                    "Fizgig Save every render is enabled and writes additional files."
                )
        else:
            check(info["can_profile"], "Unsupported Profiler family.")
            report = report_path(self.api, path, family, prefs=prefs)
            collision = any(
                os.path.lexists(p) for p in (report, report.with_suffix(".json"))
            )
            result.update(
                report_name=report.name,
                destination_id=digest(str(report)),
                collision=collision,
                seeds=[] if not gpu else [1234, 5678] if op == "thorough" else [1234],
                renders="Fizgig determines the number of block tests at load"
                if gpu
                else 0,
            )
            result["effects"].append(
                "Writes HTML and JSON in Fizgig profiles. Existing destinations block execution."
            )
        if gpu:
            result["has_layout"] = layout is not None
            result["render_settings"] = digest([layout, prefs["models"]])
            result["model_choices"] = self.model_choices(
                family, prefs, layout={} if layout is None else None
            )
        if "adaptive" in result:
            adaptive.validate_preview(self, result)
        return self.bound(result, layout, prefs)

    def bound(self, result, layout, prefs):
        """The plan with a digest of everything that must not change before launch."""
        if result["gpu"]:
            s, busy, warnings = self.studio_use()
            studio = [identity(s), s["shown"]]
        else:  # a weights profile: Studio and the GPU do not matter
            studio, busy, warnings = [], self.profiler_use(), []
        binding = digest(
            [
                self.client.session,
                layout,
                prefs["models"],
                prefs["abs"],
                *studio,
                result,
            ]
        )
        guard = digest([self.client.session, *studio])
        return with_warnings(result, warnings), binding, busy, guard

    def profiler_use(self):
        """All that a weights profile waits for: Fizgig runs one Profiler job at a time, and
        reads the weights on the CPU."""
        return [] if self.api("profile/status")["state"] in ENDED else ["profile"]

    def preview(self, args):
        plan, binding, busy, guard = self.prepare(args)
        return self.register(args, plan, binding, busy)

    def register(self, args, plan, binding, busy):
        key = "plan-" + uuid.uuid4().hex
        expires = int(time.time()) + 900
        self.store.put(key, dict(args=args, binding=binding, expires=expires))
        return dict(
            **plan,
            plan_id=key,
            expires_unix=expires,
            busy=busy,
            enabled=grant(args["operation"]) in self.enabled,
            **self.upstream_warning(),
        )

    def run_experiment(self, plan_id: Handle):
        """Execute one reviewed plan under local FIZGIG_ENABLE policy. May save a setup, write profiles, replace Studio, save the training form, start, pause, resume or stop a training run (only from a plan made for exactly that), start a bounded hyperparameter search with its first training or, for ComfyUI plans, render there or copy LoRAs into it. Poll get_experiment. Never sends a request twice: for a training action that ended unknown or partial, running the same plan_id again only reads what became of it. A busy reply or a busy record means nothing was sent: run the same plan_id again once the named work has ended."""
        exp = plan_id.replace("plan-", "exp-", 1)
        entry = self.store.get("plan", plan_id)
        args = entry["args"]
        if args["operation"] == SEARCH:  # its trials come back here, one start each
            return self.approve_search(plan_id, entry)
        # Pause and stop give the GPU back: they never wait for another plan's checks.
        release = args["operation"] in RELEASES
        with nullcontext() if release else self.submit_lock:
            if record := self.submitted(exp):
                return self.reconcile(record)
            check(
                grant(args["operation"]) in self.enabled,
                "Execution disabled. Locally enable this operation through FIZGIG_ENABLE: "
                f"{grant(args['operation'])}.",
            )
            lock = self.store.lock(args["operation"])
            try:
                # A pause or stop outwaits a recovery check, which holds its lock for a moment.
                lock.acquire(timeout=RELEASE_WAIT if release else 0)
            except Timeout:
                return self.submitted(exp) or {
                    "state": "busy",
                    "detail": "Another MCP experiment owns this instance.",
                }
            started = False
            try:
                if record := self.submitted(exp):
                    return record
                check(time.time() < entry["expires"], "Plan expired. Preview again.")
                try:
                    plan, binding, busy, guard = self.prepare(args)
                except Busy as e:
                    return dict(state="busy", busy=e.reasons, detail=str(e))
                except NotRunning:
                    if args["operation"] != "full_quality":
                        raise
                    busy = [COMFY_SILENT]
                if busy:
                    detail = f"Not started: {busy_with(busy)}"
                    return dict(state="busy", busy=busy, detail=detail)
                check(
                    not plan.get("collision"),
                    "Profile already exists. Inspect it or move it in Fizgig first.",
                )
                check(
                    binding == entry["binding"],
                    "Session, settings or files changed. Preview again.",
                )
                record = dict(
                    experiment_id=exp,
                    state="submitted",
                    plan=plan,
                    completed=0,
                    total=len(plan.get("cases", [1])),
                    pairs=[],
                )
                if "adaptive" in plan:
                    decision = adaptive.last_decision(
                        self.store, plan["adaptive"]["parent"]
                    )
                    check(
                        decision
                        and decision.get("action") == "preview"
                        and decision.get("plan_id") == plan_id,
                        "Adaptive preview superseded. Review the latest decision.",
                    )
                    record["development_decision"] = decision["decision_id"]
                self.store.put(exp, record)
                threading.Thread(
                    target=self.work, args=(record, lock, guard), daemon=True
                ).start()
                started = True
                return dict(experiment_id=exp, state="submitted")
            finally:
                if not started:
                    lock.release()

    def submitted(self, exp):
        """The plan's record, None while the plan is unused: a run that found the GPU busy
        before it sent anything leaves a busy record, and the plan may be run again."""
        record = self.store.get("exp", exp, True)
        return record if record and record["state"] != "busy" else None

    def get_experiment(self, experiment_id: Handle, include_text: bool = False):
        """Read saved progress, planned inputs, verified pair handles and failures. include_text adds the captions before and after a finished recaption experiment, for review."""
        record = self.store.get("exp", experiment_id)
        if record.get("state") in ("submitted", "running"):
            # Its worker may have died after this server started (a dropped remote session).
            self.store.recover()
            record = self.store.get("exp", experiment_id)
        if include_text:
            record["texts"] = self.recaption_texts(experiment_id)
        return record

    def get_profile(
        self, experiment_id: Handle | None = None, checkpoint: Handle | None = None
    ):
        """Read a saved experiment, a checkpoint's hash-verified report with block groups, or unverified current status."""
        check(not (checkpoint and experiment_id), "Choose checkpoint or experiment_id.")
        if checkpoint:
            info = self.lora_facts(checkpoint)[0]
            check(
                info["existing_profile"],
                info.get("warning", "No matching profile found."),
            )
            return dict(
                checkpoint=checkpoint,
                family=info["family"],
                profile=info["existing_profile"],
                provenance="SHA-256 matched",
            )
        if experiment_id:
            r = self.get_experiment(experiment_id)
            check(
                r["plan"]["operation"] in ("quick", "thorough", "weights"),
                "Choose a profile experiment.",
            )
            return r
        return dict(
            **summary(self.api("profile/status")),
            provenance="Current Fizgig status, unverified",
        )

    def get_comparison(self, pair: Handle | None = None, previews: bool = False):
        """Read a saved pair or the unverified current display. Request previews explicitly to share baseline and tweaked images."""
        if pair:
            data = self.store.get("pair", pair)
            images = (
                [self.store.read_image(h) for h in data["sha256"]] if previews else []
            )
        else:
            data, images = capture(self.client, self.api("studio/status"), previews)
            data["provenance"] = "Current display only. Settings and source unknown."
        return data, [png(x, preview=True) for x in images]

    def save(self, r):
        self.store.put(r["experiment_id"], r)

    def work(self, r, lock, guard):
        writes = self.client.writes
        try:
            r["state"] = "running"
            self.save(r)
            p = r["plan"]
            if p["operation"] in DATASET_OPERATIONS:  # sets its own final state
                self.dataset_work(r, guard)
                return
            if p["operation"] == "full_quality":  # sets its own final state
                self.full_quality_work(r, guard)
                return
            if p["operation"] == "comfy_loras":  # sets its own final state
                self.comfy_loras_work(r, guard)
                return
            if p["operation"] in LIFECYCLE_OPERATIONS:  # sets its own final state
                self.lifecycle_work(r, guard)
                return
            if p["operation"] == "training_settings":  # no checkpoint to resolve
                self.write_settings(r, guard)
                r["state"] = "complete"
                return
            path = self.resolve(p["checkpoint"])
            refs = self.resolve_refs(p)
            token = self.client.session
            if p["operation"] == "setup":
                args = {
                    k: p[k]
                    for k in ("operation", "pair", "name", "checkpoint", "references")
                }
                _, body = self.setup_plan(args, path)
                check(
                    digest([self.client.session, body]) == guard,
                    "Setup inputs changed.",
                )
                reply = self.api("studio/setup_save", body)
                if (
                    reply.get("name") != p["name"]
                    or self.api("studio/setup", name=p["name"]) != body["data"]
                ):
                    raise Uncertain("Setup save could not be verified. Check Studio.")
                r.update(completed=1, setup_name=p["name"])
            elif p["operation"] == "royale":
                self.run_royale(r, refs, token, guard)
            elif p["operation"] in ("studio", "sweep", "trigger_test"):
                self.compare(r, path, refs, token, guard)
            elif p["operation"] == "replay":
                self.replay(r, path, refs, token, guard)
            else:
                self.profile(r, path, refs, token, guard)
            check(
                sha(self.resolve(p["checkpoint"])) == p["source_sha256"],
                "Source changed during experiment.",
            )
            r["state"] = "complete"
        except Exception as e:
            if isinstance(e, Busy) and self.client.writes == writes:
                r.update(state="busy", busy=e.reasons, detail=str(e))
                return
            if not isinstance(e, Problem):
                logging.getLogger(__name__).error(
                    "Experiment worker failed (%s)", type(e).__name__
                )
            r["state"] = (
                "partial"
                if r["pairs"] or r.get("batches")
                else "failed"
                if isinstance(e, Problem) and not isinstance(e, Uncertain)
                else "unknown"
            )
            r["detail"] = (
                str(e)
                if isinstance(e, Problem)
                else "Unexpected response or local error. Check Fizgig before retrying."
            )
        finally:
            try:
                self.save(r)
            finally:
                lock.release()

    def idle(self, token, guard=None, gpu=True, frees=STUDIO_FREES):
        """Studio's status once nothing is in the way (None for a CPU-only profile)."""
        s, busy = self.gpu_use(frees)[:2] if gpu else (None, self.profiler_use())
        check(token == self.client.session, "Fizgig restarted.")
        if not gpu:
            if busy:
                raise Busy(f"Not started: {busy_with(busy)}", busy)
            return None
        refuse(busy)
        if guard:
            check(
                guard == digest([token, identity(s), s["shown"]]),
                "Studio changed before launch.",
            )
        return s

    def profile(self, r, path, refs, token, guard):
        p = r["plan"]
        self.idle(token, guard, p["gpu"])
        prefs = self.check_load_settings(p, token) if p["gpu"] else self.api("prefs")
        report = report_path(self.api, path, p["family"], prefs=prefs)
        check(
            self.client.session == token, "Session changed before profile submission."
        )
        check(
            digest(str(report)) == p["destination_id"]
            and not any(
                os.path.lexists(x) for x in (report, report.with_suffix(".json"))
            ),
            "Profile destination changed or occupied.",
        )
        self.api(
            "profile/run",
            dict(
                lora=str(path),
                mode=p["operation"],
                baselines=refs,
                **{k: p[k] for k in ("family", "size", "prompt", "class_prompt")},
            ),
        )
        for _ in poll():
            status = self.api("profile/status")
            if self.client.session != token:
                raise Uncertain("Fizgig restarted during profiling.")
            if status["state"] == "running":
                r["progress"] = status.get("progress")
                self.save(r)
                continue
            check(
                status["state"] not in ("failed", "stopped"),
                "Profiler failed or stopped. See Fizgig.",
            )
            result = status.get("result") or {}
            if (
                status["state"] != "done"
                or result.get("report") != str(report)
                or result.get("sidecar") != str(report.with_suffix(".json"))
            ):
                raise Uncertain("Cannot identify completed report.")
            evidence = sidecar(report, path, p["family"])
            if not evidence or evidence["profile_kind"] != (
                "rendered" if p["gpu"] else "weights"
            ):
                raise Uncertain("Cannot verify profile mode.")
            r.update(
                profile=dict(**summary(status), **evidence),
                completed=1,
                progress=status.get("progress"),
            )
            return

    def studio_load(self, p, path, token, guard, body):
        """Load one primary LoRA exclusively and wait until Studio reports it ready."""
        self.idle(token, guard)
        # Last check before the load: only the layout and prefs reads remain between them.
        # Fizgig has no conditional load, so a change in that moment goes undetected.
        self.check_load_settings(p, token)
        adaptive.check_window(p)
        load = self.api("studio/load", body)
        for _ in poll():
            s = self.api("studio/status")
            if s["load_id"] != load["load_id"] or token != self.client.session:
                raise Uncertain("Studio load replaced.")
            if s["state"] != "loading":
                break
        check(
            s["state"] == "ready"
            and s["family"] == p["family"]
            and s["primary"] == str(path)
            and not s["donor"]
            and not s["frankenstein"],
            "Studio did not load the expected LoRA.",
        )
        return s

    def studio_render(
        self, p, body, refs, token, expected, previous, distinct=True, remaining=None
    ):
        """Render one exclusive generation on the loaded LoRA and capture both panes."""
        self.resolve(p["checkpoint"])
        self.resolve_refs(p)
        # Only a load unloads the caption model, a render does not.
        s = self.idle(token, frees={STUDIO_MODEL})
        check(
            identity(s) == expected and s["shown"] == previous,
            "Studio changed between cases.",
        )
        if "adaptive" in p:
            self.check_load_settings(p, token)
            adaptive.check_window(p, remaining)
        reply = self.api("studio/render", body)
        gen = reply.get("gen")
        if (
            type(gen) is not int
            or gen <= previous
            or reply.get("queued")
            or reply.get("reload")
        ):
            raise Uncertain("No exclusive Studio generation. Check the shared queue.")
        for _ in poll():
            s = self.api("studio/status")
            if token != self.client.session or identity(s) != expected or s["pending"]:
                raise Uncertain("Studio changed during render.")
            if not s["rendering"] and not s["nolora_busy"]:
                break
        check(not s["error"], "Studio render failed.")
        if s["shown"] != gen or (distinct and s["same"]):
            raise Uncertain("Wrong generation or no distinct variant.")
        data, pictures = capture(self.client, s, True, refs, (p["width"], p["height"]))
        self.resolve(p["checkpoint"])
        self.resolve_refs(p)
        return gen, data, pictures
