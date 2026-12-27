"""plan_full_quality_test: render a LoRA through a ComfyUI profile and keep verified pictures.

Fizgig's previews use a Turbo LoRA and mislead. A plan names a
profile, LoRAs, prompts and seeds; run_experiment executes it once under the comfy grant.
Renders are queued one at a time, each under a prompt id chosen here, so an interruption leaves
at most one job in ComfyUI and nothing ever has to be cancelled. Before each one Fizgig must be
idle (gpu_busy.py; a paused run only warns) and ComfyUI's queue empty.
A lost POST /prompt is never sent again.

The LoRA names, the profile's graph and the ComfyUI file names stay in the local store under a
cfp- key; replies carry L and P labels, base names, ids and hashes.
"""

import logging
import re
import time
import uuid
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Annotated

from PIL import UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .catalog import Handle, configured_paths, sha, stamp
from .client import Problem, Uncertain, digest
from .comfy_client import ComfyClient
from .comfy_commit import comfyui_commit
from .comfy_profiles import (
    ProfileName,
    build,
    check_graph,
    fill_problem,
    load_profiles,
    offered,
)
from .gpu_busy import PAUSED_WARNING, Busy, busy_with, is_paused
from .jobs import Dimension, Prompt, Seed, check, poll
from .render_scoring import ROLE_PATTERN, ROLES, role_problem
from .studio import png

MAX_RENDERS = 64
MAX_PROMPTS, MAX_SEEDS = 16, 8
MAX_PREVIEWS = 4
MAX_WORD_READS = 20
MAX_WORDS = 50
MAX_WORD_LENGTH = 200
MAX_READ_FAILURES = 3  # consecutive lost status reads; reads are safe to repeat
MAX_FAILED_IN_A_ROW = 2  # the cause is then likely the profile, not one LoRA
BYTES_PER_PIXEL = 3
OPERATION = "full_quality"

LoraName = Annotated[str, Field(min_length=1, max_length=400)]
Strength = Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)]
Negative = Annotated[str, Field(max_length=2048)]


class TestPrompt(BaseModel):
    __test__ = False  # not a pytest class
    model_config = ConfigDict(extra="forbid", strict=True)
    text: Prompt
    label: Annotated[str, Field(pattern=r"^[A-Za-z0-9][\w-]{0,31}$")] | None = None
    role: Annotated[str, Field(pattern=ROLE_PATTERN)] | None = None

    def planned(self):
        """As the plan keeps it: a prompt without a role reads as it did before roles."""
        return self.model_dump(exclude={"role"} if self.role is None else None)


def check_test(loras, texts, seeds):
    """Whether one test can hold these. A search checks its benchmark here before it trains."""
    check(
        all(len(set(x)) == len(x) for x in (loras, texts, seeds)),
        "List each LoRA, prompt and seed once.",
    )
    check(
        len(texts) <= MAX_PROMPTS and len(seeds) <= MAX_SEEDS,
        f"A test may hold at most {MAX_PROMPTS} prompts and {MAX_SEEDS} seeds.",
    )
    total = len(loras) * len(texts) * len(seeds)
    check(
        total <= MAX_RENDERS,
        f"{total} renders planned; a test may hold at most {MAX_RENDERS}.",
    )


class JobStopped(Problem):
    """The render was interrupted in ComfyUI: someone wants the GPU back."""


def lora_roots():
    roots = configured_paths("FIZGIG_COMFY_LORAS", list)
    check(
        roots,
        "Set FIZGIG_COMFY_LORAS to a JSON array with ComfyUI's own loras folder, then "
        "restart the MCP.",
    )
    return roots


def lora_file(name, roots):
    """The one regular file a root-relative name stands for; links are not followed."""
    relative = PurePosixPath(name)
    check(
        not relative.is_absolute()
        and ".." not in relative.parts
        and not re.search(r"[\\:\0]", name)
        and relative.suffix.lower() == ".safetensors",
        "Give each LoRA as a .safetensors name relative to ComfyUI's loras folder, with "
        "forward slashes.",
    )
    found = [
        p
        for p in (root / relative for root in roots)
        if p.is_file() and p.resolve() == p
    ]
    check(found, "A LoRA was not found in FIZGIG_COMFY_LORAS (links are not followed).")
    check(len(found) == 1, "A LoRA name exists in more than one configured folder.")
    return found[0], relative.as_posix()


def shown_words(words):
    """Trigger words as LoRA Manager returned them, cut to a size that fits a reply."""
    return [w[:MAX_WORD_LENGTH] for w in words[:MAX_WORDS] if isinstance(w, str)]


def job_picture(job, save_node):
    """(filename, subfolder, type) of the one image a finished job saved."""
    outputs = job.get("outputs")
    node = outputs.get(save_node) if isinstance(outputs, dict) else None
    images = node.get("images") if isinstance(node, dict) else None
    check(
        isinstance(images, list)
        and len(images) == 1
        and isinstance(images[0], dict)
        and all(
            isinstance(images[0].get(k), str) for k in ("filename", "subfolder", "type")
        ),
        "The job did not save exactly one image.",
    )
    return tuple(images[0][k] for k in ("filename", "subfolder", "type"))


def check_outcome(job):
    """Raise unless the job succeeded. Upstream texts can hold paths and prompts, so only
    the node class and the exception class are repeated."""
    status = job.get("status")
    status = status if isinstance(status, dict) else {}
    if status.get("status_str") == "success":
        return
    for message in status.get("messages") or []:
        if not (isinstance(message, list) and len(message) == 2):
            continue
        kind, data = message[0], message[1] if isinstance(message[1], dict) else {}
        if kind == "execution_interrupted":
            raise JobStopped("The render was interrupted in ComfyUI.")
        if kind == "execution_error":
            names = [
                v
                for v in (data.get("node_type"), data.get("exception_type"))
                if isinstance(v, str) and re.fullmatch(r"[\w. +-]{1,80}", v)
            ]
            raise Problem(
                f"A node failed in ComfyUI ({', '.join(names) or 'unnamed'})."
            )
    raise Problem("The render failed in ComfyUI.")


class ComfyRender:
    """Workbench mixin: full-quality test renders in ComfyUI."""

    @cached_property
    def comfy(self):
        # Made on first use, so a wrong FIZGIG_COMFY_URL only affects these tools.
        return ComfyClient()

    def list_render_profiles(
        self,
        loras: Annotated[list[LoraName], Field(min_length=1, max_length=MAX_WORD_READS)]
        | None = None,
    ):
        """List the ComfyUI render profiles in FIZGIG_COMFY_PROFILES: size, fixed settings, expected seconds per render, and whether this ComfyUI can run each one (every node and model name is checked). Read-only; ready is null while ComfyUI is not running. loras: also read the trigger words LoRA Manager holds for these LoRAs, given as names relative to ComfyUI's loras folder or as checkpoint handles copied with plan_comfy_loras (trigger_words is null, with the reason in detail, when they cannot be read)."""
        words = None if loras is None else self.read_trigger_words(loras)
        found, broken = load_profiles()
        version, infos = None, None
        try:
            classes = sorted({c for p in found.values() for c in p.classes})
            if classes:
                infos = self.comfy.node_info(classes)
                version = self.comfy.version()
            else:
                try:
                    stats = self.comfy.parse(
                        self.comfy.get("/system_stats", "version"), "version"
                    )
                    infos = {}
                    system = stats.get("system")
                    value = (
                        system.get("comfyui_version")
                        if isinstance(system, dict)
                        else None
                    )
                    if isinstance(value, str) and re.fullmatch(r"[\w.+-]{1,40}", value):
                        version = value
                except Uncertain:
                    raise
                except Problem:
                    infos = {}
        except Uncertain:
            pass
        rows = []
        for name, p in found.items():
            problems = check_graph(p, infos) if infos is not None else []
            rows.append(
                dict(
                    name=name,
                    description=p.description,
                    ready=None if infos is None else not problems,
                    problems=problems[:20],
                    seconds_per_render=p.seconds,
                    **{k: p.default(k) for k in ("width", "height")},
                    strength=p.default("strength"),
                    negative=p.default("negative"),
                    settings=p.settings(),
                )
            )
        rows += [
            dict(name=name, ready=False, problems=[reason])
            for name, reason in broken.items()
        ]
        return dict(
            comfyui=dict(reachable=infos is not None, version=version),
            profiles=rows,
            **({} if words is None else dict(loras=words)),
        )

    def read_trigger_words(self, refs):
        roots = lora_roots()
        # Every name is checked against the allowed folders before the first request.
        paths = [(self.comfy_copy(x, roots) or lora_file(x, roots))[0] for x in refs]
        rows = []
        for path in paths:
            try:
                words = shown_words(self.comfy.lora_words(path.as_posix()))
                rows.append(dict(name=path.name, trigger_words=words))
            except Problem as e:
                rows.append(dict(name=path.name, trigger_words=None, detail=str(e)))
        return rows

    # -- planning

    def plan_full_quality_test(
        self,
        profile: ProfileName,
        loras: Annotated[list[LoraName], Field(min_length=1, max_length=16)],
        prompts: Annotated[
            list[TestPrompt], Field(min_length=1, max_length=MAX_PROMPTS)
        ],
        seeds: Annotated[list[Seed], Field(min_length=1, max_length=MAX_SEEDS)],
        strength: Strength | None = None,
        negative: Negative | None = None,
        width: Dimension | None = None,
        height: Dimension | None = None,
    ):
        """Preview full-quality ComfyUI renders of every LoRA × prompt × seed (at most 64) with a profile from list_render_profiles. loras: names relative to ComfyUI's loras folder, or checkpoint handles already copied with plan_comfy_loras. prompts: {text, label, role}, label such as solo, couple or no-trigger. role, optional, is who the picture should show: both, none (no trigger), skip (not scored) or one person's name, the same name score_two_subjects gets; it is stored with the test and used when it is scored. strength, negative, width and height default to the profile's. Returns the render count and a time estimate; nothing is queued, loaded or written. Run the plan_id with run_experiment under the comfy grant while Fizgig and ComfyUI are idle."""
        prompts = [
            p if isinstance(p, TestPrompt) else TestPrompt.model_validate(p)
            for p in prompts
        ]
        check_test(loras, [p.text for p in prompts], seeds)
        roles = {p.role for p in prompts if p.role is not None}
        for role in roles:
            problem = role_problem(role)
            check(not problem, problem)
        check(len(roles - {*ROLES}) <= 2, "Roles may name at most two people.")
        args = dict(
            operation=OPERATION,
            profile=profile,
            loras=loras,
            prompts=[p.planned() for p in prompts],
            seeds=seeds,
            strength=strength,
            negative=negative,
            width=width,
            height=height,
        )
        return self.register(args, *self.prepare_full_quality(args)[:3])

    def test_loras(self, refs, listed):
        """(public entries, private entries) of the LoRAs, by L label."""
        roots = lora_roots()
        names = {o.replace("\\", "/"): o for o in listed if isinstance(o, str)}
        public, private = [], []
        for i, ref in enumerate(refs, 1):
            copied = self.comfy_copy(ref, roots)
            if copied is not None:
                path, relative, digest_hex = copied
            else:
                path, relative = lora_file(ref, roots)
                digest_hex = None
            check(
                relative in names,
                f"ComfyUI does not list LoRA {i}. FIZGIG_COMFY_LORAS must be ComfyUI's "
                "own loras folder, and ComfyUI must have been started with it.",
            )
            epoch = re.search(r"-(\d{6})$", path.stem)
            before = stamp(path)
            public.append(
                dict(
                    lora=f"L{i}",
                    name=path.name,
                    epoch=int(epoch[1]) if epoch else None,
                    sha256=digest_hex or sha(path),
                )
            )
            private.append(dict(name=names[relative], path=str(path), stamp=before))
        check(len({x["path"] for x in private}) == len(private), "List each LoRA once.")
        return public, private

    def comfy_copy(self, ref, roots):
        """(path, relative name, sha256) of the copy of a checkpoint handle, None for a name."""
        if not re.fullmatch(r"ckpt-[a-f0-9]{24,32}", ref):
            return None
        source = sha(self.resolve(ref))
        copy = self.store.get("lcp", "lcp-" + source[:24], True)
        check(
            copy and Path(copy["root"]) in roots,
            "A checkpoint has not been copied into ComfyUI. Use plan_comfy_loras first.",
        )
        # Check every root: ComfyUI loads the first match, which could shadow the copy.
        path, relative = lora_file(copy["name"], roots)
        check(
            path == Path(copy["root"]) / relative and sha(path) == source,
            "A copied LoRA no longer matches its checkpoint. Copy it again.",
        )
        return path, relative, source

    def prepare_full_quality(self, args):
        found, broken = load_profiles()
        name = args["profile"]
        check(name not in broken, f"Render profile is malformed: {broken.get(name)}")
        check(name in found, "Unknown render profile. See list_render_profiles.")
        profile = found[name]
        infos = self.comfy.node_info(profile.classes)
        problems = check_graph(profile, infos)
        check(
            not problems,
            "This ComfyUI cannot run the profile. " + " ".join(problems[:5]),
        )
        fixed = {
            k: profile.default(k) if args[k] is None else args[k]
            for k in ("strength", "negative", "width", "height")
        }
        for slot, value in fixed.items():
            reason = fill_problem(profile, infos, slot, value)
            check(not reason, f"{slot} {reason}.")
        loras, private = self.test_loras(args["loras"], offered(profile, infos, "lora"))
        prompts = [dict(prompt=f"P{i}", **p) for i, p in enumerate(args["prompts"], 1)]
        cells = [
            (lora, prompt, seed)
            for lora in loras
            for prompt in prompts
            for seed in args["seeds"]
        ]
        cases = [
            dict(
                render=i,
                lora=lora["lora"],
                prompt=prompt["prompt"],
                label=prompt["label"],
                **({"role": prompt["role"]} if "role" in prompt else {}),
                seed=seed,
            )
            for i, (lora, prompt, seed) in enumerate(cells, 1)
        ]
        self.store.space(
            len(cases) * fixed["width"] * fixed["height"] * BYTES_PER_PIXEL
        )
        plan = dict(
            operation=OPERATION,
            profile=name,
            comfyui_version=self.comfy.version(),
            gpu=True,
            renders=len(cases),
            estimate=estimate(profile.seconds, len(cases)),
            **fixed,
            loras=loras,
            prompts=prompts,
            cases=cases,
            settings=profile.settings(),
            effects=[
                "Queues each render once in ComfyUI, one at a time, and stops when other "
                "work appears in Fizgig or ComfyUI.",
                "Saves one PNG per render in ComfyUI's output folder and a checked copy "
                "locally.",
                "Asks ComfyUI to unload its models afterwards.",
            ],
        )
        secret = dict(profile=profile.stored(), loras=private, fixed=fixed)
        binding = digest([plan, secret])
        guard = "cfp-" + binding[:24]
        self.store.put(guard, secret)
        # After the digest: neither a commit nor pausing or clearing a run voids the plan.
        plan.update(comfyui_commit(lora_roots(), plan["comfyui_version"]))
        run = self.run_status()
        if is_paused(run):
            plan["warnings"] = [PAUSED_WARNING]
        _, busy, _ = self.gpu_use(run=run, needs_comfy=True)
        return plan, binding, busy, guard

    # -- executing

    def full_quality_work(self, r, guard):
        """Run one test; sets the record's final state itself."""
        plan = r["plan"]
        r["results"] = [
            dict(case, status="planned", prompt_id=None) for case in plan["cases"]
        ]
        try:
            self.render_all(r, plan, self.store.get("cfp", guard))
        except Problem as e:
            if isinstance(e, Busy) and not any(x["prompt_id"] for x in r["results"]):
                raise  # nothing was queued: the plan stays usable
            r["detail"] = str(e)
        except Exception as e:
            logging.getLogger(__name__).error(
                "ComfyUI worker failed (%s)", type(e).__name__
            )
            r["detail"] = "Unexpected response or local error. Check ComfyUI."
            for row in r["results"]:
                if row["status"] == "sent":
                    row["status"] = "unknown"
        for row in r["results"]:
            if row["status"] == "planned":
                row["status"] = "not_sent"
        if any(row["prompt_id"] for row in r["results"]):
            r["models_freed"] = self.free_models()
        r["state"] = final_state([row["status"] for row in r["results"]])

    def free_models(self):
        try:
            self.comfy.free()
        except Problem:
            return False
        return True

    def render_all(self, r, plan, secret):
        profile = StoredProfile(secret["profile"])
        loras = {f"L{i}": x for i, x in enumerate(secret["loras"], 1)}
        texts = {p["prompt"]: p["text"] for p in plan["prompts"]}
        failed = 0
        for row in r["results"]:
            lora = loras[row["lora"]]
            check(
                unchanged(lora),
                f"Stopped before render {row['render']}: its LoRA file changed.",
            )
            _, busy, _ = self.gpu_use(needs_comfy=True)
            if busy:
                raise Busy(
                    f"Stopped before render {row['render']}: {busy_with(busy)}",
                    busy,
                )
            values = dict(
                secret["fixed"],
                lora=lora["name"],
                positive=texts[row["prompt"]],
                seed=row["seed"],
            )
            prefix = f"fizmcp/{r['experiment_id']}/r{row['render']:03d}"
            try:
                self.render_one(r, row, build(profile, values, prefix), plan)
                failed = 0
            except (JobStopped, Uncertain):
                raise
            except Problem as e:
                row.update(status="failed", detail=str(e))
                failed += 1
                check(
                    row.pop("ran", True) and failed < MAX_FAILED_IN_A_ROW,
                    f"Stopped after render {row['render']}: {e}",
                )
            self.save(r)

    def render_one(self, r, row, graph, plan):
        """Queue one graph once, wait for it and keep its verified picture."""
        key = str(uuid.uuid4())
        started = time.monotonic()
        row.update(status="sent", prompt_id=key)
        self.save(r)
        try:
            try:
                self.comfy.submit(graph, key)
            except Uncertain:
                raise
            except Problem:
                row["ran"] = False  # rejected: every other render would be too
                raise
            job = self.wait_render(key)
            check_outcome(job)
            save = next(k for k, n in graph.items() if n["class_type"] == "SaveImage")
            data = self.comfy.image(*job_picture(job, save))
        except JobStopped as e:
            row.update(status="failed", detail=str(e))
            raise
        except Uncertain as e:
            row.update(status="unknown", detail=str(e))
            raise Uncertain(
                f"Render {row['render']} could not be confirmed and was not sent again. "
                f"It may still run in ComfyUI. {e}"
            ) from None
        row.update(
            sha256=self.store.image(picture(data, (plan["width"], plan["height"]))),
            status="complete",
            seconds=round(time.monotonic() - started, 1),
        )
        r["completed"] += 1

    def wait_render(self, key):
        """Poll until the job is in ComfyUI's history. Only reads, so a lost one repeats."""
        lost = 0
        for _ in render_polls():
            try:
                job = self.comfy.history(key)
                if job is None and key not in self.comfy.queue():
                    # It may have finished between the two reads.
                    job = self.comfy.history(key)
                    if job is None:
                        raise Uncertain(
                            "ComfyUI no longer knows the job: it restarted or its "
                            "history was cleared."
                        )
            except Uncertain:
                lost += 1
                if lost >= MAX_READ_FAILURES:
                    raise
                continue
            lost = 0
            if job is not None:
                return job

    # -- results

    def get_full_quality_renders(
        self,
        experiment_id: Handle,
        renders: Annotated[
            list[Annotated[int, Field(ge=1, le=MAX_RENDERS)]],
            Field(min_length=1, max_length=MAX_RENDERS),
        ]
        | None = None,
        previews: bool = False,
    ):
        """Read a full-quality test's renders: LoRA, prompt label, seed, status and snapshot hash, optionally only the given render numbers. Set previews to true to share up to four finished pictures (768 px) with the model. Reads local records only."""
        record = self.get_experiment(experiment_id)
        check(
            record["plan"]["operation"] == OPERATION,
            "Choose a full-quality test experiment.",
        )
        rows = {x["render"]: x for x in record.get("results", [])}
        wanted = renders or list(rows)
        check(all(n in rows for n in wanted), "Unknown render number.")
        chosen = [rows[n] for n in wanted]
        data = dict(
            experiment_id=experiment_id,
            state=record["state"],
            profile=record["plan"]["profile"],
            loras=record["plan"]["loras"],
            results=chosen,
        )
        if not previews:
            return data, []
        shown = [x for x in chosen if x["status"] == "complete"]
        check(
            len(shown) <= MAX_PREVIEWS,
            f"Previews hold at most {MAX_PREVIEWS} pictures. Choose renders by number.",
        )
        data["image_labels"] = [f"Render {x['render']}" for x in shown]
        return data, [
            png(self.store.read_image(x["sha256"]), preview=True) for x in shown
        ]


class StoredProfile:
    """The plan's own copy of its profile: later edits of the file do not reach a run."""

    def __init__(self, stored):
        self.slots, self.graph = stored["slots"], stored["graph"]


def render_polls():
    try:
        yield from poll()
    except Uncertain:
        raise Uncertain(
            "The render is still running at the polling deadline. Check ComfyUI."
        ) from None


def unchanged(lora):
    try:
        return stamp(Path(lora["path"])) == lora["stamp"]
    except OSError:
        return False


def picture(data, size):
    """The render as a clean RGB PNG: ComfyUI's embedded prompt and workflow are dropped."""
    try:
        return png(data, size)
    except Problem:
        raise Problem("The image has another size than planned.") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise Problem("ComfyUI returned an unreadable image.") from None


def estimate(seconds, renders):
    if seconds is None:
        return dict(
            seconds_per_render=None,
            minutes=None,
            basis="unknown: set seconds_per_render in the profile",
        )
    return dict(
        seconds_per_render=seconds,
        minutes=round(seconds * renders / 60, 1),
        basis="profile, model loading not included",
    )


def final_state(statuses):
    done = statuses.count("complete")
    if done == len(statuses):
        return "complete"
    if done:
        return "partial"
    return "unknown" if "unknown" in statuses else "failed"
