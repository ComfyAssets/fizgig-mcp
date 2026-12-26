"""Run matched Studio pairs: one exclusive load per checkpoint, every case rendered once."""

import hashlib

from .catalog import sha
from .client import Uncertain
from .jobs import check
from .studio import identity, render_body


def checkpoint_plan(plan, index=0):
    """One checkpoint's view of a plan that names several. Other plans are returned as they are."""
    if "candidates" not in plan:
        return plan
    shared = {k: v for k, v in plan.items() if k != "candidates"}
    return {**shared, **plan["candidates"][index]}


def required_blocks(plan):
    """Blocks the loaded LoRA must have. The base control may also zero blocks it lacks."""
    if "variants" in plan:
        return set().union(
            *(v for k, v in plan["variants"].items() if k != "base"), set()
        )
    return set(plan["overrides"])


class StudioCompare:
    def compare(self, r, path, refs, token, guard):
        plan = r["plan"]
        previous = expected = None
        for index in range(len(plan.get("candidates") or [plan])):
            p = checkpoint_plan(plan, index)
            cases = [c for c in plan["cases"] if c.get("candidate", 0) == index]
            if index:
                path, refs = self.resolve(p["checkpoint"]), self.resolve_refs(p)
                s = self.idle(token)
                check(
                    identity(s) == expected and s["shown"] == previous,
                    "Studio changed between checkpoints.",
                )
                guard = None
            s = self.studio_load(
                p,
                path,
                token,
                guard,
                dict(
                    family=p["family"],
                    primary=str(path),
                    donor="",
                    fast=True,
                    turbo=False,
                    negative="",
                ),
            )
            check(
                required_blocks(p) <= set(s["primary_blocks"]),
                "Selected blocks are absent from the loaded LoRA.",
            )
            expected = identity(s)
            previous = self.render_cases(r, p, cases, refs, token, expected, s["shown"])
            check(
                sha(self.resolve(p["checkpoint"])) == p["source_sha256"],
                "Source changed during experiment.",
            )

    def render_cases(self, r, p, cases, refs, token, expected, previous):
        baselines = {}
        for index, case in enumerate(cases):
            changes = (
                p["variants"][case["variant"]] if "variant" in case else p["overrides"]
            )
            gen, data, pictures = self.studio_render(
                p,
                render_body(
                    {**p, "overrides": changes},
                    {"prompt": case["prompt"], "seed": case["seed"]},
                ),
                refs,
                token,
                expected,
                previous,
                remaining=2 * (len(cases) - index),
            )
            baseline = hashlib.sha256(pictures[0]).hexdigest()
            if (
                baselines.setdefault((case["seed"], case["prompt"]), baseline)
                != baseline
            ):
                raise Uncertain(
                    "Baseline changed between variants. Review saved pairs."
                )
            data.update(
                case=case,
                experiment_id=r["experiment_id"],
                settings={
                    k: v
                    for k, v in {**p, "overrides": changes}.items()
                    if k not in ("cases", "block_ids", "variants")
                },
                sha256=[self.store.image(x) for x in pictures],
            )
            pair = self.store.handle("pair", data)
            r["pairs"].append(dict(pair=pair, **case, metrics=data["metrics"]))
            r["completed"] += 1
            self.save(r)
            previous = gen
        return previous
