"""The full-quality side of score_two_subjects: a render test's pictures, roles and groups.

The pictures come from the local store, checked by SHA-256, so no folder has to be configured.
Keys are r<render>-<lora>-<prompt>-s<seed>, the labels get_full_quality_renders uses.
"""

import re

from .client import Problem
from .jobs import check
from .two_subject import Tested, aggregate, findings, hard_scenes

# The labels plan_full_quality_test suggests. A solo picture has no second person to assign.
LABEL_ROLES = {"couple": "both", "no-trigger": "none", "solo": "skip"}
# A role is one of these or the name of the one person expected in the picture.
ROLES = ("both", "none", "skip")
ROLE_PATTERN = r"^[A-Za-z0-9_.-]{1,32}$"


def role_problem(role):
    """Why a role cannot be used, or None. Near misses of a fixed word are not names."""
    if role in ROLES:
        return None
    if role.casefold() in {*ROLES, *LABEL_ROLES}:
        return f'Role "{role}" is not one of both, none, skip or a person\'s name.'
    return None


def person_name(text):
    """Whether a text can name a person in a role: none of the fixed words or their near misses."""
    return text not in ROLES and not role_problem(text)


def expected_role(prompt):
    """A stored prompt's role: its own, else the one its label stands for, else None."""
    role = prompt.get("role")
    if role is None:
        return LABEL_ROLES.get(prompt.get("label"))
    usable = isinstance(role, str) and re.fullmatch(ROLE_PATTERN, role)
    return role if usable and not role_problem(role) else None


def render_roles(prompts, roles, names):
    """One role per prompt: the given ones, else the planned ones, else from the labels."""
    if roles is None:
        roles = [expected_role(p) for p in prompts]
        check(
            None not in roles,
            "A prompt has no planned role and its label does not say who is in the picture "
            "(couple, solo or no-trigger do). Give render_roles by prompt position.",
        )
    for role in roles:
        problem = role_problem(role)
        check(not problem, problem)
        check(
            role in ROLES or role in names,
            f'Role "{role}" names neither subject. Use the names from the plan for the '
            "subjects, or give render_roles.",
        )
    check(
        len(roles) == len(prompts),
        f"render_roles needs one role for each of the test's {len(prompts)} prompts.",
    )
    return roles


def render_items(store, experiment_id, record, roles, names):
    """(reply block, scoring items) of a full-quality record's finished pictures."""
    plan = record["plan"]
    check(
        plan.get("operation") == "full_quality",
        "Choose a full-quality test experiment.",
    )
    check(
        not {n.casefold() for n in names} & {*ROLES, *LABEL_ROLES},
        "Subject names cannot be role words such as both, none or skip.",
    )
    roles = render_roles(plan["prompts"], roles, names)
    by_prompt = {
        p["prompt"]: role for p, role in zip(plan["prompts"], roles, strict=True)
    }
    rows = [r for r in record.get("results", []) if by_prompt[r["prompt"]] != "skip"]
    finished = [r for r in rows if r["status"] == "complete"]
    items, damaged = [], 0
    for r in finished:
        try:
            store.read_image(r["sha256"])
        except Problem:
            damaged += 1
            continue
        key = f"r{r['render']}-{r['lora']}-{r['prompt']}-s{r['seed']}"
        path = store.root / (r["sha256"] + ".png")
        cell = (r["lora"], r["prompt"], r["seed"])
        items.append((key, path, by_prompt[r["prompt"]], ("render", cell)))
    info = dict(
        experiment_id=experiment_id,
        state=record["state"],
        profile=plan["profile"],
        planned=len(rows),
        not_finished=len(rows) - len(finished),
        damaged=damaged,
        prompts=[
            dict(
                prompt=p["prompt"],
                label=p.get("label"),
                role=role,
                **hard_part(p),
            )
            for p, role in zip(plan["prompts"], roles, strict=True)
        ],
        loras=[{k: x[k] for k in ("lora", "name", "epoch")} for x in plan["loras"]],
    )
    return info, items


def hard_part(prompt):
    """The harder scenes a prompt describes, as a reply field, absent when there are none."""
    found = hard_scenes(prompt.get("text"), prompt.get("label"))
    return dict(hard_scenes=found) if found else {}


def scene_cell(rows, names, thresholds):
    """One LoRA in one scene, small enough to list for every pair. For a no-trigger scene the
    mean and median are of the bleed; a person who should not be in a solo scene has null.
    flagged counts pictures: one can have several flags."""
    group = aggregate(rows, names, thresholds)
    part = group["both"] or group["none"] or group["solo"]
    return dict(
        images=group["images"],
        **{
            key: {name: part[name][key] if name in part else None for name in names}
            for key in ("mean", "median")
        },
        flagged=sum(bool(r["flags"]) for r in rows),
    )


def lora_stem(name):
    """A checkpoint's file name without its epoch: the same for every epoch of one LoRA."""
    return re.sub(r"(-\d{6})?\.safetensors$", "", name)


def covered(lora, loras, prompts, scored):
    """What the scored pictures of one LoRA, and its other epochs, already test."""
    own = [p for p in prompts if (lora["lora"], p["prompt"]) in scored]
    return Tested(
        scenes=frozenset(
            s for p in own if p["role"] == "both" for s in p.get("hard_scenes", ())
        ),
        roles=frozenset(p["role"] for p in own),
        epochs=frozenset(
            x["epoch"]
            for x in loras
            if x["epoch"] is not None
            and lora_stem(x["name"]) == lora_stem(lora["name"])
        ),
    )


def render_groups(info, rows, names, ceilings, thresholds):
    """info with the scored rows [((lora, prompt, seed), row)] averaged three ways, and per
    LoRA within each scene."""

    def chosen(**wanted):
        fields = ("lora", "prompt", "seed")
        return [
            row
            for cell, row in rows
            if all(cell[fields.index(k)] == v for k, v in wanted.items())
        ]

    def group(**wanted):
        return aggregate(chosen(**wanted), names, thresholds)

    scored = {(lora, prompt) for (lora, prompt, _), _ in rows}
    loras = [x for x in info["loras"] if any(x["lora"] == k for k, _ in scored)]
    scenes = [x for x in info["prompts"] if any(x["prompt"] == k for _, k in scored)]
    by_lora = [dict(x, **group(lora=x["lora"])) for x in loras]
    for x in by_lora:
        x["findings"] = findings(
            [(None, x)],
            names,
            ceilings,
            thresholds,
            tested=covered(x, loras, info["prompts"], scored),
            epoch=x["epoch"],
        )
    return dict(
        {k: v for k, v in info.items() if k != "loras"},
        by_lora=by_lora,
        by_scene=[dict(x, **group(prompt=x["prompt"])) for x in scenes],
        by_seed=[
            dict(seed=s, **group(seed=s))
            for s in dict.fromkeys(cell[2] for cell, _ in rows)
        ],
        cells=[
            dict(
                lora=x["lora"],
                epoch=x["epoch"],
                prompt=p["prompt"],
                role=p["role"],
                **scene_cell(
                    chosen(lora=x["lora"], prompt=p["prompt"]), names, thresholds
                ),
            )
            for x in loras
            for p in scenes
            if (x["lora"], p["prompt"]) in scored
        ],
    )


def incomplete_note(info, scored):
    if scored == info["planned"]:
        return []
    return [
        f"Only {scored} of {info['planned']} planned renders were scored, so groups may not "
        "hold the same prompts and seeds. Compare LoRAs within a scene (cells)."
    ]
