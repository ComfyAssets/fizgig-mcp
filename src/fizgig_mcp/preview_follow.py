"""Preview steps and CFG that fit what renders the previews, as Fizgig's page picks them.

Upstream app.js turboFollow(), the same at both commits in lifecycle_facts.CHECKED: a form row may
hold `turbo` (the Turbo LoRA's strength) or `follow` (the preview checkpoint's tick), each with the
steps and CFG for on and off. Only the page applies them: a launch takes the values as they are, so
a form that no page opened would give the Turbo LoRA the plain model's 30 steps.
"""

from .settings_form import number

STRENGTH = "FAMILY_TURBO_STRENGTH"
TURBO_ON = "FAMILY_TURBO_ON"


def renders(row, side, values, state):
    """Whether the Turbo LoRA or the preview checkpoint behind this row makes the previews."""
    value = values.get(row.key)
    if side == "turbo":
        strength = number(row.default if value in (None, "") else value) or 0
        return (
            bool(state.get("turbo_file"))
            and strength > 0
            and values.get(TURBO_ON) is not False
        )
    return bool(state.get("checkpoint_file")) and bool(
        row.default if value is None else value
    )


def restored(schema, values, state, requested):
    """{STRENGTH: the recommended one} when the request turns the Turbo LoRA on over a strength
    that is not above 0, which turboFollow() puts right first. Any other strength stays."""
    row = schema.fields.get(STRENGTH)
    if (
        not (row and row.turbo and state.get("turbo_file"))
        or not requested.get(TURBO_ON)
        or STRENGTH in requested
        or (number(values.get(STRENGTH)) or 0) > 0
    ):
        return {}
    return {STRENGTH: row.default}


def followed(schema, values, state, base=None):
    """{key: value} to change: a box that is empty or on another of these defaults. With base,
    nothing changes unless something else renders the previews than with the base's values."""
    order = ("turbo", "follow")  # the later one wins the boxes they share
    if state.get("checkpoint_turbo"):
        order = order[::-1]
    rows = [
        (row, side)
        for side in order
        for row in schema.fields.values()
        if row.pace(side)
    ]
    live = [renders(row, side, values, state) for row, side in rows]
    if base is not None and live == [renders(r, s, base, state) for r, s in rows]:
        return {}
    wanted, known = {}, {}
    for row, side in rows:
        for choice in row.pace(side).values():
            for key, value in choice.items():
                known.setdefault(key, set()).add(number(value))
        wanted.update(row.pace(side)["off"])
    for (row, side), on in zip(rows, live, strict=True):
        if on:
            wanted.update(row.pace(side)["on"])
    return {
        k: v
        for k, v in wanted.items()
        if k in schema.fields
        and (
            values.get(k) in (None, "")
            or number(values[k]) in known[k] - {number(v), None}
        )
    }
