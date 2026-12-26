"""What a setup's reply says about its settings: where each comes from and what was dropped."""

from . import settings_form

BEFORE = "before is the model's default."
BEFORE_BASE = (
    "before is the model's default, not the {0}'s value. A row with base differs from the "
    "{0}: base is what that had."
)


def note(base):
    return BEFORE if base == "defaults" else BEFORE_BASE.format(base)


def dropped_rows(schema, source, values, dropped):
    """The dropped settings whose loss changes something: not one that has the same value
    again, nor a hidden box that the source's run did not use."""
    unused = unused_boxes(source)
    return [
        row
        for row in dropped
        if (key := row["key"]) not in unused
        and not (
            key in values
            and settings_form.equal(
                schema.fields.get(key), source.get(key), values[key]
            )
        )
    ]


def unused_boxes(source):
    """The Subjects card's boxes that Fizgig hides and ignores with these choices (form.py
    state(), launch.py _dop_folders() and multi_person_subjects())."""
    mode, count = settings_form.modes(source), settings_form.subjects(source)
    numbers = ("", "2", "3", "4")
    unused = set()
    if count == 1:
        unused |= {"FAMILY_CONCEPT_COUNT", "FAMILY_CONCEPT_BALANCE"}
    if not mode["isolation"]:
        unused |= {"FAMILY_MP_MANUAL", "FAMILY_MP_FACECROPS_FIRST"}
        unused |= {"FAMILY_SUBJECT_KIND" + n for n in numbers}
    if not mode["dop"]:
        unused |= {"FAMILY_SUBJECT_FIX"}
    for n, number in enumerate(numbers, 1):
        if n > count:
            folder = "" if n == 2 else number  # FAMILY_CONCEPT_DIR is subject 2's
            unused |= {"FAMILY_CONCEPT_DIR" + folder, "FAMILY_SUBJECT_KIND" + number}
        if n > count or not mode["dop"]:
            unused |= {"FAMILY_DOP_TRIGGER" + number, "FAMILY_DOP_CLASS" + number}
    return unused


def setting_rows(schema, values, groups, base):
    """Every setting that was asked for or differs from the model's defaults or from the base,
    by where it comes from. base: the run's or preset's values, without the dropped ones."""
    requested, linked, forced = groups
    defaults = schema.complete({})
    seen = {*requested, *linked, *forced}
    named = dict(
        requested=[k for k in requested if k not in forced],
        linked=[k for k in linked if k not in forced],
        forced=list(forced),
        from_base=sorted(k for k in {*defaults, *values} if k not in seen),
    )

    def listed(key, group):
        """The setting's row, None if there is nothing to say about it."""
        if key.startswith("_"):
            return None
        row = settings_form.row(schema, defaults, values, key)
        if key in base and not settings_form.unchanged(schema, base, values, key):
            return dict(row, base=settings_form.shown(schema, key, base[key]))
        same = settings_form.unchanged(schema, defaults, values, key)
        return None if same and group != "requested" else row

    return {
        group: [row for k in keys if (row := listed(k, group))]
        for group, keys in named.items()
    }
