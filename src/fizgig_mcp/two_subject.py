"""Two-subject likeness from per-face similarities. Pure Python: no face or image packages.

The face helper (faces_helper.py, run by Fizgig's own Python) reports, for every face it finds,
the cosine similarity to each subject's reference centroid. This module turns those numbers into
per-image scores and flags and into aggregates, so the rules are testable without face models.
Thresholds are Fizgig's AdaFace cut-offs (fizgig.face_utils.IDENTITY_THRESHOLDS["adaface"] at
56dfb585); the helper reports the live values and they replace these defaults.
"""

import math
import re
from dataclasses import dataclass
from itertools import permutations
from statistics import mean, median

from .explain import ALREADY_TESTED, explain

THRESHOLDS = {"match": 0.42, "borderline": 0.36}
SWAP_MARGIN = 0.03  # the other subject must beat the assigned one by this much
BLEED_LIMIT = 0.2  # acceptance: a no-trigger face at or below this shows no bleed
FACE_BINS = ("0", "1", "2", "3+")
FLAGS_BOTH = ("swap", "blend", "one_face", "no_face")
FLAGS_NONE = ("bleed", "no_face")
FLAGS_SOLO = ("wrong_person", "blend", "no_face")
# Harder scenes the next-test advice knows, by the words a prompt or a label uses for them.
HARD_SCENES = {
    "a hug": r"hug(?:s|ged|ging)?|embrac(?:e|es|ed|ing)|cuddl(?:e|es|ed|ing)",
    "a side view": r"side (?:view|profile|on)|in profile|profile (?:view|shot|portrait)|"
    r"three quarter",
}
PREVIEW_TAIL = r"_e(\d{6})_(\d{2})_(\d+)_(\d+)(?:_s(\d{3}))?\.(?:png|jpe?g|webp)"


def similarity(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1:
        raise ValueError("similarity out of range")
    return float(value)


def checked(faces):
    if not isinstance(faces, list):
        raise ValueError("faces must be a list")
    rows = []
    for face in faces:
        if not isinstance(face, list) or len(face) != 2:
            raise ValueError("each face needs two similarities")
        rows.append([similarity(face[0]), similarity(face[1])])
    return rows


def best_pair(faces):
    """(face for A, face for B) maximising the sum of their own similarities."""
    return max(
        permutations(range(len(faces)), 2),
        key=lambda ij: faces[ij[0]][0] + faces[ij[1]][1],
    )


def score_image(role, faces, thresholds):
    """One image's scores and flags. role "both": both triggers; "none": no trigger (bleed)."""
    faces = checked(faces)
    match = thresholds["match"]
    if role == "none":
        if not faces:
            return dict(role=role, faces=0, bleed=[None, None], flags=["no_face"])
        bleed = [round(max(f[k] for f in faces), 4) for k in (0, 1)]
        flags = ["bleed"] if max(bleed) >= match else []
        return dict(role=role, faces=len(faces), bleed=bleed, flags=flags)
    if role != "both":
        raise ValueError("unknown role")
    if not faces:
        return dict(role=role, faces=0, scores=[None, None], flags=["no_face"])
    if len(faces) == 1:
        a, b = faces[0]
        scores = [round(a, 4), None] if a >= b else [None, round(b, 4)]
        return dict(role=role, faces=1, scores=scores, flags=["one_face"])
    i, j = best_pair(faces)
    flags = []
    for own, face in ((0, faces[i]), (1, faces[j])):
        other = face[1 - own]
        if other >= match and other - face[own] >= SWAP_MARGIN:
            flags.append("swap")
            break
    if any(min(face) >= match for face in (faces[i], faces[j])):
        flags.append("blend")
    return dict(
        role=role,
        faces=len(faces),
        scores=[round(faces[i][0], 4), round(faces[j][1], 4)],
        flags=flags,
    )


def score_solo(subject, names, faces, thresholds):
    """One image's score and flags when only the named subject should be in it."""
    faces = checked(faces)
    match, own = thresholds["match"], names.index(subject)
    row: dict = dict(role="solo", subject=subject, faces=len(faces))
    if not faces:
        return dict(row, scores=[None, None], flags=["no_face"])
    face = max(faces, key=lambda f: f[own])
    flags = []
    if any(f[1 - own] >= match and f[1 - own] - f[own] >= SWAP_MARGIN for f in faces):
        flags.append("wrong_person")
    if min(face) >= match:
        flags.append("blend")
    scores = [round(face[own], 4) if k == own else None for k in (0, 1)]
    return dict(row, scores=scores, flags=flags)


def hard_scenes(*texts):
    """The harder scenes a prompt's text or label describes."""
    words = " ".join(re.sub(r"[\W_]+", " ", t) for t in texts if isinstance(t, str))
    return [
        scene
        for scene, pattern in HARD_SCENES.items()
        if re.search(rf"\b(?:{pattern})\b", words, flags=re.I)
    ]


def stats(values, match):
    values = [v for v in values if v is not None]
    if not values:
        return dict(
            scored=0, mean=None, median=None, min=None, max=None, at_or_above_match=0
        )
    return dict(
        scored=len(values),
        mean=round(mean(values), 4),
        median=round(median(values), 4),
        min=round(min(values), 4),
        max=round(max(values), 4),
        at_or_above_match=sum(v >= match for v in values),
    )


def group(rows, key, names, flags, match):
    if not rows:
        return None
    result: dict = dict(images=len(rows))
    for k, name in enumerate(names):
        result[name] = stats([r[key][k] for r in rows], match)
    result["flags"] = {f: sum(f in r["flags"] for r in rows) for f in flags}
    counts = [min(r["faces"], 3) for r in rows]
    result["faces"] = {label: counts.count(n) for n, label in enumerate(FACE_BINS)}
    return result


def solo_group(rows, names, match):
    """Statistics of single-person images, only for the people expected in them."""
    found = {
        name: [r for r in rows if r["subject"] == name]
        for name in names
        if any(r["subject"] == name for r in rows)
    }
    whole = group(rows, "scores", names, FLAGS_SOLO, match)
    return {k: v for k, v in whole.items() if k not in names or k in found}


def aggregate(rows, names, thresholds):
    """Per-subject statistics for couple images ("both"), bleed for no-trigger ones ("none") and,
    when there are any, likeness in single-person ones ("solo")."""
    match = thresholds["match"]
    both = [r for r in rows if r["role"] == "both"]
    none = [r for r in rows if r["role"] == "none"]
    solo = [r for r in rows if r["role"] == "solo"]
    return dict(
        images=len(rows),
        both=group(both, "scores", names, FLAGS_BOTH, match),
        none=group(none, "bleed", names, FLAGS_NONE, match),
        **({"solo": solo_group(solo, names, match)} if solo else {}),
    )


def likeness_kind(value, ceiling, thresholds):
    if value is None:
        return "likeness_unmeasured"
    if value < thresholds["borderline"]:
        return "likeness_low"
    if value < thresholds["match"]:
        return "likeness_borderline"
    if ceiling is not None and value >= ceiling:
        return "likeness_at_ceiling"
    return "likeness_match"


def bleed_kind(value, thresholds):
    if value >= thresholds["match"]:
        return "bleed"
    return "no_bleed" if value <= BLEED_LIMIT else "bleed_traces"


def spread_text(values, statistic):
    """One score, or the range over several epochs. A median is named: tables also list means."""
    low, high = f"{min(values):.2f}", f"{max(values):.2f}"
    one = low == high
    text = low if one else f"{low} to {high}"
    if statistic != "median":
        return text
    return f"a median of {text}" if one else f"medians of {text}"


@dataclass(frozen=True)
class Tested:
    """What the scored pictures already cover, so advice does not ask for it again."""

    scenes: frozenset = frozenset()  # HARD_SCENES with both people
    roles: frozenset = frozenset()  # "both", "none"
    epochs: frozenset = frozenset()  # epochs of the same LoRA


def next_test(kind, epochs, tested):
    """Advice that replaces the usual next test when the pictures already cover it, or None."""
    if kind == "faces_distinct" and tested.scenes >= HARD_SCENES.keys():
        return ALREADY_TESTED["scenes"]
    if kind == "no_bleed" and "both" in tested.roles:
        return ALREADY_TESTED["likeness"]
    others = tested.epochs - set(epochs)
    if kind == "bleed" and epochs and any(e < min(epochs) for e in others):
        return ALREADY_TESTED["epochs"]
    if kind in ("likeness_low", "likeness_borderline", "likeness_match") and (
        len(tested.epochs) > 1
    ):
        return ALREADY_TESTED["epochs"]
    if kind in ("swap", "blend") and len(tested.epochs) > 1:
        return ALREADY_TESTED["flagged"]
    return None


def findings(
    groups, names, ceilings, thresholds, conclusive=True, tested=None, epoch=None
):
    """What aggregates mean, one line per finding. groups: [(epoch or None, aggregate)].

    Epochs that share a finding share its line, so a long run stays readable. tested says what
    the scored pictures cover; epoch is the group's own one when groups holds None."""
    tested = tested or Tested()
    found = {}  # (kind, subject index or None, solo): [(epoch, value)]

    def add(kind, epoch, k=None, value=None, solo=False):
        found.setdefault((kind, k, solo), []).append((epoch, value))

    for at, group_ in groups:
        both, none, solo = group_["both"], group_["none"], group_.get("solo")
        for k, name in enumerate(names):
            for part, alone in ((both, False), (solo, True)):
                if part and name in part:
                    score = part[name]["median"]
                    add(
                        likeness_kind(score, ceilings[k], thresholds),
                        at,
                        k,
                        score,
                        alone,
                    )
            if none and none[name]["max"] is not None:
                score = none[name]["max"]
                add(bleed_kind(score, thresholds), at, k, score)
        if both:
            flags = both["flags"]
            for flag in ("swap", "blend"):
                if flags[flag]:
                    add(flag, at, value=flags[flag])
            if flags["one_face"] or flags["no_face"]:
                add("missing_faces", at, value=flags["one_face"] + flags["no_face"])
            if not (flags["swap"] or flags["blend"]) and (
                both["faces"]["2"] or both["faces"]["3+"]
            ):
                add("faces_distinct", at)
        if solo and solo["flags"]["wrong_person"]:
            add("wrong_person", at, value=solo["flags"]["wrong_person"])
        if solo and solo["flags"]["blend"]:
            add("blend", at, value=solo["flags"]["blend"], solo=True)
        if none and all(none[name]["max"] is None for name in names):
            add("bleed_unmeasured", at)
    untested = [s for s in HARD_SCENES if s not in tested.scenes]
    rows = []
    for (kind, k, solo), cells in found.items():
        facts: dict = dict(
            thresholds, limit=BLEED_LIMIT, scenes=" or ".join(untested or HARD_SCENES)
        )
        statistic = None
        if k is None:
            facts["count"] = sum(v or 0 for _, v in cells)
        else:
            values = [v for _, v in cells if v is not None]
            ceiling = ceilings[k]
            if values:
                statistic = "median" if kind.startswith("likeness") else "highest"
            facts.update(
                subject=names[k],
                scores=spread_text(values, statistic) if values else None,
                ceiling=""
                if ceiling is None
                else f" Their own photos typically score {ceiling:.2f} against each other.",
            )
        epochs = sorted(e for e, _ in cells if e is not None)
        told = explain(f"two:{kind}", conclusive=conclusive, **facts)
        if solo:
            told["meaning"] = "When alone in the picture: " + told["meaning"]
        own = epochs or ([] if epoch is None else [epoch])
        if conclusive and (other := next_test(kind, own, tested)):
            told["next_test"] = other
        rows.append(
            dict(
                kind=kind,
                **({} if k is None else dict(subject=names[k])),
                **({"pictures": "solo"} if solo else {}),
                **({"statistic": statistic} if statistic else {}),
                **(dict(epochs=epochs) if epochs else {}),
                **told,
            )
        )
    return rows


def parse_preview(name, lora):
    """(epoch, prompt index, seed) of a full-strength Fizgig preview of this run, else None.

    Fizgig names previews <lora>_e<6-digit epoch>_<2-digit index>_<timestamp>_<seed>[_s<strength>]."""
    m = re.fullmatch(re.escape(lora) + PREVIEW_TAIL, name, flags=re.I)
    if not m or m[5] not in (None, "100"):
        return None
    return int(m[1]), int(m[2]), int(m[4])


def prompt_role(prompt, triggers):
    """ "both" when every trigger opens a word in the prompt, "none" when none does, else "one".
    None when a trigger is unknown."""
    if len(triggers) != 2 or not all(
        isinstance(t, str) and t.strip() for t in triggers
    ):
        return None
    found = [
        bool(re.search(r"(?<!\w)" + re.escape(t.strip()), prompt, flags=re.I))
        for t in triggers
    ]
    return "both" if all(found) else "none" if not any(found) else "one"
