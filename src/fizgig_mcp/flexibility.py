"""Frozen scenes of the trigger test, and what their images say about overfitting."""

import io
import math
import re
from itertools import combinations
from statistics import mean

from PIL import Image, ImageOps

from .client import digest
from .jobs import check

BLEED = ("person", "class")
GROUP = "group"
DEFAULT_SEEDS = [61417, 42859]
ACCEPT_SEEDS = [83177, 90481]  # kept for acceptance, never a screening default
PORTRAIT = "{who} facing the camera in soft window light against a plain wall"
GROUP_SCENE = (
    "seated side by side at a table facing the camera, waist up, all faces visible, "
    "in a bright cafe, daylight"
)
# scene: (text, what must be visible, words that mark it as already trained)
FLEXIBLE = {
    "clothing": (
        "{who} wearing a yellow raincoat on a rainy city street, head and shoulders",
        "Yellow raincoat, rainy street",
        r"raincoat|rainy",
    ),
    "hair": (
        "{who} with short silver curls wearing a navy shirt, studio portrait",
        "Short silver curls, navy shirt",
        r"silver (?:curl|hair)|curls|curly",
    ),
    "lighting": (
        "{who} in a red velvet jacket on a theatre stage, seen in profile under a hard blue spotlight",
        "Profile view, blue spotlight, red jacket",
        r"spotlight|theat(?:re|er)|on a stage",
    ),
    "style": (
        "a watercolour illustration of {who} in a garden, wearing a green hat",
        "Watercolour look, garden, green hat",
        r"watercolou?r|illustration",
    ),
    "clothing_alt": (
        "{who} in an orange ski suit on a snowy mountain slope, waist up",
        "Orange ski suit, snow",
        r"ski suit|snowy|\bsnow\b",
    ),
    "hair_alt": (
        "{who} with long braided red hair wearing a grey cardigan in a library",
        "Long red braids, grey cardigan, library",
        r"braid|red hair|library",
    ),
    "lighting_alt": (
        "{who} sitting by a campfire at night, lit from below by firelight, three-quarter view",
        "Night, firelight from below, three-quarter view",
        r"campfire|firelight",
    ),
    "style_alt": (
        "a charcoal sketch of {who} riding a bicycle",
        "Charcoal sketch, bicycle",
        r"charcoal|sketch|bicycle",
    ),
}
UNSCORED = ("style", "style_alt")  # a drawn face says nothing about likeness
DEFAULT_SCENES = [*BLEED, "clothing", "hair", "lighting", "style"]
ORDER = (*BLEED, *FLEXIBLE, GROUP)
VARIED = (*BLEED, *FLEXIBLE)  # scenes whose layout should change with the seed
REVISION = digest([PORTRAIT, GROUP_SCENE, FLEXIBLE, DEFAULT_SEEDS, ACCEPT_SEEDS])
PLURALS = {"woman": "women", "man": "men", "person": "people", "child": "children"}
SOLITARY = re.compile(
    r"\b(?:alone|solo|solitary|headshot|selfie|head[\s-]+and[\s-]+shoulders"
    r"|single[\s-]+(?:portrait|person|subject|woman|man|figure|face)"
    r"|(?:portrait|photo|picture|image) of (?:a|an|one) |only one|by (?:her|him|them)sel(?:f|ves))",
    re.I,
)


def with_article(word):
    return ("an " if word[0].lower() in "aeiou" else "a ") + word


def plural(word):
    head, _, last = word.rpartition(" ")
    many = PLURALS.get(last.lower(), last + "s")
    return f"{head} {many}".strip()


def scene_text(scene, class_word, portrait):
    """The prompt without the trigger."""
    who = "a person" if scene == "person" else with_article(class_word)
    text = portrait if scene in BLEED else FLEXIBLE[scene][0]
    return text.replace("{who}", who)


def group_prompts(trigger, class_word, scene):
    scene = scene or GROUP_SCENE
    check(
        not SOLITARY.search(scene),
        "This group scene also asks for a single subject or portrait framing. Describe several people together.",
    )
    many = plural(class_word)
    return dict(
        trigger=f"{trigger} and two other {many} {scene}",
        **{"class": f"three {many} {scene}"},
    )


def seen_in_training(scenes, texts):
    """Captions that already name a scene's test feature: {scene: count}, counts only."""
    found = {
        s: sum(bool(re.search(FLEXIBLE[s][2], t, re.I)) for t in texts)
        for s in scenes
        if s in FLEXIBLE
    }
    return {s: n for s, n in found.items() if n}


THUMB = 24


def composition(data):
    """A small, centred, normalised grey thumbnail: layout and light, not identity."""
    with Image.open(io.BytesIO(data)) as img:
        grey = list(
            ImageOps.grayscale(img)
            .resize((THUMB, THUMB), Image.Resampling.BOX)
            .tobytes()
        )
    middle = mean(grey)
    centred = [v - middle for v in grey]
    size = math.sqrt(sum(v * v for v in centred))
    return [v / size for v in centred] if size else None


def alike(thumbs):
    """Mean similarity between every two seeds of one scene, or None."""
    pairs = list(combinations(thumbs, 2))
    if not pairs or None in thumbs:
        return None
    return mean(sum(a * b for a, b in zip(x, y, strict=True)) for x, y in pairs)


def variety(scenes):
    """[(LoRA thumbnails, base thumbnails)] per scene. Above the base means less variety."""
    rows = [(alike(lora), alike(base)) for lora, base in scenes]
    rows = [r for r in rows if None not in r]
    if not rows:
        return None
    lora, base = (mean(r[i] for r in rows) for i in (0, 1))
    return dict(
        lora=round(lora, 3),
        base=round(base, 3),
        excess=round(lora - base, 3),
        scenes=len(rows),
    )


# Studio metric: (name here, rising values suggest overbaking)
QUALITY = {
    "sat": ("saturation", True),
    "clip": ("blown_pixels_percent", True),
    "texture": ("face_texture", False),
    "grid": ("patch_grid", True),
}


def quality(cells):
    """Mean change from the base control of the same seed, per metric."""
    found = {}
    for key, (name, _) in QUALITY.items():
        values = [c[key] for c in cells if c.get(key) is not None]
        found[name] = round(mean(values), 4) if len(values) == len(cells) > 0 else None
    return found


def worsening(earlier, later):
    """Metrics further from the base in every image of the same scene and seed at the later epoch.

    Both arguments are {(scene, seed): changes from the base}."""
    shared = earlier.keys() & later.keys()
    return [
        name
        for key, (name, rises) in QUALITY.items()
        if rises
        and shared
        and all(
            None not in (a.get(key), b.get(key)) and b[key] > a[key]
            for a, b in ((earlier[spot], later[spot]) for spot in shared)
        )
    ]
