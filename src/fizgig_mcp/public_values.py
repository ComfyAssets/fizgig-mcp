"""Text from outside that may stand in an evaluation file: known public values, nothing else.

A LoRA's metadata, a cache or a saved form can hold any word, also a person's name or a trigger, and
a plain word cannot be told from a setting by its shape. So a value not listed here is written as
unknown. The lists are Fizgig's at 56dfb585: families/*.py keys, training/optimizers.py _CATALOG,
families/quant.py PRECISIONS and face_utils.py IDENTITY_LABELS.
"""

import re

FAMILIES = frozenset(
    "acestep15xl anima anima_29b fibo2 flux3 ideogram46 klein krea2 minimax minimax_image "
    "moss_image qwen_image21 sdxl vimoo zimage zimage_base".split()
)
SETTINGS = dict(
    network=frozenset({"lora", "lokr"}),
    optimizer=frozenset(
        "adafactor adamw adamw8bit ademamix8bit automagic3 automagic4 came lion8bit muon "
        "pagedadamw8bit pagedademamix8bit prodigy prodigyplus".split()
    ),
    base_precision=frozenset({"bf16", "int8", "nf4", "hqq"}),
)
SCORERS = frozenset(
    {"AdaFace (people)", "DINOv2 (any face)", "AdaFace", "DINOv2", "ArcFace"}
)
CAPTION_EXTENSIONS = frozenset({".txt", ".caption"})
# git describe of Fizgig: a tag, with the commits since it and the commit.
VERSION = re.compile(r"v?\d{1,4}(\.\d{1,4}){0,3}(-\d{1,5}-g[a-f0-9]{7,40})?")
COMMIT = re.compile(r"[a-f0-9]{40}")


def one_of(value, allowed):
    return value if isinstance(value, str) and value in allowed else None


def shaped(value, pattern):
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def setting(name, value):
    """A recorded setting: numbers and switches as they are, text only when it is known."""
    if isinstance(value, str):
        return one_of(value, SETTINGS.get(name, ()))
    return value
