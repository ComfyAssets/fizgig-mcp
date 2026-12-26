"""The same prompt in two runs that trained different trigger words.

A trigger comes only from the run's own record: its LoRA file or its saved settings. Each run's
own word is replaced by its position, so "zx, a portrait" and "qq, a portrait" are one prompt,
while a word at another place, a longer word or the other run's trigger is not. The words
themselves never leave this module except as digests.
"""

import re

from .client import digest
from .settings_form import modes, subjects
from .training import trigger_word

BOXES = tuple(f"FAMILY_DOP_TRIGGER{n}" for n in ("", "2", "3", "4"))


def active_people(values):
    """How many people the run trained, None when its settings do not say."""
    grouped = values.get("FAMILY_MULTICONCEPT")
    if grouped:
        return subjects(values)
    if modes(values)["isolation"]:
        return None
    if grouped is None and any(trigger_word(values.get(k)) for k in BOXES[1:]):
        return None
    return 1


def run_triggers(meta, values):
    """The run's trigger words in the order of its subjects, None when not recorded clearly."""
    count = active_people(values)
    if count is None:
        return None
    if count > 1:
        found = [trigger_word(values.get(k)) for k in BOXES[:count]]
        return found if all(found) else None
    phrase = trigger_word(meta.get("modelspec.trigger_phrase"))
    if trigger_word(values.get("METADATA_TRIGGER_PHRASE")):
        phrase = ""  # typed for display, not necessarily the trained word
    word = (
        phrase
        or trigger_word(meta.get("ss_trigger_word"))
        or trigger_word(values.get("CAPTION_TRIGGER_WORD"))
    )
    return [word] if word else None


def folder_word(values):
    """The recorded trigger word of the training folder, "" without one. With several subjects
    that folder is the first subject's, and each subject has a box of its own."""
    shared = trigger_word(values.get("CAPTION_TRIGGER_WORD"))
    return (subjects(values) > 1 and trigger_word(values.get(BOXES[0]))) or shared


def trigger_fields(meta, values):
    """The trigger words as two private fields of the training comparison."""
    words = run_triggers(meta, values)
    boxes = BOXES[: active_people(values)]  # None keeps them all
    return dict(
        trigger_words=digest(words) if words else None,
        isolation_triggers=digest([trigger_word(values.get(k)) for k in boxes])
        if values
        else None,
    )


class PromptKey:
    """Digests prompts with the given words, if any, replaced by their position."""

    def __init__(self, words=()):
        self.words = list(words)
        options = "|".join(map(re.escape, sorted(self.words, key=len, reverse=True)))
        self.pattern = (
            re.compile(rf"(?<!\w)({options})(?!\w)", re.I) if self.words else None
        )

    def pieces(self, text):
        if not self.pattern:
            return [text]
        parts = self.pattern.split(text)
        return [p if n % 2 == 0 else self.place(p) for n, p in enumerate(parts)]

    def place(self, word):
        if word in self.words:
            return self.words.index(word)
        # Another casing is other text to a model, so it only equals itself.
        return ["casing", word]

    def __call__(self, *texts):
        return digest([self.pieces(t) for t in texts])


def prompt_keys(current, reference, ordered):
    """A PromptKey per run. Words are replaced only when it is clear which one stands for which:
    one each, or two each when the caller named the two people in order (ordered). In every
    other case only identical prompts match."""
    plain = (PromptKey(), PromptKey())
    if not current or not reference or set(current) == set(reference):
        return plain
    count = len(current)
    if count != len(reference) or count > 2 or (count == 2 and not ordered):
        return plain
    if any(
        len({w.casefold() for w in words}) != count for words in (current, reference)
    ):
        return plain
    if any(a in reference and a != b for a, b in zip(current, reference, strict=True)):
        return (
            plain  # one word at two positions: the runs list their people differently
        )
    return PromptKey(current), PromptKey(reference)
