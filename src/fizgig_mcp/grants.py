"""Execution grants: which operations the local FIZGIG_ENABLE policy allows."""

import os

NAMES = frozenset(
    {
        "weights",
        "quick",
        "thorough",
        "studio",
        "sweep",
        "royale",
        "setup",
        "settings",
        "masks",
        "prep",
        "screen",
        "captions",
        "remove",
        "recaption",
        "comfy",
        "train_start",
        "train_pause",
        "train_resume",
        "train_stop",
        "search",
    }
)
# Operations that execute under another grant's name.
GRANTS = {
    "replay": "studio",
    "training_settings": "settings",
    "trigger_test": "sweep",
    "full_quality": "comfy",
    "comfy_loras": "comfy",
    "picture_removal": "remove",
    "picture_restore": "remove",
    "caption_restore": "recaption",
}


def grant(operation):
    return GRANTS.get(operation, operation)


def enabled():
    return set(os.getenv("FIZGIG_ENABLE", "").split(",")) & NAMES
