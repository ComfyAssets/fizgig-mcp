"""Did Fizgig's training previews render with the Turbo LoRA? Derived from the run's saved values.

Upstream facts (Fizgig 56dfb585): families/launch.py _preview_flags adds --speed_lora when the
family's Speed LoRA file is installed and its strength (FAMILY_TURBO_STRENGTH, blank = the family's
preview_speed_strength) is above 0. Families with samples_turbo_pace (MiniMax) read
FAMILY_TURBO_PACE as a percentage and FAMILY_TURBO_STEPS as steps instead. Families with
samples_turbo_tick (MOSS-Image) skip the Turbo when FAMILY_TURBO_ON is unticked
(families/form.py turbo_ticked_off). Turbo previews understated likeness and showed bleed that
full-quality renders did not, on MOSS and Krea 2 (2026-12-19), so they never settle a decision.
"""

import math

from .explain import explain

# preview_speed_strength per family (families/*.py at 56dfb585). Families absent here: unknown.
# Previews on a distilled preview checkpoint count as Turbo (not conclusive).
DEFAULT_STRENGTH = {
    "moss_image": 0.6,
    "krea2": 0.7,
    "qwen_image21": 1.0,
    "fibo2": 1.0,
    "vimoo": 1.0,
    "anima": 1.0,
}
# Families that can render previews on their distilled/Turbo checkpoint (train_preview_checkpoint),
# with preview_checkpoint_on, the default of their SAMPLE_CHECKPOINT tick.
CHECKPOINT_DEFAULT = {
    "anima": True,
    "flux3": True,
    "klein": True,
    "zimage_base": True,
    "moss_image": False,
    "qwen_image21": False,
}
PACE_DEFAULT = {
    "minimax": 75.0
}  # blank FAMILY_TURBO_PACE = round(100 * the family's strength)
TICK_FAMILIES = frozenset({"moss_image"})
PACE_FAMILIES = frozenset({"minimax"})
OFF = ("false", "0", "no", "off")

FULL_QUALITY = "Needs a full-quality check:"
TURBO_NOTE = (
    "Previews use the Turbo LoRA; they understate likeness and can show bleed that "
    "full-quality renders do not. Confirm at full quality before acting."
)
UNKNOWN_NOTE = (
    "Whether previews used the Turbo LoRA is unknown. Treat preview likeness and bleed as "
    "unconfirmed until checked at full quality."
)
PLAIN_NOTE = (
    "The saved settings render previews without the Turbo LoRA. Previews are still "
    "in-sample training samples, not a test of new prompts."
)
OFF_NOTE = "Previews were off in the saved settings; any preview files are from other settings, so their quality is unknown."
NOTES = dict(turbo=TURBO_NOTE, unknown=UNKNOWN_NOTE, plain=PLAIN_NOTE, off=OFF_NOTE)


def number(value):
    """A finite float from a saved box value, else None. Comma decimals are not numbers upstream."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        result = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            result = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return result if math.isfinite(result) else None


def blank(value):
    return value is None or (isinstance(value, str) and not value.strip())


def ticked_off(value):
    return value is False or str(value).strip().lower() in OFF


def turbo_strength(family, values):
    """(turbo, strength): True/False with the strength, or (None, None) when it cannot be told."""
    if family in TICK_FAMILIES and ticked_off(values.get("FAMILY_TURBO_ON", True)):
        return False, 0.0
    if family in PACE_FAMILIES:
        raw = values.get("FAMILY_TURBO_PACE")
        pace = PACE_DEFAULT.get(family) if blank(raw) else number(raw)
        if pace is None:
            return None, None
        strength = round(max(0.0, min(2.0, pace / 100)), 4)
        return strength > 0, strength
    raw = values.get("FAMILY_TURBO_STRENGTH")
    strength = DEFAULT_STRENGTH.get(family) if blank(raw) else number(raw)
    if strength is None:
        return None, None
    strength = max(0.0, min(2.0, strength))
    return strength > 0, strength


def preview_quality(record):
    """The preview-quality block for one history record (its family and saved values)."""
    record = record if isinstance(record, dict) else {}
    values = record.get("values")
    values = values if isinstance(values, dict) else {}
    family = record.get("family") if isinstance(record.get("family"), str) else None
    enabled = values.get("SAMPLE_ENABLED")
    enabled = None if enabled is None else not ticked_off(enabled)
    turbo, strength = turbo_strength(family, values) if values else (None, None)
    if values and family in CHECKPOINT_DEFAULT and turbo is not True:
        tick = values.get("SAMPLE_CHECKPOINT", CHECKPOINT_DEFAULT[family])
        if not ticked_off(tick):
            turbo = True  # previews render on the distilled checkpoint even without the LoRA
    steps_key = (
        "FAMILY_TURBO_STEPS" if family in PACE_FAMILIES and turbo else "SAMPLE_STEPS"
    )
    steps = number(values.get(steps_key))
    cfg = number(values.get("SAMPLE_CFG_SCALE"))
    if enabled is False:
        kind = "off"
    elif turbo is None:
        kind = "unknown"
    else:
        kind = "turbo" if turbo else "plain"
    return dict(
        turbo=turbo,
        turbo_strength=strength,
        steps=int(steps) if steps is not None and steps == int(steps) else None,
        cfg=cfg,
        previews_enabled=enabled,
        conclusive=turbo is False and enabled is not False,
        source="saved run settings; the Turbo file's presence is not checked",
        note=NOTES[kind],
        **explain(f"preview:{kind}"),
    )


def unknown_quality():
    return preview_quality(None)


def needs_full_quality(quality):
    return not (quality and quality.get("conclusive"))
