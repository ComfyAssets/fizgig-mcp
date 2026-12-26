"""One shape for every finding about a dataset or a run, so it can be ranked, kept and exported.

A finding says what it is about, how strong the signal is and how many observations it rests on,
what speaks against it, and what a person could do about it. Its id depends only on what it is
about and its signal, so the same finding keeps its id when the numbers change. A proposal is
never carried out here: its plan is a tool of this MCP with arguments, for a person to run.
"""

from .client import digest
from .explain import explain

NOTHING_AGAINST = "Nothing measured here speaks against it."


def plan(tool, undo, arguments, you_provide=()):
    return dict(
        tool=tool, arguments=arguments, you_provide=list(you_provide), undo=undo
    )


def proposal(action, plan=None):
    """action: look_at, change_caption, leave_out, add_mask or none. plan is for after a person
    has looked and agrees; for look_at it is what to use only if the look confirms the problem."""
    return dict(action=action, person_decides=True, plan=plan)


def finding(area, signal, about, *, count, unit, strength, against, proposal, **extra):
    """area is the explain() table the signal belongs to: review or training."""
    return dict(
        finding_id="find-" + digest([area, signal, about])[:24],
        signal=signal,
        about=about,
        strength=strength,
        evidence=dict(count=count, unit=unit),
        against=[a for a in against if a] or [NOTHING_AGAINST],
        proposal=proposal,
        **extra,
        **explain(f"{area}:{signal}"),
    )
