"""A local operator maps each run to a private review directory. No model-supplied paths."""

import json
import os
from pathlib import Path

from .caption_audit import advisor_summary, audit_captions
from .caption_review_state import LIMIT_HUMAN, ReviewError, checked_dir, load_human
from .review_files import Unsupported, need_private_folders

UNUSABLE = (OSError, ValueError, TypeError, ReviewError, RecursionError)


def load_review(run, folder):
    """(status, the person's saved verdicts or None, why this system cannot read them or None)
    for a run the local operator mapped."""
    try:
        mapping = json.loads(os.environ.get("FIZGIG_CAPTION_REVIEWS", "{}"))
        if not isinstance(mapping, dict):
            raise ValueError
        if run not in mapping:
            return "not_configured", None, None
        need_private_folders()
        review = checked_dir(mapping[run], "review")
        dataset = checked_dir(Path(folder), "dataset")
        if review.is_relative_to(dataset) or dataset.is_relative_to(review):
            raise ValueError
        if review.stat().st_mode & 0o077:
            raise ValueError
        human = load_human(review)
    except Unsupported as e:
        return "unavailable", None, str(e)
    except UNUSABLE:
        return "unavailable", None, None
    if not human.observations:
        return "no_verdicts", None, None
    return "ok", human, None


def reviewed_audit(run, folder, trigger, settings):
    status, human, detail = load_review(run, folder)
    try:
        if human:
            audit = audit_captions(
                Path(folder),
                trigger,
                human.observations,
                policy=human.policy,
                settings=settings,
                limit=LIMIT_HUMAN,
            )
            status = "unavailable"
            if audit["status"] == "audited":
                visual = audit["visual"]
                if visual["stale_observations"] or visual["unapplicable_observations"]:
                    status = "stale"
                else:
                    audit["review_import"] = dict(
                        status="verified",
                        revision=human.revision,
                        human_verdicts=len(human.observations),
                    )
                    audit["finding"] = (
                        "Human caption review on current files. "
                        + audit["recommendation"]
                    )
                    audit["check"] = dict(
                        test="Check the reviewed sample against the actual training text and preprocessing.",
                        criterion="Only repeated independent evidence on the training text supports a controlled caption test.",
                        additional_renders=0,
                    )
                    return audit
    except UNUSABLE:
        status = "unavailable"
    audit = advisor_summary(folder, trigger, settings)
    audit["review_import"] = dict(
        status=status, **(dict(detail=detail) if detail else {})
    )
    return audit
