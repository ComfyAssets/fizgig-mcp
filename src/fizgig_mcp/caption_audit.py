"""Read-only caption audit. Caption files, trainer behavior and reviewer observations stay separate.

caption_files reads the folder, checks the text and states what the trainer is known to do.
This module binds reviewer observations to that evidence and draws the conclusion.
Reviewers state each verdict. The audit never infers one from word overlap.
"""

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .caption_files import (
    AUDITED,
    INVENTORY,
    PLAIN_SOURCE,
    clean_trigger,
    collect,
    eligible,
    evidence_id,
    mentioned,
    norm,
    preprocessing,
    safe_folder,
    trigger_checks,
)
from .caption_policy import (
    UNKNOWN,
    bound_issue,
    compliant_omission,
    evaluate,
    has_findings,
    independent_repeats,
    policy_of,
)

__all__ = ["Observation", "advisor_summary", "audit_captions", "evidence_id"]

ISSUES = ("contradiction", "possible_omission", "labels_hidden_attribute")
TEXT_ISSUES = (
    "trigger_missing",
    "trigger_inside_word",
    "trigger_repeated",
    "duplicate_caption_images",
)
# Upstream trains an empty caption file as "" (dataset/image_dataset.py get_caption), so it blocks.
BLOCKING_INVENTORY = (
    "duplicate_stems",
    "empty",
    "non_utf8",
    "oversized",
    "symlinked",
    "unreadable",
    "unreadable_images",
)
BLOCKING_TEXT = ("trigger_missing", "trigger_inside_word")
Phrase = Annotated[
    str, Field(min_length=1, max_length=120, pattern=r"^[^\r\n]*\S[^\r\n]*$")
]
REASONS = dict(
    contradiction="A reviewer saw this attribute differently from the caption.",
    possible_omission="A reviewer saw this attribute and the caption does not mention it. It may be intentionally omitted.",
    labels_hidden_attribute="The caption names this attribute but a reviewer could not see it. It may be intentional.",
)


class Observation(BaseModel):
    """One reviewer's verdict on one attribute of one image and caption version.

    matches: the caption is right. contradicts: caption_phrase is wrong; observed is what shows.
    omits: observed shows and the caption does not say it. not_visible: the attribute cannot be
    seen; caption_phrase names it when the caption mentions it anyway.
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_id: Annotated[str, Field(pattern=r"^cap-[0-9a-f]{24}$")]
    source: Literal["human", "ai"]
    attribute: Literal["clothing", "hair", "other"]
    verdict: Literal["matches", "contradicts", "omits", "not_visible"]
    caption_phrase: Phrase | None = None
    observed: Annotated[list[Phrase], Field(max_length=8)] = []

    @model_validator(mode="after")
    def shape(self):
        if self.verdict == "contradicts" and not (
            self.caption_phrase and self.observed
        ):
            raise ValueError("A contradiction needs caption_phrase and observed.")
        if self.verdict == "omits" and (self.caption_phrase or not self.observed):
            raise ValueError("An omission needs observed and no caption_phrase.")
        if self.verdict == "not_visible" and self.observed:
            raise ValueError("A hidden attribute has no observed phrase.")
        return self


LIMIT_OBSERVATIONS = 200
observations_adapter = TypeAdapter(
    Annotated[list[Observation], Field(max_length=LIMIT_OBSERVATIONS)]
)
any_observations = TypeAdapter(list[Observation])


def observation_list(observations, limit):
    """Validated observations; the default limit is the tool's, the review page passes its own."""
    if limit == LIMIT_OBSERVATIONS:
        return observations_adapter.validate_python(observations)
    found = any_observations.validate_python(observations)
    if len(found) > limit:
        raise ValueError(f"At most {limit} observations can be audited together.")
    return found


def rewrite(text, issue, obs, trigger_in):
    """Synthetic after-text, or None unless exactly one single-line segment changes once."""
    if len(text.splitlines()) != 1:
        return None
    new = ", ".join(" ".join(p.split()) for p in obs.observed)
    if issue == "possible_omission":
        return f"{text}, {new}"
    if issue != "contradiction" or "," in obs.caption_phrase:
        return None
    parts = text.split(",")
    hits = [i for i, part in enumerate(parts) if mentioned(part, obs.caption_phrase)]
    if len(hits) != 1 or trigger_in(parts[hits[0]]):
        return None
    words = r"\s+".join(map(re.escape, obs.caption_phrase.split()))
    pattern = re.compile(r"(?<!\w)" + words + r"(?!\w)", re.I)
    if len(pattern.findall(parts[hits[0]])) != 1:
        return None
    parts[hits[0]] = pattern.sub(lambda _: new, parts[hits[0]], count=1)
    after = ",".join(parts)
    return None if after == text else after


def proposal(item, vote, include_text, trigger_in, found):
    """found: the reviewer policy finding on this image and attribute, if any.

    A policy leak (a bound attribute the caption names) is a decision with no rewrite, since
    rewriting the phrase would keep the bound attribute in the caption.
    """
    issue = vote["verdict"]
    obs = vote["observations"].get("human") or next(iter(vote["observations"].values()))
    result = dict(
        evidence_id=item["evidence_id"],
        issue=issue,
        attribute=vote["attribute"],
        reason=REASONS[issue],
        # Only the sources that saw what decided; an overruled AI verdict is not evidence for it.
        evidence=dict(
            sources=sorted(
                s
                for s, o in vote["observations"].items()
                if signature(o) == signature(obs)
            )
        ),
        ai_disagreed=vote["ai_disagreed"],
        policy_finding=found["finding"] if found else None,
        decision_required=decision_required(issue, vote, found),
    )
    if include_text:
        result["evidence"].update(
            caption_phrase=obs.caption_phrase, observed=list(obs.observed)
        )
        result.update(
            before=item["text"],
            after=None
            if found and found["finding"] == "policy_leak"
            else rewrite(item["text"], issue, obs, trigger_in),
        )
    return result


def decision_required(issue, vote, found):
    """Only a human-confirmed contradiction or policy omission is a correction."""
    if found:
        return found["finding"] == "policy_leak" or not found["human_confirmed"]
    return issue != "contradiction" or "human" not in vote["sources"]


def verdict_of(obs):
    if obs.verdict == "not_visible":
        return "labels_hidden_attribute" if obs.caption_phrase else "consistent"
    return dict(
        matches="consistent", contradicts="contradiction", omits="possible_omission"
    )[obs.verdict]


def signature(obs):
    return (
        obs.verdict,
        norm(obs.caption_phrase),
        tuple(sorted(norm(p) for p in obs.observed)),
    )


def visual(items, observations):
    """Bind observations to current evidence. Stale and unapplicable ones are counted, never applied."""
    by_id = {item["evidence_id"]: item for item in items if item["evidence_id"]}
    grouped = defaultdict(dict)
    stale = unapplicable = 0
    for obs in observations:
        item = by_id.get(obs.evidence_id)
        if item is None:
            stale += 1
            continue
        if item["text"] is None:
            unapplicable += 1
            continue
        if obs.caption_phrase and not mentioned(item["text"], obs.caption_phrase):
            raise ValueError("The caption_phrase does not occur in this caption.")
        votes = grouped[(obs.evidence_id, obs.attribute)]
        if obs.source in votes:
            raise ValueError("Duplicate reviewer source for this attribute.")
        votes[obs.source] = obs
    for (key, attribute), votes in sorted(grouped.items()):
        votes = dict(sorted(votes.items()))
        by_id[key]["visual"].append(dict(attribute=attribute, **decide(votes)))
    return stale, unapplicable


def decide(votes):
    """A human verdict decides over a differing AI one; the disagreement stays visible.

    Differing sources without exactly one human and one AI stay disputed.
    """
    sources = {s: verdict_of(o) for s, o in votes.items()}
    agreed = len({signature(o) for o in votes.values()}) == 1
    overruled = not agreed and set(votes) == {"ai", "human"}
    if agreed:
        verdict = next(iter(sources.values()))
    elif overruled:
        verdict = sources["human"]
    else:
        verdict = "disputed"
    return dict(
        verdict=verdict, sources=sources, observations=votes, ai_disagreed=overruled
    )


def repeats(items, policy, block):
    """Count independent reviewed photos, excluding policy-compliant omissions."""
    evidence = []
    reviewed = defaultdict(set)
    for item in items:
        for v in item["visual"]:
            reviewed[v["attribute"]].add(item["image_hash"])
            if (
                v["verdict"] in ISSUES
                and not bound_issue(v, policy)
                and not compliant_omission(v, block)
            ):
                evidence.append(
                    (
                        v["verdict"],
                        v["attribute"],
                        item["image_hash"],
                        "human" in v["sources"],
                    )
                )
    return independent_repeats(evidence, reviewed)


def conclude(inventory, text_checks, items, repeatable, pre, covered, block):
    blocked = [k for k in BLOCKING_INVENTORY if inventory[k]] + [
        k for k in BLOCKING_TEXT if text_checks[k]
    ]
    if blocked:
        return (
            blocked,
            "inconclusive",
            "Resolve the reported caption file issues before acting on any visual finding. Keep captions unchanged until then.",
        )
    wrong = [r for r in repeatable if r["issue"] == "contradiction"]
    if any(r["status"] == "repeatable" for r in wrong):
        return (
            [],
            "repeatable_issue",
            "Correct only the repeated, human-confirmed contradiction on a separate dataset copy after approval, then compare a controlled rerun.",
        )
    if any(r["status"] == "repeatable" for r in block["repeatable"]):
        return (
            [],
            "repeatable_issue",
            "Bring only the repeated, human-confirmed policy finding in line with the caption policy (leave bound attributes out, describe the others) on a separate dataset copy after approval, then compare a controlled rerun.",
        )
    if wrong:
        return (
            [],
            "needs_human_confirmation",
            "Have a person confirm the repeated contradiction on each image. Keep captions unchanged until then.",
        )
    if block["repeatable"]:
        return (
            [],
            "needs_human_confirmation",
            "Have a person confirm the repeated caption policy finding on each image. Keep captions unchanged until then.",
        )
    clean = (
        covered
        and text_checks["trigger_known"]
        and pre["caption_source"] == PLAIN_SOURCE
        and not any(inventory[k] for k in INVENTORY if k != "images")
        and not any(text_checks[k] for k in TEXT_ISSUES)
        and all(
            v["verdict"] == "consistent" or compliant_omission(v, block)
            for i in items
            for v in i["visual"]
        )
        and not has_findings(block)
    )
    if clean:
        return [], "clean", "Keep captions unchanged."
    return (
        [],
        "inconclusive",
        "Keep captions unchanged until review finds a repeatable, correctable problem.",
    )


def coverage_of(items, total):
    result = {}
    for attribute in AUDITED:
        reviewed = sum(
            any(v["attribute"] == attribute for v in i["visual"]) for i in items
        )
        result[attribute] = dict(reviewed=reviewed, unreviewed=total - reviewed)
    return result


def audit_captions(
    folder,
    trigger,
    observations=None,
    *,
    settings=None,
    detail=False,
    include_text=False,
    image_hashes=None,
    limit=LIMIT_OBSERVATIONS,
    policy=None,
    entries=None,
):
    """Audit one folder. detail adds opaque per-image rows; include_text is for synthetic tests.

    policy maps an attribute to bind, describe or auto (default auto); see caption_policy.

    image_hashes maps an image name to a (stat_signature, sha) pair cached by the caller (the
    review page); a hash is reused only while the image's stat signature is unchanged.
    """
    folder = Path(folder)
    trigger = clean_trigger(trigger)
    policy = policy_of(policy)
    pre = preprocessing(settings)
    base = dict(preprocessing=pre, visual_accuracy="unknown")
    try:
        if not safe_folder(folder):
            return dict(status="unavailable", **base)
        if pre["extension"] not in ("unknown", ".txt"):
            return dict(status="other_source", **base)
        if entries is None:
            entries = eligible(folder)
        if entries is None:
            return dict(status="unavailable", **base)
        obs = observation_list(observations or [], limit)
        hashed = detail or bool(obs)
        inventory, items, texts = collect(entries, hashed, image_hashes)
    except OSError:
        return dict(status="unavailable", **base)
    checks = trigger_checks(texts, trigger, pre["multi_caption"])
    stale, unapplicable = visual(items, obs) if hashed else (0, 0)
    votes = [v for i in items for v in i["visual"]]
    count = Counter(v["verdict"] for v in votes)
    coverage = coverage_of(items, len(entries))
    covered = bool(entries) and all(c["unreviewed"] == 0 for c in coverage.values())
    reviewed = sum(bool(i["visual"]) for i in items)
    block, findings = evaluate(items, policy, checks["mentions"])
    repeatable = repeats(items, policy, block)
    blocked, conclusion, recommendation = conclude(
        inventory, checks, items, repeatable, pre, covered, block
    )
    result = dict(
        status="audited",
        preprocessing=pre,
        inventory=inventory,
        text_checks=checks,
        visual_accuracy="reviewed" if covered else "partial" if reviewed else "unknown",
        coverage=coverage,
        visual=dict(
            reviewed=reviewed,
            unreviewed=len(entries) - reviewed,
            contradiction=count["contradiction"],
            possible_omission=count["possible_omission"],
            consistent=count["consistent"],
            labels_hidden_attribute=count["labels_hidden_attribute"],
            disputed=count["disputed"],
            ai_disagreed=sum(v["ai_disagreed"] for v in votes),
            stale_observations=stale,
            unapplicable_observations=unapplicable,
        ),
        repeatable=repeatable,
        policy=block,
        blocked_by=blocked,
        conclusion=conclusion,
        recommendation=recommendation,
    )
    if not detail:
        return result
    return dict(
        result,
        **details(items, trigger, include_text, block, findings),
        policy_findings=findings,
    )


def entry(obs, include_text):
    """One source's own verdict; its phrases only with include_text."""
    result = dict(verdict=obs.verdict, mapped_verdict=verdict_of(obs))
    if include_text:
        result.update(caption_phrase=obs.caption_phrase, observed=list(obs.observed))
    return result


def details(items, trigger, include_text, block, findings):
    pattern = (
        re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
        if trigger
        else None
    )

    def inside(part):
        # An unknown trigger could be anywhere, so no segment is safe to rewrite.
        return pattern is None or bool(pattern.search(part))

    reviewer = {
        (f["evidence_id"], f["attribute"]): f
        for f in findings
        if f["basis"] == "reviewer"
    }
    proposals = [
        proposal(
            i, v, include_text, inside, reviewer.get((i["evidence_id"], v["attribute"]))
        )
        for i in items
        for v in i["visual"]
        if v["verdict"] in ISSUES and not compliant_omission(v, block)
    ]
    flagged = (
        {p["evidence_id"] for p in proposals}
        | {key for key, _ in reviewer}
        | {
            i["evidence_id"]
            for i in items
            if any(v["verdict"] == "disputed" for v in i["visual"])
        }
    )
    return dict(
        items=[
            dict(
                evidence_id=i["evidence_id"],
                caption=i["caption"],
                visual=[
                    dict(
                        attribute=v["attribute"],
                        verdict=v["verdict"],
                        sources=v["sources"],
                        ai_disagreed=v["ai_disagreed"],
                        entries={
                            source: entry(obs, include_text)
                            for source, obs in v["observations"].items()
                        },
                    )
                    for v in i["visual"]
                ],
            )
            for i in items
        ],
        proposals=proposals,
        no_change=dict(
            evidence_ids=sorted(
                i["evidence_id"]
                for i in items
                if i["evidence_id"] and i["evidence_id"] not in flagged
            ),
            reason="No reviewed issue. Unreviewed images stay unknown.",
        ),
    )


def summary_text(audit):
    """(finding, test, criterion) for the advisor, matching what actually ran."""
    if audit["status"] != "audited":
        return (
            "The caption files could not be audited for this run.",
            "Confirm the run's training folder and caption extension.",
            "If the trainer read another source, these sidecars say nothing about training text.",
        )
    inv, text = audit["inventory"], audit["text_checks"]
    if not inv["images"]:
        return (
            "The training folder has no eligible image, so no caption file was audited.",
            "Confirm the run's training folder.",
            "An empty folder says nothing about the captions used for training. Keep captions unchanged.",
        )
    issue = any(inv[k] for k in inv if k != "images") or any(
        text[k] for k in TEXT_ISSUES
    )
    unseen = " Visual accuracy is unknown because no image has a reviewer observation."
    if issue:
        return (
            "Text checks found caption file issues." + unseen,
            "Privately open the affected caption files and confirm the trainer read them as written.",
            "Only an issue present in the files used for training is a correctable caption defect. Otherwise keep captions unchanged.",
        )
    if not text["trigger_known"]:
        return (
            "The trigger word is unknown, so trigger checks did not run." + unseen,
            "Confirm the run's trigger word, then repeat the text checks.",
            "Without trigger checks a caption set cannot be called clean. Keep captions unchanged.",
        )
    return (
        "Text checks found no caption file issue." + unseen,
        "Privately compare a small sample of images with their captions for clothing and hair.",
        "Propose edits only if a person confirms the same contradiction on at least two images. Otherwise keep captions unchanged.",
    )


def advisor_summary(folder, trigger, settings):
    """Aggregate block for review_sample_prompts(advisor=true). One finding, one check."""
    try:
        audit = audit_captions(folder, trigger, None, settings=settings)
    except OSError:
        audit = dict(
            status="unavailable",
            preprocessing=preprocessing(settings),
            visual_accuracy="unknown",
        )
    audit.pop("repeatable", None)
    audit["policy"] = dict(UNKNOWN)
    finding, test, criterion = summary_text(audit)
    pre = audit["preprocessing"]
    if pre["known_limits"]:
        finding += " Run settings change the training text or folder scope (preprocessing.known_limits), so these files are not all of it."
    elif pre["caption_source"] == "unknown":
        finding += " Run settings that could change the training text or folder scope are unknown."
    audit.update(
        finding=finding,
        check=dict(test=test, criterion=criterion, additional_renders=0),
    )
    return audit
