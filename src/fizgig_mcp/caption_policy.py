"""Per-attribute caption policy: what captions should say about each attribute.

bind: the trigger should learn the attribute, so captions leave it out. A caption that names it
leaks it into the prompt instead (policy_leak).
describe: captions name it. A reviewer's omits verdict is a correctable policy_omission.
auto (default): describe it where reviewed images differ, leave it out where they agree. An
omission is flagged only when the reviewers' normalized observed phrases differ.

Policy findings come from reviewer verdicts. The text vocabulary is only a hint (basis
text_hint) and never decides a conclusion.
"""

from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .caption_files import mentions, norm

PolicyValue = Literal["bind", "describe", "auto"]
# Add a new attribute here and as a Policy field; the review page builds its picker from these.
PolicyAttribute = Literal["clothing", "hair"]
MIN_VALUES = 2
REPEAT = 2
LEAKING = ("matches", "contradicts")
NOTE = (
    "All {n} reviewed images show the same {a}. Captioning it alone gives limited prompt "
    "control over {a}; the dataset needs variety in {a} for that."
)
UNKNOWN = dict(
    status="unknown",
    reason="The caption policy is kept with the private review; the MCP cannot read it.",
)


class Policy(BaseModel):
    """One field per attribute, default auto.

    A new attribute (accessories, pose, expression, background, lighting, camera angle) is a
    new field defaulting to auto, so files written before it still load unchanged.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    clothing: PolicyValue = "auto"
    hair: PolicyValue = "auto"


POLICY_ATTRIBUTES = tuple(Policy.model_fields)
if set(POLICY_ATTRIBUTES) != set(PolicyAttribute.__args__):
    raise RuntimeError(
        "Policy fields and PolicyAttribute must name the same attributes."
    )


def policy_of(policy):
    """A Policy from None, a Policy or a mapping. ValueError for anything else."""
    if policy is None:
        return Policy()
    if isinstance(policy, Policy):
        return policy
    try:
        return Policy.model_validate(policy)
    except ValidationError:
        raise ValueError(
            "The caption policy maps "
            + ", ".join(POLICY_ATTRIBUTES)
            + " to bind, describe or auto."
        ) from None


def decisive(vote):
    """The observation that decided a vote: the human one when present. None if disputed."""
    if vote["verdict"] == "disputed":
        return None
    found = vote["observations"]
    return found.get("human") or next(iter(found.values()))


def value_of(obs):
    """What the image shows, from the reviewer's normalized phrases.

    None if not visible, or if visible but unlabelled (a matches verdict with no phrase).
    """
    if obs.verdict == "not_visible":
        return None
    if obs.observed:
        return tuple(sorted({norm(p) for p in obs.observed}))
    return (norm(obs.caption_phrase),) if obs.caption_phrase else None


def variation_of(values, unlabelled=0):
    """varies when two values differ; consistent only when every visible image has one value."""
    if len(set(values)) > 1:
        return "varies"
    if unlabelled or len(values) < MIN_VALUES:
        return "unknown"
    return "consistent"


def expected_of(policy, variation):
    if policy == "bind":
        return "omit"
    if policy == "describe":
        return "describe"
    return dict(varies="describe", consistent="omit", unknown="unknown")[variation]


def votes_for(items, attribute):
    """(item, vote, decisive observation) for every decided vote on one attribute."""
    for item in items:
        for vote in item["visual"]:
            if vote["attribute"] == attribute and (obs := decisive(vote)):
                yield item, vote, obs


def photo_variation(visible, human_only=False):
    """Count each photo once, however many files copy it.

    Copies that disagree leave only that photo unlabelled: it supplies no value, but still
    prevents "consistent". A copy without a phrase does not erase the value another copy has.
    """
    by_photo = defaultdict(set)
    for item, vote, obs in visible:
        if not human_only or "human" in vote["sources"]:
            by_photo[item["image_hash"]].add(value_of(obs))
    labels = [values - {None} for values in by_photo.values()]
    known = [value for found in labels if len(found) == 1 for value in found]
    settled = sum(
        len(values) == 1 and None not in values for values in by_photo.values()
    )
    return variation_of(known, len(by_photo) - settled)


def attribute_findings(items, attribute, policy):
    """(expected, variation, reviewed, findings, bound omissions) for one attribute.

    Under auto the variation is part of what makes an omission a finding, so an omission is
    human-confirmed only when the human-decided values alone vary.
    """
    decided = list(votes_for(items, attribute))
    visible = [row for row in decided if row[2].verdict != "not_visible"]
    variation = photo_variation(visible)
    expected = expected_of(policy, variation)
    confirmed_variation = (
        policy != "auto" or photo_variation(visible, human_only=True) == "varies"
    )
    findings, bound = [], 0
    for item, vote, obs in decided:
        human = "human" in vote["sources"]
        if policy == "bind" and (obs.caption_phrase or obs.verdict in LEAKING):
            findings.append(finding(item, "policy_leak", attribute, "reviewer", human))
        elif obs.verdict == "omits" and expected == "describe":
            findings.append(
                finding(
                    item,
                    "policy_omission",
                    attribute,
                    "reviewer",
                    human and confirmed_variation,
                )
            )
        elif obs.verdict == "omits" and policy == "bind":
            bound += 1
    if policy == "bind":
        leaked = {f["evidence_id"] for f in findings}
        findings += [
            finding(item, "policy_leak", attribute, "text_hint", False)
            for item in items
            if item["evidence_id"]
            and item["text"]
            and item["evidence_id"] not in leaked
            if mentions(item["text"], attribute)
        ]
    return expected, variation, len(visible), findings, bound


def finding(item, kind, attribute, basis, human):
    return dict(
        evidence_id=item["evidence_id"],
        finding=kind,
        attribute=attribute,
        basis=basis,
        human_confirmed=human,
    )


def tally(findings, kind):
    hits = [f for f in findings if f["finding"] == kind and f["basis"] == "reviewer"]
    return dict(
        images=len(hits), human_confirmed=sum(f["human_confirmed"] for f in hits)
    )


def status_of(expected, leaks, omissions):
    if leaks["images"] or leaks["text_hint"]:
        return "leak"
    if omissions["images"]:
        return "omission"
    return "unknown" if expected == "unknown" else "ok"


def independent_repeats(evidence, reviewed=None):
    """File coverage is separate from support by distinct image bytes."""
    found = defaultdict(lambda: (set(), set()))
    for issue, attribute, image, confirmed in evidence:
        images, humans = found[(issue, attribute)]
        images.add(image)
        if confirmed:
            humans.add(image)
    result = []
    for (issue, attribute), (images, humans) in sorted(found.items()):
        if len(images) < REPEAT:
            continue
        row = dict(
            issue=issue,
            attribute=attribute,
            images=len(images),
            human_confirmed=len(humans),
            status="repeatable"
            if len(humans) >= REPEAT
            else "needs_human_confirmation",
        )
        if reviewed is not None:
            row["share"] = round(len(images) / len(reviewed[attribute]), 3)
        result.append(row)
    return result


def repeated(findings, items):
    hashes = {i["evidence_id"]: i["image_hash"] for i in items}
    return independent_repeats(
        (f["finding"], f["attribute"], hashes[f["evidence_id"]], f["human_confirmed"])
        for f in findings
        if f["basis"] == "reviewer"
    )


def evaluate(items, policy, text_mentions):
    """(policy block, per-image findings). text_mentions counts captions using the vocabulary."""
    attributes, notes, every = {}, [], []
    for attribute in POLICY_ATTRIBUTES:
        chosen = getattr(policy, attribute)
        expected, variation, reviewed, found, bound = attribute_findings(
            items, attribute, chosen
        )
        leaks = dict(
            tally(found, "policy_leak"),
            text_hint=text_mentions.get(attribute, 0) if chosen == "bind" else 0,
        )
        omissions = tally(found, "policy_omission")
        note = (
            NOTE.format(n=reviewed, a=attribute) if variation == "consistent" else None
        )
        if note:
            notes.append(note)
        attributes[attribute] = dict(
            policy=chosen,
            expected=expected,
            variation=variation,
            reviewed=reviewed,
            leaks=leaks,
            omissions=omissions,
            policy_consistent_omissions=bound,
            status=status_of(expected, leaks, omissions),
            note=note,
        )
        every += found
    block = dict(attributes=attributes, repeatable=repeated(every, items), notes=notes)
    return block, every


def is_bound(vote, policy):
    return (
        vote["attribute"] in POLICY_ATTRIBUTES
        and getattr(policy, vote["attribute"]) == "bind"
    )


def compliant_omission(vote, block):
    """An omission the bind policy asks for: no proposal and no repeat."""
    return (
        vote["verdict"] == "possible_omission"
        and block["attributes"].get(vote["attribute"], {}).get("expected") == "omit"
    )


def bound_issue(vote, policy):
    """A visual issue on a bound attribute. The policy block reports it (as a leak or a
    policy-consistent omission), so it is not also an ordinary repeat."""
    return vote["verdict"] != "consistent" and is_bound(vote, policy)


def has_findings(block):
    """Reviewer findings only: the text hint never decides a conclusion."""
    return any(
        a["leaks"]["images"] or a["omissions"]["images"]
        for a in block["attributes"].values()
    )
