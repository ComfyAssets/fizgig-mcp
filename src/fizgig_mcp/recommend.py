"""Treat block advice as a hypothesis: check it against the evidence before anyone trusts it.

The Profiler advises from each group ALONE. What matters for a tweak is the group LEFT OUT of
the whole LoRA, because neighbouring blocks cover for each other. Nothing here renders.
"""

import html
import re

from .analysis import validate, verified_page
from .catalog import report_path, sha
from .explain import explain
from .jobs import check

NOISE = (
    0.10  # share of the LoRA's effect; Fizgig calls anything below seed-to-seed noise
)
NET_POINTS = 3  # the screen recommend_adjustments already applies
MIN_GAIN = 3  # points; below this Fizgig withholds shares (its 0.03 rule)
TOP = 3
TEST_TOOL = "plan_trigger_test"
TEST_RENDERS = 16
PREDICTED = (
    "bleed_cut_percent",
    "likeness_loss_percent",
    "likeness_loss_range_percent",
)

ABOUT_SAME = (-NOISE, NOISE)  # the report prints no number inside this band
WHOLE_PERCENT = r"([1-9]\d{1,3})%"  # anything under 10% is printed as "about the same"
BAR = r'<div class="bar"><i style="width:\d{1,3}%;background:#[0-9A-Fa-f]{3,8}"></i></div>'


def measured(kind, name):
    """One printed row, with its CSS class and its wording bound to the same measure."""
    return (
        rf'<span class="{kind}">{name} (?:drops by (?P<{kind}_drop>{WHOLE_PERCENT})</span>{BAR}'
        rf"|rises by (?P<{kind}_rise>{WHOLE_PERCENT})</span>|about the same</span>)"
    )


# The exact markup Fizgig writes for one left-out cell. Anything else is not guessed at.
CELL = re.compile(
    r'<div class="cell">(?:<img src="data:image/jpeg;base64,[A-Za-z0-9+/=]*">)?'
    r'<b>(?:<span style="color:#[0-9A-Fa-f]{3,8}">● </span>)?Without (?P<label>[^<>]+)</b>'
    rf'<div class="bars">(?:<span class="cc">Picture changes by \d{{1,4}}%</span>(?:{BAR})?)?'
    + measured("lc", "Likeness")
    + measured("bc", "Bleed")
    + "</div></div>"
)
LEAD = re.compile(
    r'<p class="lead">(?:[^<]|</?[bi]>){0,4000}</p><div class="grid">', re.S
)
CARD = '<div class="card"><h2>'
CARD_END = "</div></div>"


def percent(share):
    return None if share is None else round(100 * share, 1)


def label_claim(bleed_cut, likeness_loss, gain, problems):
    """Does leaving the blocks out cut bleed without costing likeness?"""
    result = dict(
        bleed_cut_percent=percent(bleed_cut),
        likeness_loss_percent=percent(likeness_loss),
        net_points=None,
    )

    def done(label, reason):
        return dict(result, label=label, reason=reason)

    values = (bleed_cut, likeness_loss, gain.get("trigger"), gain.get("class"))
    if None not in values:
        points = gain["class"] * bleed_cut - gain["trigger"] * likeness_loss
        result["net_points"] = round(100 * points, 2)
    if problems:
        return done("uncertain", "Evidence not trusted: " + " ".join(problems))
    if None in values:
        return done("uncertain", "Bleed or likeness was not measured.")
    if likeness_loss - bleed_cut >= NOISE:
        return done(
            "contradicted", "Leaving these blocks out costs more likeness than bleed."
        )
    if (
        bleed_cut >= NOISE
        and likeness_loss < NOISE
        and result["net_points"] >= NET_POINTS
    ):
        return done(
            "supported",
            "Leaving these blocks out cuts bleed and likeness stays within noise.",
        )
    return done(
        "uncertain", "The effect is within noise, or bleed and likeness fall together."
    )


def printed(share):
    """The (low, high) range a share has once the report has printed it."""
    if share is None:
        return None
    if abs(share) < NOISE:
        return ABOUT_SAME
    whole = (1 if share > 0 else -1) * int(f"{100 * abs(share):.0f}") / 100
    return whole, whole


def section(page, title):
    """What follows the one heading with this title, or None when it is not unique."""
    headings = re.findall(rf"<h2[^>]*>\s*{re.escape(title)}\s*</h2>", page, re.I)
    before, _, after = page.partition(f"{CARD}{title}</h2>")
    return after if len(headings) == 1 and before != page else None


def row_range(cell, kind):
    for way, sign in (("drop", 1), ("rise", -1)):
        if number := cell[f"{kind}_{way}"]:
            value = sign * int(number.removesuffix("%")) / 100
            return value, value
    return ABOUT_SAME


def left_out_rows(text):
    """{label: ranges} from one report section, or None if anything in it is unexpected."""
    start = LEAD.match(text or "")
    if not start:
        return None
    rows, at = {}, start.end()
    while cell := CELL.match(text, at):
        label = html.unescape(cell["label"])
        if label in rows:
            return None
        rows[label] = dict(
            likeness_loss=row_range(cell, "lc"), bleed_cut=row_range(cell, "bc")
        )
        at = cell.end()
    return rows if text.startswith(CARD_END + CARD, at) else None


def left_out_blocks(page, groups, labels):
    """Each single block left out, which Fizgig writes only into the HTML report.

    The rows count only when the same parser reproduces the sidecar's group numbers."""
    expected = {
        g["label"]: dict(
            likeness_loss=printed((g["left_out"].get("trigger") or {}).get("score")),
            bleed_cut=printed((g["left_out"].get("class") or {}).get("score")),
        )
        for g in groups
    }
    if not expected or len(expected) != len(groups):
        return None
    if left_out_rows(section(page, "Each group left out")) != expected:
        return None
    rows = left_out_rows(section(page, "Each block left out"))
    if not rows or not set(rows) <= set(labels):
        return None
    return {labels[name]: shares for name, shares in rows.items()}


def single_block_claim(shares, gain):
    """Supported only if it holds at the worst end of what the report's wording allows."""
    (cut, _), (like_low, like_high) = shares["bleed_cut"], shares["likeness_loss"]
    exact = like_low == like_high
    floor = None
    if None not in (gain.get("class"), gain.get("trigger")):
        floor = round(100 * (gain["class"] * cut - gain["trigger"] * like_high), 2)
    return dict(
        bleed_cut_percent=percent(cut),
        likeness_loss_percent=percent(like_low) if exact else None,
        likeness_loss_range_percent=[percent(like_low), percent(like_high)],
        net_points_floor=floor,
    ), bool(
        cut >= NOISE
        and (like_high < NOISE or not exact)  # the band itself stays below the limit
        and floor is not None
        and floor >= NET_POINTS
    )


def runs(blocks, order):
    """Split blocks into runs of neighbours in layout order."""
    found = []
    for block in sorted(blocks, key=order.index):
        if found and order.index(found[-1][-1]) + 1 == order.index(block):
            found[-1].append(block)
        else:
            found.append([block])
    return found


def share(row, original, changed):
    """The part of the LoRA's own effect that the change removes."""
    values = [row[k] for k in (original, changed, "base")]
    if None in values or values[0] - values[2] <= MIN_GAIN:
        return None
    return (values[0] - values[1]) / (values[0] - values[2])


def without_bleed(rows):
    """Scenes where the unchanged LoRA shows no bleed on any seed, so there is none to cut."""
    scenes = {}
    for r in rows:
        scores = r["plain"]
        clean = (
            None not in scores.values()
            and scores["original"] - scores["base"] <= MIN_GAIN
        )
        scenes.setdefault(r["scene"], []).append(clean)
    return [scene for scene, clean in scenes.items() if all(clean)]


def hypothesis_verdict(rows):
    """Confirmed or refuted only when every seed of a complete test agrees.

    Every scene must keep likeness. Only scenes that bleed can show a cut."""
    clean = without_bleed(rows)
    seeds = [
        dict(
            scene=r["scene"],
            seed=r["seed"],
            bleed_cut=share(r["plain"], "original", "changed"),
            likeness_loss=share(r["trigger"], "original", "changed"),
        )
        for r in rows
    ]
    bleeding = [s for s in seeds if s["scene"] not in clean]
    cuts = [s["bleed_cut"] for s in bleeding]
    losses = [s["likeness_loss"] for s in seeds]
    paired = [(s["likeness_loss"], s["bleed_cut"]) for s in bleeding]
    if len(bleeding) < 2 or None in cuts + losses:
        verdict, reason = (
            "inconclusive",
            "Needs two complete seeds with measurable bleed and likeness.",
        )
    elif all(c >= NOISE for c in cuts) and all(x < NOISE for x in losses):
        verdict, reason = "confirmed", "Every seed cut bleed and kept likeness."
    elif all(c < NOISE for c in cuts):
        verdict, reason = "refuted", "No seed cut bleed beyond noise."
    elif all(x - c >= NOISE for x, c in paired):
        verdict, reason = "refuted", "Every seed lost more likeness than bleed."
    else:
        verdict, reason = "inconclusive", "The seeds disagree or sit inside the noise."
    return dict(
        verdict=verdict,
        reason=reason,
        seeds=[
            dict(
                scene=s["scene"],
                seed=s["seed"],
                bleed_cut_percent=percent(s["bleed_cut"]),
                likeness_loss_percent=percent(s["likeness_loss"]),
            )
            for s in seeds
        ],
        scenes_without_bleed=clean,
        scope="This checkpoint and these scenes and seeds only.",
    )


def worth_testing(label, layout):
    return label != "contradicted" and layout.get("kind") == "stills"


class Recommendations:
    def recommendation_checks(
        self,
        checkpoint,
        candidates=(),
        *,
        info=None,
        context=None,
        digest_hex=None,
        page=None,
    ):
        """Label every block suggestion this checkpoint's profile leads to. No renders.

        single_block_data says whether the report's one-block results could be read."""
        path = self.resolve(checkpoint)
        fingerprint = sha(path) if digest_hex is None else digest_hex
        if info is None:
            info = self._profile_info(checkpoint, digest_hex=fingerprint)
        profile = info["profile"]
        if not profile["groups"]:
            return dict(checks=[], single_block_data="not_measured")
        gain = profile.get("gain") or {}
        if page is None:
            page = verified_page(
                report_path(self.api, path, info["family"]),
                path,
                digest_hex=fingerprint,
            )
        if context is None:
            context = self.context(info, digest_hex=fingerprint, page=page)
        problems = validate(context["report"], gain, context["trigger"] or "")
        parity = context["report_parity"]["status"]
        if parity != "matched":
            problems.insert(0, "The Profiler report and its data file do not match.")
        layout = self.layout(info["family"])
        blocks = [b for g in layout.get("groups") or [] for b in g["blocks"]]
        order = [b["id"] for b in blocks]
        found = [
            self.group_check(g, gain, problems, sources)
            for g, sources in suggested(profile["groups"], candidates)
            if g["blocks"] and set(g["blocks"]) <= set(order)
        ]
        names = [b.get("label") for b in blocks]
        status = "unavailable"
        if None not in names and len(set(names)) == len(names):
            labels = {b["label"]: b["id"] for b in blocks}
            singles = left_out_blocks(page, profile["groups"], labels)
            found += block_checks(
                singles or {}, profile["groups"], gain, problems, order
            )
            if singles:
                status = "read"
            elif page and "Each block left out" not in page:
                status = "not_measured"
        checks = [
            self.with_test(c, checkpoint, fingerprint)
            if parity != "mismatch"
            and c["claim"] == "cut_bleed"
            and worth_testing(c["label"], layout)
            else dict(c, test=None)
            for c in found
        ]
        checks = [dict(c, **explain(f"{c['claim']}:{c['label']}")) for c in checks]
        return dict(checks=checks, single_block_data=status)

    @staticmethod
    def group_check(group, gain, problems, sources):
        left = {
            k: (group["left_out"].get(k) or {}).get("score")
            for k in ("trigger", "class")
        }
        alone = {
            k: (group["alone"].get(k) or {}).get("score") for k in ("trigger", "class")
        }
        quiet = group["verdict"] == "quiet" and "profiler" in sources
        result = (
            quiet_claim(group, left, problems)
            if quiet
            else label_claim(left["class"], left["trigger"], gain, problems)
        )
        return dict(
            result,
            claim="no_visible_effect" if quiet else "cut_bleed",
            sources=sources,
            group=group["label"],
            blocks=group["blocks"],
            alone_bleed_percent=percent(alone["class"]),
            alone_likeness_percent=percent(alone["trigger"]),
            combination_measured=True,
        )

    def with_test(self, found, checkpoint, fingerprint):
        key = self.store.handle(
            "hyp",
            dict(
                checkpoint=checkpoint,
                source_sha256=fingerprint,
                blocks=found["blocks"],
                strength=0.0,
                label=found["label"],
                sources=found["sources"],
                predicted={k: found[k] for k in PREDICTED if k in found},
            ),
        )
        return dict(
            found,
            test=dict(
                tool=TEST_TOOL, arguments=dict(hypothesis=key), renders=TEST_RENDERS
            ),
        )

    def load_hypothesis(self, key):
        """A saved suggestion, only while its checkpoint file is unchanged."""
        saved = self.store.get("hyp", key)
        check(
            sha(self.resolve(saved["checkpoint"])) == saved["source_sha256"],
            "The checkpoint changed since this suggestion. Check it again.",
        )
        return dict(saved, id=key)


def suggested(groups, candidates):
    """[(group, sources)]: the Profiler's own advice and this MCP's screen, merged."""

    def alone(group):
        return (group["alone"].get("class") or {}).get("score") or 0

    advised = sorted(
        (g for g in groups if g["verdict"] == "bleed"), key=lambda g: -alone(g)
    )
    advised = advised[:TOP] + [g for g in groups if g["verdict"] == "quiet"]
    screened = [c["blocks"] for c in candidates[:TOP]]
    rows = []
    for g in groups:
        sources = [
            name
            for name, named in (
                ("profiler", any(g is a for a in advised)),
                ("recommend_adjustments", g["blocks"] in screened),
            )
            if named
        ]
        if sources:
            rows.append((g, sources))
    return rows


def quiet_claim(group, left, problems):
    """The Profiler says these blocks can go. Any real change when they do disproves it."""
    change = (group["left_out"].get("trigger") or {}).get("change")
    result = dict(
        bleed_cut_percent=percent(left["class"]),
        likeness_loss_percent=percent(left["trigger"]),
        picture_change_percent=percent(change),
        net_points=None,
    )
    if problems:
        reason = "Evidence not trusted: " + " ".join(problems)
        return dict(result, label="uncertain", reason=reason)
    if left["trigger"] is not None and left["trigger"] >= NOISE:
        return dict(
            result,
            label="contradicted",
            reason="Likeness falls when these blocks are left out.",
        )
    if None in (change, left["trigger"]) or change >= NOISE:
        return dict(
            result,
            label="uncertain",
            reason="The picture changes, or likeness was not measured.",
        )
    return dict(
        result, label="supported", reason="Picture and likeness stay within noise."
    )


def block_checks(singles, groups, gain, problems, order):
    """Runs of neighbouring blocks that each cut bleed alone. The run itself is unmeasured."""
    home = {b: g for g in groups for b in g["blocks"]}
    claims = {b: single_block_claim(x, gain) for b, x in singles.items() if b in order}
    good = [b for b, (_, supported) in claims.items() if supported]
    rows = []
    for blocks in runs(good, order):
        silent = [
            b
            for b in blocks
            if b not in home
            or ((home[b]["left_out"].get("class") or {}).get("score") or 0) < NOISE
        ]
        label = "uncertain" if problems or silent else "supported"
        reason = (
            "Evidence not trusted: " + " ".join(problems)
            if problems
            else "Leaving out the whole group around some of these blocks cut no bleed."
            if silent
            else "Leaving this block out cuts bleed and likeness does not fall beyond noise."
            if len(blocks) == 1
            else "Each block cuts bleed on its own. Together they were never measured."
        )
        rows.append(
            dict(
                claim="cut_bleed",
                label=label,
                reason=reason,
                sources=["single_blocks"],
                group=None,
                blocks=blocks,
                by_block=[dict(block=b, **claims[b][0]) for b in blocks],
                **(
                    {k: claims[blocks[0]][0][k] for k in PREDICTED}
                    if len(blocks) == 1
                    else dict(bleed_cut_percent=None, likeness_loss_percent=None)
                ),
                combination_measured=len(blocks) == 1,
            )
        )
    rows.sort(key=lambda r: -sum(b["bleed_cut_percent"] for b in r["by_block"]))
    return rows[:TOP]
