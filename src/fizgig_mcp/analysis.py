"""Interpret Fizgig v2 profile evidence. No inference or automatic launches."""

import html
import re

from .catalog import Handle, report_path, sha
from .client import Problem


def report_parity(page, profile):
    """Compare only UI fields known at 80b90f5. Missing markup stays unverified."""
    checks = {}
    for percent in (95, 99):
        rank = profile["rank_for"].get(f"0.{percent}")
        match = re.search(
            rf'Rank holding {percent}%</div><div class="big">([0-9]{{1,8}})</div>', page
        )
        if match and rank is not None:
            checks[f"rank_{percent}"] = int(match[1]) == rank
    expected = [(g["verdict"], g["label"]) for g in profile["groups"]]
    if expected:
        groups = re.findall(
            r'<div class="cell tag-([a-zA-Z0-9_-]+)">(?:<img [^>]*>)?<b>Only ([^<]+)</b>',
            page,
        )
        if groups:
            checks["group_labels_and_roles"] = [
                (tag, html.unescape(label)) for tag, label in groups
            ] == expected
    required = 3 if expected else 2
    status = (
        "mismatch"
        if False in checks.values()
        else "matched"
        if len(checks) == required
        else "unverified"
    )
    return dict(status=status, checks=checks)


def verified_page(report, path, *, digest_hex=None):
    """The HTML report's text, or an empty string unless it names this exact file."""
    if (
        report.is_symlink()
        or not report.is_file()
        or report.stat().st_size > 32 * 1024**2
    ):
        return ""
    page = report.read_text(encoding="utf-8", errors="replace")
    expected = sha(path) if digest_hex is None else digest_hex
    named = f'<meta name="fizgig-lora-hash" content="{expected}">' in page
    return page if named else ""


def report_context(report, path, profile, *, digest_hex=None, page=None):
    if page is None:
        page = verified_page(report, path, digest_hex=digest_hex)
    if not page:
        return {}, report_parity("", profile)
    parity = report_parity(page, profile)
    prompt = re.search(
        r">Prompt: ([^<]{1,2048}?) · (\d+) seed\(s\) · (\d+)×(\d+)\.", page
    )
    plain = re.search(r"<h2>Bleed check: “([^<]{1,2048})”</h2>", page)
    if not prompt:
        return {}, parity
    return dict(
        prompt=html.unescape(prompt[1]),
        class_prompt=html.unescape(plain[1]) if plain else None,
        seed_count=int(prompt[2]),
        width=int(prompt[3]),
        height=int(prompt[4]),
    ), parity


def normalize(text):
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def validate(context, gain, trigger):
    warnings = []
    prompt = context.get("prompt", "")
    plain = context.get("class_prompt") or ""
    if not prompt or not plain:
        warnings.append("Missing verified trigger or plain prompt.")
    if plain and (
        plain.strip().casefold() == prompt.strip().casefold()
        or re.search(r"\b(of|a|an|the)\s*(?:[,.;]|$)", plain, re.I)
    ):
        warnings.append(
            "Plain prompt appears incomplete or identical. Use a class noun in both prompts."
        )
    if not trigger:
        warnings.append("Trigger metadata missing. Verify the token manually.")
    elif prompt:
        token = re.compile(r"(?<!\w)" + re.escape(trigger) + r"(?!\w)", re.I)
        if not token.search(prompt) or token.search(plain):
            warnings.append("Trigger should occur only in the trigger prompt.")
        elif normalize(token.sub("", prompt)) != normalize(plain):
            warnings.append(
                "Prompt content differs beyond the trigger. Check the control."
            )
    if any(gain.get(k) is None for k in ("trigger", "class")):
        warnings.append(
            "Missing identity measurements. Check photos and face detection."
        )
    elif min(gain["trigger"], gain["class"]) <= 0.03:
        warnings.append("Fizgig suppresses relative scores at gains of 0.03 or less.")
    if context.get("seed_count") == 1:
        warnings.append("Single seed. Retest on other seeds.")
    return warnings


def removal(group, gain, key):
    fraction = (group["left_out"].get(key) or {}).get("score")
    if fraction is None or gain.get(key) is None:
        return None
    return round(-100 * gain[key] * fraction, 3)


class ProfileTools:
    def validate_profile(self, checkpoint: Handle):
        """Check hash-matched prompts, trigger metadata, face evidence and locally approved references. Photos are never returned."""
        info = self.get_profile(checkpoint=checkpoint)
        return self.context(info)

    def _profile_info(self, checkpoint, *, digest_hex=None):
        info = self.lora_facts(checkpoint, digest_hex=digest_hex)[0]
        if not info["existing_profile"]:
            raise Problem(info.get("warning", "No matching profile found."))
        return dict(
            checkpoint=checkpoint,
            family=info["family"],
            profile=info["existing_profile"],
            provenance="SHA-256 matched",
        )

    def context(self, info, *, digest_hex=None, page=None):
        p = self.resolve(info["checkpoint"])
        profile = info["profile"]
        context, parity = report_context(
            report_path(self.api, p, info["family"]),
            p,
            profile,
            digest_hex=digest_hex,
            page=page,
        )
        meta = self.api("metadata", path=str(p))["meta"] or {}
        trigger = str(
            meta.get("modelspec.trigger_phrase") or meta.get("ss_trigger_word") or ""
        ).strip()[:256]
        gallery = self.gallery(info["checkpoint"])
        available = set(gallery.values()) | {p for p in self.photos if p.is_file()}
        warnings = (
            validate(context, profile.get("gain") or {}, trigger)
            if profile["profile_kind"] == "rendered"
            else ["Weights only. No rendered evidence."]
        )
        if parity["status"] == "mismatch":
            warnings.append(
                "Profiler HTML and JSON disagree. Withholding adjustment suggestions and comparisons."
            )
        if not available:
            warnings.append("No approved scoring reference for new Studio sweeps.")
        if not profile["groups"]:
            warnings.append("No measured block groups.")
        return dict(
            checkpoint=info["checkpoint"],
            family=info["family"],
            trigger=trigger or None,
            report=context,
            report_parity=parity,
            warnings=warnings,
            approved_prefill_references=list(gallery),
            gallery_selection_count=len(gallery),
            available_reference_count=len(available),
            reference_note="Prefill reflects current gallery selections. The report does not identify original photos.",
        )

    def _analyze_profile(self, checkpoint, *, digest_hex=None, info=None, page=None):
        info = info or self._profile_info(checkpoint, digest_hex=digest_hex)
        p = info["profile"]
        gain = p.get("gain") or {}
        rows = []
        for g in p["groups"]:
            rows.append(
                dict(
                    group=g["label"],
                    blocks=g["blocks"],
                    role=g["verdict"],
                    likeness_delta=removal(g, gain, "trigger"),
                    bleed_delta=removal(g, gain, "class"),
                    alone_change=(g["alone"].get("trigger") or {}).get("change"),
                    removal_change=(g["left_out"].get("trigger") or {}).get("change"),
                )
            )
        return dict(
            **self.context(info, digest_hex=digest_hex, page=page),
            rank_for=p["rank_for"],
            gain_points={
                k: round(v * 100, 3) if v is not None else None for k, v in gain.items()
            },
            groups=rows,
            interpretation="Roles come from Fizgig. Quiet groups may be redundant. Negative removal deltas mean lower scores. Changes are relative image distances. Small effects may be noise. Groups interact.",
        )

    def analyze_profile(self, checkpoint: Handle):
        """Explain group roles and estimated score-point changes on complete removal. Null means unavailable."""
        return self._analyze_profile(checkpoint)

    def _recommend_adjustments(self, checkpoint, *, digest_hex=None, page=None):
        path = self.resolve(checkpoint)
        fingerprint = sha(path) if digest_hex is None else digest_hex
        info = self._profile_info(checkpoint, digest_hex=fingerprint)
        if page is None:
            page = verified_page(
                report_path(self.api, path, info["family"]),
                path,
                digest_hex=fingerprint,
            )
        a = self._analyze_profile(
            checkpoint, digest_hex=fingerprint, info=info, page=page
        )
        if a["report_parity"]["status"] == "mismatch":
            return dict(
                checkpoint=checkpoint,
                warnings=a["warnings"],
                candidates=[],
                variants=[],
                **self.recommendation_checks(
                    checkpoint,
                    info=info,
                    context=a,
                    digest_hex=fingerprint,
                    page=page,
                ),
                rationale="Check the conflicting Profiler report and sidecar before tuning.",
            )
        layout = self.layout(a["family"]) if a["groups"] else {}
        ids = {b["id"] for g in layout.get("groups", []) for b in g["blocks"]}
        candidates = []
        for row in a["groups"]:
            like, bleed = row["likeness_delta"], row["bleed_delta"]
            if (
                None in (like, bleed)
                or not row["blocks"]
                or not set(row["blocks"]) <= ids
            ):
                continue
            if bleed < 0 and like - bleed >= 3 and layout["kind"] == "stills":
                candidates.append(dict(**row, advantage=round(like - bleed, 3)))
        candidates.sort(key=lambda x: -x["advantage"])
        advice = self.recommendation_checks(
            checkpoint,
            candidates,
            info=info,
            context=a,
            digest_hex=fingerprint,
            page=page,
        )
        checks = advice["checks"]
        # The same blocks can have several checks: one contradiction is enough to leave them.
        checked = [c["blocks"] for c in checks]
        contradicted = [c["blocks"] for c in checks if c["label"] == "contradicted"]
        usable = [
            c
            for c in candidates
            if c["blocks"] in checked and c["blocks"] not in contradicted
        ]
        variants = (
            [{k: v for k in usable[0]["blocks"]} for v in (0.9, 0.8, 0.7)]
            if usable
            else []
        )
        return dict(
            checkpoint=checkpoint,
            warnings=a["warnings"],
            candidates=candidates,
            variants=variants,
            **advice,
            rationale="Screen for at least 3 points more bleed reduction than likeness loss on removal. This heuristic cannot predict intermediate strengths. Retest against matched controls."
            if variants
            else "No supported group cleared the 3-point screen with paired scores. Keep the original.",
        )

    def recommend_adjustments(self, checkpoint: Handle):
        """Suggest a conservative bleed-reduction sweep from leave-one-group-out evidence, and check every block suggestion, the Profiler's own included, against what happens when those blocks are left out. Each entry in checks is supported, contradicted or uncertain, with its numbers and the cheapest confirming test. No renders."""
        return self._recommend_adjustments(checkpoint)

    def compare_profiles(self, first: Handle, second: Handle):
        """Compare two profiled checkpoints. Report confounds and second-minus-first gain differences."""
        if first == second:
            raise Problem("Choose distinct checkpoints.")
        a, b = [self.analyze_profile(x) for x in (first, second)]
        matching = bool(
            a["report"]
            and a["report"] == b["report"]
            and a["family"] == b["family"]
            and a["trigger"] == b["trigger"]
        )
        parity_mismatch = [
            name
            for name, x in (("first", a), ("second", b))
            if x["report_parity"]["status"] == "mismatch"
        ]
        same = matching and not parity_mismatch
        delta = {}
        for key in ("trigger", "class"):
            x, y = a["gain_points"].get(key), b["gain_points"].get(key)
            delta[key] = round(y - x, 3) if same and None not in (x, y) else None
        caveat = "Descriptive only. Verify base, seeds, face model and photos independently. Mismatched prompts, family or dimensions suppress deltas."
        if parity_mismatch:
            caveat += f" Deltas withheld: Profiler HTML and JSON disagree for {' and '.join(parity_mismatch)}."
        return dict(
            first=a,
            second=b,
            matching_report_settings=matching,
            parity_mismatch=parity_mismatch,
            gain_delta_points=delta,
            caveat=caveat,
        )
