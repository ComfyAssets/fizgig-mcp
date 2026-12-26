"""Score snapshots locally. Optional follow-up previews also check worker readiness."""

import io
from statistics import mean
from typing import Annotated

from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from . import adaptive
from .catalog import Handle
from .client import Problem
from .evidence import audit_sweep
from .explain import TEXT, explain
from .jobs import check
from .review import (
    Reviews,
    SaveReview,
    StaleReview,
    recalled,
    remember,
    review_targets,
    stale,
    target,
)
from .studio import shared_embedder

MAX_LIKENESS_LOSS = 3  # rank_variants' default per-seed ceiling, in points


def average(values):
    return round(mean(values), 4) if values and None not in values else None


def variant_score(label, changes, rows, seeds):
    scores = {}
    for role in ("trigger", "class"):
        subset = [x for x in rows if x["role"] == role]
        details = []
        for x in subset:
            metrics = x["metrics"]
            like = metrics.get("like", {}).get("delta")
            details.append(
                dict(
                    seed=x["seed"],
                    pair=x["pair"],
                    like_points=round(100 * like, 4) if like is not None else None,
                    **{
                        k: metrics.get(k, {}).get("delta")
                        for k in ("clip", "grid", "texture", "sat")
                    },
                )
            )
        scores[role] = details
    complete = all(
        sorted(x["seed"] for x in v) == sorted(seeds) for v in scores.values()
    )
    return dict(
        variant=label,
        overrides=changes,
        by_role=scores,
        complete=complete,
        likeness_delta=average([x["like_points"] for x in scores["trigger"]])
        if complete
        else None,
        bleed_delta=average([x["like_points"] for x in scores["class"]])
        if complete
        else None,
    )


def exclusion(score, available, max_likeness_loss=MAX_LIKENESS_LOSS):
    """Why rank_variants would exclude this variant score, or None if it ranks."""
    if not available:
        return "Unverified sweep"
    if None in (score["likeness_delta"], score["bleed_delta"]):
        return "Insufficient face evidence"
    if any(x["like_points"] < -max_likeness_loss for x in score["by_role"]["trigger"]):
        return "Exceeded likeness loss limit"
    if any(x["like_points"] >= 0 for x in score["by_role"]["class"]):
        return "Bleed did not decrease on every seed"
    return None


def explain_variant(score, available, max_likeness_loss=MAX_LIKENESS_LOSS):
    """What one variant's score means, by the same rules rank_variants excludes with."""
    if score["overrides"] and not any(score["overrides"].values()):
        return explain("sweep:diagnostic")
    reason = exclusion(score, available, max_likeness_loss)
    if reason:
        return explain(f"sweep:{reason}")
    likeness, bleed = score["likeness_delta"], score["bleed_delta"]
    if likeness - bleed <= 0:
        kind = "no_net_gain"
    else:
        kind = "improved" if len(score["by_role"]["trigger"]) > 1 else "one_seed"
    return explain(f"sweep:{kind}", likeness=likeness, bleed=bleed)


def explain_decision(decision):
    """What a follow-up decision means; empty for a broken or older record without a known reason."""
    kind = f"decision:{decision.get('reason') or decision.get('action')}"
    return {"decision_explanation": explain(kind)} if kind in TEXT else {}


def face_model(record):
    """The one face model behind every measured pair, or None if unknown or mixed."""
    return shared_embedder(
        [
            x["metrics"]
            for x in record["pairs"]
            if x["metrics"].get("like", {}).get("delta") is not None
        ]
    )


class Evaluation:
    def sweep_record(self, key):
        r = self.get_experiment(key)
        if r["plan"]["operation"] != "sweep":
            raise Problem("Choose a sweep experiment.")
        return r

    def reference_stamps(self, record):
        """Each training reference's file stamp; None where it cannot be read. Never raises."""
        found = []
        for h in record["plan"].get("references") or []:
            body = None
            if isinstance(h, str):
                try:
                    body = self.store.get("ref", h, optional=True)
                except Problem:
                    body = None
            found.append(body.get("stamp") if isinstance(body, dict) else None)
        return found

    def training_policy(self, plan):
        """Whether a sweep is scored on its run's three training photos.

        A legacy record without training_references qualifies when it names three
        reference handles scoped to its checkpoint. Never raises."""
        training = plan.get("training_references")
        if training is not None:
            return bool(training)
        refs = plan.get("references") or []
        if len(refs) != 3:
            return False
        for key in refs:
            body = None
            if isinstance(key, str):
                try:
                    body = self.store.get("ref", key, optional=True)
                except Problem:
                    body = None
            if not isinstance(body, dict) or body.get("checkpoint") != plan.get(
                "checkpoint"
            ):
                return False
        return True

    def ranking_available(self, record, damaged):
        """rank_variants' gate, shared with the cross_checkpoint exclusions."""
        return bool(
            self.training_policy(record["plan"])
            and record["state"] == "complete"
            and face_model(record)
            and not damaged
            and not record.get("evidence_issues")
        )

    def cross_check(self, current, reference_experiment, damaged):
        from .crosscheck import compare_sweeps  # crosscheck imports this module

        other = self.get_experiment(reference_experiment)
        if other["plan"].get("operation") != "sweep":
            return compare_sweeps(current, other, damaged)
        # An incomplete reference is refused; its pairs may be missing.
        other_damaged = 0
        if other["state"] == "complete":
            other, other_damaged, _ = audit_sweep(
                self.store, other, reference_experiment
            )
        # Stamps are read lazily, only once neither side is refused.
        return compare_sweeps(
            current,
            other,
            damaged,
            other_damaged,
            photos=lambda: (
                self.reference_stamps(current),
                self.reference_stamps(other),
            ),
            available=(
                self.ranking_available(current, damaged),
                self.ranking_available(other, other_damaged),
            ),
        )

    def score_experiment(
        self,
        experiment_id: Handle,
        reference_experiment: Handle | None = None,
        visual_reviews: Reviews | None = None,
        save_review: SaveReview | None = None,
    ):
        """Compare saved sweep pairs by prompt role and seed. Inspect comparison_grid or get_comparison before passing visual_reviews for each original/tweaked pair by visual_review.targets evidence ID. Saved decisions replay automatically. Supply save_review="new" or the current review_memory.revision to persist the full visual_reviews set locally. Only seeds accepted across every variant and role enter reviewed scores. Rankings and cross-checks stay raw. Likeness and bleed use 100 times the reference similarity delta. Optionally supply reference_experiment, a complete sweep on another checkpoint, for a cross_checkpoint block: per-seed deltas within each checkpoint, then current minus reference for variants matched by block strengths. Any mismatch is named; mismatched prompts, seeds, size, settings or face model make it inconclusive with a proposed matched plan. A plan_trigger_test experiment returns gates for bleed, likeness and overfitting per checkpoint instead, the verdict on any tested advice, and the status of its private feedback packet. There, visual_reviews judge one image each: accept means it follows the prompt."""
        check(
            save_review is None or visual_reviews is not None,
            "Saving requires visual_reviews.",
        )
        record = self.get_experiment(experiment_id)
        if record["plan"]["operation"] == "trigger_test":
            check(
                reference_experiment is None,
                "reference_experiment compares sweeps. Plan one trigger test with two checkpoints instead.",
            )
            return self.score_trigger(record, visual_reviews, save_review)
        record = self.sweep_record(experiment_id)
        votes, memory = recalled(self.store, record, visual_reviews)
        saved = memory["status"] == "saved"
        try:
            result = self._score_record(
                record, experiment_id, reference_experiment, votes, replay=saved
            )
        except StaleReview:
            if not saved:
                raise
            votes, memory = stale(memory)
            saved = False
            result = self._score_record(
                record, experiment_id, reference_experiment, None
            )
        for score in result["scores"]:
            score.update(explain_variant(score, result["ranking_available"]))
        if saved and not result["ranking_available"]:
            memory = dict(memory, status="unavailable")
        if save_review is not None:
            memory = remember(self.store, record, result["visual_review"], save_review)
        result["review_memory"] = memory
        return result

    def _score_record(
        self,
        record,
        experiment_id,
        reference_experiment,
        visual_reviews,
        *,
        replay=False,
    ):
        r, damaged, _ = audit_sweep(self.store, record, experiment_id)
        p = r["plan"]
        scores = [
            variant_score(
                label,
                changes,
                [x for x in r["pairs"] if x["variant"] == label],
                p["seeds"],
            )
            for label, changes in p["variants"].items()
        ]
        warnings = []
        if not self.training_policy(p):
            warnings.append(
                "Identity ranking requires the run's three training photos."
            )
        if not p["references"]:
            warnings.append("No scoring reference. Use the grid for visual review.")
        elif any(None in (s["likeness_delta"], s["bleed_delta"]) for s in scores):
            warnings.append(
                "Missing pairs or face measurements. Missing scores remain null."
            )
        if len(p["seeds"]) == 1:
            warnings.append("Only one seed. Repeat before selecting a winner.")
        if r["state"] != "complete":
            warnings.append("Incomplete sweep. Ranking withheld.")
        if r["evidence_issues"]:
            warnings.append("Sweep evidence failed validation. Ranking withheld.")
        if damaged:
            warnings.append(
                f"{damaged} snapshot(s) missing or corrupt. Ranking withheld."
            )
        measured = any(
            x["metrics"].get("like", {}).get("delta") is not None for x in r["pairs"]
        )
        if measured and not face_model(r):
            warnings.append("Unknown or different face models. Ranking withheld.")
        result = dict(
            experiment_id=experiment_id,
            state=r["state"],
            scores=scores,
            training_baseline=p.get("training_baseline"),
            ranking_available=self.ranking_available(r, damaged),
            damaged_snapshots=damaged,
            evidence_issues=r["evidence_issues"],
            warnings=warnings,
            units="Tweaked minus original. Higher triggered likeness and lower class bleed are preferred. Clip is percentage points. Grid, texture and saturation are raw changes. Review images for artifacts.",
        )
        if replay and not result["ranking_available"]:
            visual_reviews = None
        self._review_scores(result, r, visual_reviews)
        if reference_experiment is not None:
            result["cross_checkpoint"] = self.cross_check(
                r, reference_experiment, damaged
            )
        return result

    def _review_scores(self, result, r, visual_reviews):
        experiment_id = result["experiment_id"]
        p = r["plan"]
        targets = [
            target(
                experiment_id,
                x["pair"],
                ["unscored"]
                if x["metrics"].get("like", {}).get("delta") is None
                else [],
                pair=x["pair"],
                variant=x["variant"],
                seed=x["seed"],
                role=x["role"],
            )
            for x in r["pairs"]
        ]
        audit = review_targets(targets, visual_reviews, result["ranking_available"])
        accepted = [
            seed
            for seed in p["seeds"]
            if audit["available"]
            and all(t["eligible"] for t in targets if t["seed"] == seed)
        ]
        for t in targets:
            t["included"] = t["seed"] in accepted
        result["visual_review"] = audit
        result["reviewed"] = None
        if accepted:
            result["reviewed"] = dict(
                seeds=accepted,
                scores=[
                    variant_score(
                        label,
                        changes,
                        [
                            x
                            for x in r["pairs"]
                            if x["seed"] in accepted and x["variant"] == label
                        ],
                        accepted,
                    )
                    for label, changes in p["variants"].items()
                ],
            )

    def rank_variants(
        self,
        experiment_id: Handle,
        max_likeness_loss: Annotated[
            float, Field(ge=0, le=100, allow_inf_nan=False)
        ] = MAX_LIKENESS_LOSS,
        visual_reviews: Reviews | None = None,
        follow_up: adaptive.FollowUp | None = None,
    ):
        """Rank raw sweep results. Optionally pass visual_reviews from score_experiment and a follow_up budget to preview one eight-render held-out sweep. Use follow_up="assess" with fresh reviews on its child. Saves decisions locally. Omit follow_up to recover last_decision. Never launches or saves settings."""
        record = self.sweep_record(experiment_id)
        report = self._score_record(record, experiment_id, None, visual_reviews)
        ranking = []
        excluded, explanations = {}, {}
        for s in report["scores"]:
            label = s["variant"]
            available = report["ranking_available"]
            reason = exclusion(s, available, max_likeness_loss)
            meaning = explain_variant(s, available, max_likeness_loss)
            if reason:
                excluded[label] = reason
                explanations[label] = meaning
            else:
                ranking.append(
                    {
                        k: s[k]
                        for k in (
                            "variant",
                            "overrides",
                            "likeness_delta",
                            "bleed_delta",
                        )
                    }
                    | meaning
                )
        ranking.sort(key=lambda s: (s["bleed_delta"], -s["likeness_delta"]))
        last = None
        for i, s in enumerate(ranking, 1):
            key = s["bleed_delta"], s["likeness_delta"]
            if key != last:
                rank = i
            s["rank"] = rank
            s["separation_delta"] = round(s["likeness_delta"] - s["bleed_delta"], 4)
            if s["separation_delta"] <= 0:
                report["warnings"].append(
                    f"Variant {s['variant']} did not improve mean trigger separation over the original."
                )
            last = key
        result = dict(
            ranking=ranking,
            excluded=excluded,
            excluded_explanations=explanations,
            warnings=report["warnings"],
            max_likeness_loss=max_likeness_loss,
            summary="Lowest mean bleed delta first, then highest likeness delta. Inspect artifacts and prompt adherence before choosing."
            if ranking
            else "Keep baseline pending better evidence.",
        )

        if follow_up is not None:
            result["decision"] = adaptive.follow_up(
                self,
                record,
                report,
                follow_up,
                max_likeness_loss,
            )
            result.update(explain_decision(result["decision"]))
        elif previous := adaptive.recover_decision(self.store, experiment_id):
            result["last_decision"] = previous
            result.update(explain_decision(previous))
        return result

    def comparison_grid(
        self,
        experiment_id: Handle,
        seed: int,
        scene: str | None = None,
        candidate: int = 1,
    ):
        """Share a labeled PNG contact sheet with the model for one saved sweep seed, including original and variants. For a plan_trigger_test experiment also pass its scene, and candidate 2 for the second checkpoint."""
        record = self.get_experiment(experiment_id)
        if record["plan"]["operation"] == "trigger_test":
            rows, cols = self.trigger_grid(record, seed, scene, candidate)
            data = dict(seed=seed, scene=scene, candidate=candidate, rows=rows)
            return dict(data, state=record["state"]), [
                self.contact_sheet(rows, cols, seed)
            ]
        r, _, panes = audit_sweep(
            self.store, self.sweep_record(experiment_id), experiment_id
        )
        if r["evidence_issues"]:
            raise Problem("Sweep evidence failed validation. Check score_experiment.")
        p = r["plan"]
        if seed not in p["seeds"]:
            raise Problem("Choose a seed in the sweep.")
        legend, rows = [], []
        for role in ("trigger", "class"):
            found = [x for x in r["pairs"] if x["seed"] == seed and x["role"] == role]
            images = {x["variant"]: panes[x["pair"]][1] for x in found}
            if found:
                images["Original"] = panes[found[0]["pair"]][0]
            rows.append(dict(role=role, images=images))
            legend.append(
                dict(
                    role=role,
                    prompt=p[role + "_prompt"],
                    pairs={x["variant"]: x["pair"] for x in found},
                )
            )
        names = ["Original", *p["variants"]]
        return dict(seed=seed, rows=legend, variants=p["variants"], state=r["state"]), [
            self.contact_sheet(rows, names, seed)
        ]

    def contact_sheet(self, rows, columns, seed):
        """One PNG: a row per prompt role, a column per image."""
        tile = min(384, 1920 // len(columns))
        size = tile * len(columns), len(rows) * (tile + 38)
        canvas = Image.new("RGB", size, "#111823")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=16)
        for j, row in enumerate(rows):
            for i, label in enumerate(columns):
                left, top = i * tile, j * (tile + 38)
                draw.text(
                    (left + 8, top + 8),
                    f"{row['role'].title()}  /  {label}  /  {seed}",
                    fill="#b9dffc",
                    font=font,
                )
                h = row["images"].get(label)
                if not h:
                    draw.text((left + 12, top + 64), "Unavailable", font=font)
                    continue
                with Image.open(io.BytesIO(self.store.read_image(h))) as img:
                    img.thumbnail((tile - 6, tile - 6))
                    canvas.paste(
                        img,
                        (
                            left + (tile - img.width) // 2,
                            top + 38 + (tile - img.height) // 2,
                        ),
                    )
        out = io.BytesIO()
        canvas.save(out, "PNG")
        return out.getvalue()
