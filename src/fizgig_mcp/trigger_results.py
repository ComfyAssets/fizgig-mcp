"""Read a finished trigger test: verified scores, image verdicts, gates and the next choice."""

from statistics import mean

from .catalog import sha
from .client import Problem
from .evidence import audit_trigger
from .explain import explain
from .flexibility import (
    BLEED,
    FLEXIBLE,
    GROUP,
    UNSCORED,
    VARIED,
    composition,
    quality,
    variety,
    worsening,
)
from .jobs import check
from .packet import Item, ask, following_verdict
from .recommend import hypothesis_verdict
from .review import StaleReview, recalled, remember, review_targets, stale, target
from .studio import shared_embedder
from .trigger_score import (
    LIFT_LIMIT,
    MARGIN,
    VARIETY_WARNING,
    choose_epoch,
    epochs_ordered,
    following,
    judge,
    overall,
)
from .trigger_test import BASE, chosen_scenes

ORIGINAL = "original"
VERDICTS = {"accept": "follows", "exclude": "misses", "unreviewed": "unreviewed"}
UNITS = (
    "Similarity points, 100 times the mean over three training photos. Separation is triggered minus "
    "plain. Plain lift is plain minus the base control, which sets every block to 0. Quality numbers are "
    "changes from the base of the same seed; blown_pixels_percent is not prompt adherence, and patch_grid "
    "is weak evidence for models Fizgig has no grid size for. Variety compares picture layout across seeds."
)


def plain_prompt(case, candidate):
    """The scene text without the trigger, so a packet never shows the trigger."""
    return case["prompt"].removeprefix(candidate["trigger"] + ", ")


class Panes:
    """Verified images by (candidate, scene, seed, role, image). Broken scenes are left out.

    gaps holds every planned (candidate, scene, seed) without a complete, intact set of images."""

    def __init__(self, store, record):
        self.plan = record["plan"]
        self.store = store
        rows, self.issues, hashes = audit_trigger(store, record)
        planned = [(c["candidate"], c["scene"], c["seed"]) for c in self.plan["cases"]]
        blamed = {(*i["cell"], i["seed"]) for i in self.issues}
        stray = bool(blamed - set(planned))
        self.cells, names, gaps = {}, {}, blamed & set(planned)
        for case, place in zip(self.plan["cases"], planned, strict=True):
            row = rows.get(tuple(case[k] for k in KEYS))
            if row is None:
                gaps.add(place)
                continue
            names.setdefault(place, set()).update(hashes[row["pair"]])
            spot = (*place, case["role"])
            sides = (("baseline", ORIGINAL), ("tweaked", case["variant"]))
            for n, (side, image) in enumerate(sides):
                self.cells[(*spot, image)] = dict(
                    sha256=hashes[row["pair"]][n],
                    metrics={
                        k: (row["metrics"].get(k) or {}).get(side)
                        for k in ("like", "sat", "clip", "texture", "grid")
                    },
                    case=case,
                )
        all_names = set().union(*names.values(), set())
        bad = {n for n in all_names if not store.intact(store.root / (n + ".png"), n)}
        self.damaged = len(bad)
        if bad:
            gaps |= {p for p, found in names.items() if found & bad}
        broken = {place[:2] for place in gaps}
        self.cells = {k: v for k, v in self.cells.items() if k[:2] not in broken}
        self.unfinished = sorted({scene for _, scene in broken})
        self.gaps = [p for p in dict.fromkeys(planned) if p in gaps]
        # Only a complete run has passed the checks made after its last render.
        state = record["state"]
        self.unproven = [f"run {state}"] if state != "complete" else []
        if stray:
            self.unproven.append("unexplained saved images")
        self.embedder = shared_embedder(
            [r["metrics"] for k, r in rows.items() if k[1] != GROUP]
        )
        # The group scene runs last, so a run can stop with everything that counts done.
        self.only_group_open = (
            state == "partial"
            and bool(self.gaps)
            and all(scene == GROUP for _, scene, _ in self.gaps)
        )
        self.issues = [{k: v for k, v in i.items() if k != "cell"} for i in self.issues]
        self.thumbs = {}

    def missing(self, candidate=None):
        """What a verdict needs and the record does not prove, for one checkpoint or all.

        The group scene is report only, so group_missing names its gaps instead."""
        return self.unproven + [
            f"scene {scene}, seed {seed}"
            for index, scene, seed in self.gaps
            if scene != GROUP and candidate in (None, index)
        ]

    def group_missing(self):
        seeds = dict.fromkeys(seed for _, scene, seed in self.gaps if scene == GROUP)
        return [f"scene {GROUP}, seed {seed}" for seed in seeds]

    def points(self, *place):
        cell = self.cells.get(place)
        value = cell and cell["metrics"]["like"]
        if value is None or self.embedder is None:
            return None
        return round(100 * value, 3)

    def changes(self, candidate, image):
        """{(scene, seed): quality of the triggered image minus its base control}."""
        found = {}
        for key, cell in self.cells.items():
            if key[0] != candidate or key[3] != "trigger" or key[4] != image:
                continue
            if key[1] == GROUP:
                continue
            base = self.cells[(*key[:4], BASE)]["metrics"]
            found[key[1:3]] = {
                k: None if None in (v, base[k]) else v - base[k]
                for k, v in cell["metrics"].items()
                if k != "like"
            }
        return found

    def layout(self, *place):
        name = self.cells[place]["sha256"]
        if name not in self.thumbs:
            self.thumbs[name] = composition(self.store.read_image(name))
        return self.thumbs[name]


KEYS = ("candidate", "scene", "seed", "role", "variant")


def difference(a, b):
    return None if None in (a, b) else round(a - b, 3)


def bleed_rows(panes, candidate, scene, image):
    rows = []
    for seed in panes.plan["seeds"]:
        at = (candidate, scene, seed)
        triggered = panes.points(*at, "trigger", image)
        plain = panes.points(*at, "class", image)
        base = panes.points(*at, "class", BASE)
        rows.append(
            dict(
                seed=seed,
                triggered=triggered,
                plain=plain,
                base=base,
                separation=difference(triggered, plain),
                plain_lift=difference(plain, base),
            )
        )
    return rows


def likeness(panes, candidate, image, info):
    """Triggered likeness per scene, and the training photos' p25 when it is comparable."""
    baseline = info.get("training_baseline") or {}
    spread = baseline.get("training_range")
    same_model = panes.embedder and baseline.get("embedder") == panes.embedder
    by_scene = {}
    for scene in panes.plan["scenes"]:
        if scene in UNSCORED or scene == GROUP:
            continue
        values = [
            panes.points(candidate, scene, seed, "trigger", image)
            for seed in panes.plan["seeds"]
        ]
        by_scene[scene] = None if None in values else round(mean(values), 3)
    seeds = [
        dict(
            scene=scene,
            seed=seed,
            points=panes.points(candidate, scene, seed, "trigger", image),
        )
        for scene in BLEED
        if scene in panes.plan["scenes"]
        for seed in panes.plan["seeds"]
    ]
    points = [s["points"] for s in seeds]
    return dict(
        p25=spread["p25"] if spread and same_model else None,
        mean=round(mean(points), 3) if points and None not in points else None,
        seeds=seeds,
        by_scene=by_scene,
    )


class TriggerResults:
    def score_trigger(self, record, visual_reviews, save_review):
        panes = Panes(self.store, record)
        if panes.only_group_open and self.sources_intact(panes.plan):
            panes.unproven.remove("run partial")
        votes, memory = recalled(self.store, record, visual_reviews)
        targets = self.image_targets(record, panes)
        try:
            audit = review_targets(targets, votes, bool(targets))
        except StaleReview:
            if memory["status"] != "saved":
                raise
            votes, memory = stale(memory)
            audit = review_targets(targets, None, bool(targets))
        if save_review is not None:
            memory = remember(self.store, record, audit, save_review)
        running = record["state"] in ("submitted", "running")
        places, status, answers = self.asked(record, panes, running)
        judged = self.verdicts(panes, audit, places, answers)
        candidates = [
            self.candidate_result(panes, n, judged)
            for n in range(len(panes.plan["candidates"]))
        ]
        self.compare_quality(panes, candidates)
        result = dict(
            experiment_id=record["experiment_id"],
            state=record["state"],
            purpose=panes.plan["purpose"],
            candidates=candidates,
            choice=self.choice(panes, candidates) if len(candidates) == 2 else None,
            base_control_matches=self.same_base(panes),
            hypothesis=self.advice_verdict(panes),
            group=group_report(
                *self.asked(record, panes, running, group=True), panes.group_missing()
            )
            if GROUP in panes.plan["scenes"]
            else None,
            unfinished_scenes=panes.unfinished,
            evidence_issues=panes.issues,
            damaged_snapshots=panes.damaged,
            feedback=status,
            visual_review=audit,
            review_memory=memory,
            units=UNITS,
        )
        return result

    def sources_intact(self, plan):
        """The check a run makes after its last render, for one that stopped in the group scene."""
        try:
            return all(
                sha(self.resolve(c["checkpoint"])) == c["source_sha256"]
                for c in plan["candidates"]
            )
        except (OSError, Problem):
            return False

    @staticmethod
    def images_to_judge(plan):
        """Acceptance judges one LoRA. Screening judges the original and every variant."""
        if plan["purpose"] == "accept":
            return [plan["judged"], BASE]
        return [ORIGINAL, *(v for v in plan["variants"] if v != BASE), BASE]

    def image_targets(self, record, panes):
        wanted = self.images_to_judge(panes.plan)
        return [
            target(
                record["experiment_id"],
                cell["sha256"],
                [],
                candidate=key[0] + 1,
                scene=key[1],
                seed=key[2],
                image=key[4],
            )
            for key, cell in panes.cells.items()
            if key[1] in FLEXIBLE and key[4] in wanted
        ]

    def asked(self, record, panes, running, group=False):
        """(places, public status, answers) of one packet: prompt following, or the group scene."""
        if running:
            return {}, dict(status="not_ready"), {}
        places = self.packet_places(panes, group)
        status, answers = ask(
            self.store, record["experiment_id"], places.values(), group
        )
        return places, status, answers

    def packet_places(self, panes, group):
        """{place: Item} for every image a person should see in that packet."""
        wanted = self.images_to_judge(panes.plan)
        found = {}
        for key, cell in panes.cells.items():
            if key[4] not in wanted or key[1] in BLEED or (key[1] == GROUP) != group:
                continue
            info = panes.plan["candidates"][key[0]]
            found[key] = Item(
                kind="group" if group else "following",
                sha256=cell["sha256"],
                prompt="" if group else plain_prompt(cell["case"], info),
            )
        return found

    @staticmethod
    def verdicts(panes, audit, places, answers):
        """{place: (verdict, judge)}. A person's submitted answers outrank any review.

        Only the packet proves a person answered; a review that claims so is just reported."""
        sources = {v["source"] for v in audit["visual_reviews"]}
        reviewer = "ai" if sources <= {"ai"} else "reported_human"
        found = {}
        for t in audit["targets"]:
            place = t["candidate"] - 1, t["scene"], t["seed"], "trigger", t["image"]
            if answers:
                found[place] = following_verdict(answers[places[place]]), "person"
            elif panes.plan["purpose"] == "accept":
                found[place] = "unreviewed", None
            else:
                found[place] = VERDICTS.get(t["status"], "unclear"), reviewer
        for case in panes.plan["cases"]:  # a planned image that is gone was not judged
            if case["scene"] in FLEXIBLE:
                place = tuple(case[k] for k in ("candidate", "scene", "seed", "role"))
                for image in TriggerResults.images_to_judge(panes.plan):
                    found.setdefault((*place, image), ("unreviewed", None))
        return found

    def candidate_result(self, panes, index, judged):
        plan = panes.plan
        info = plan["candidates"][index]
        names = [ORIGINAL, *(v for v in plan["variants"] if v != BASE)]
        return dict(
            candidate=index + 1,
            checkpoint=info["checkpoint"],
            epoch=info["epoch"],
            criteria=info["criteria"],
            configurations=[
                self.configuration(panes, index, info, name, judged) for name in names
            ],
        )

    def configuration(self, panes, index, info, image, judged):
        plan, rules = panes.plan, info["criteria"]
        gates, bleed = {}, {}
        for scene in chosen_scenes(list(BLEED), plan["class_word"]):
            rows = (
                bleed_rows(panes, index, scene, image)
                if scene in plan["scenes"]
                else []
            )
            lift = judge(
                [r["plain_lift"] for r in rows], LIFT_LIMIT, above=False, margin=MARGIN
            )
            apart = judge(
                [r["separation"] for r in rows],
                rules["separation_min"],
                above=True,
                margin=MARGIN,
            )
            gates[f"plain_lift:{scene}"] = lift if rows else "not_tested"
            gates[f"separation:{scene}"] = apart if rows else "not_tested"
            if rows:
                bleed[scene] = dict(seeds=rows, plain_lift=lift, separation=apart)
        like = likeness(panes, index, image, info)
        accepting = plan["purpose"] == "accept"
        if accepting:
            gates["likeness"] = (
                "unavailable"
                if like["p25"] is None
                else judge(
                    [s["points"] for s in like["seeds"]],
                    like["p25"],
                    above=True,
                    margin=0,
                )
            )
        over = self.overfitting(panes, index, image, judged)
        if rules["overfitting_gates"]:
            gates["prompt_following"] = over["following"]["status"]
        missing = panes.missing(index)
        verdict, unsettled = overall(gates, missing)
        judged_now = accepting and image == plan["judged"]
        warnings, explained = variety_warnings(over["variety"])
        return dict(
            name=image,
            overrides={} if image == ORIGINAL else plan["variants"][image],
            judged_for_acceptance=judged_now,
            verdict=verdict,
            **explain_verdict(verdict, missing, judged_now),
            open=unsettled,
            missing=missing,
            gates=gates,
            gate_explanations=explain_gates(gates),
            bleed=bleed,
            likeness=like,
            overfitting=over,
            warnings=warnings,
            warning_explanations=explained,
        )

    @staticmethod
    def overfitting(panes, index, image, judged):
        seeds = panes.plan["seeds"]
        rows, judges = [], set()
        for (candidate, scene, seed, role, name), (verdict, judge_) in judged.items():
            if candidate != index or name != image:
                continue
            base, _ = judged[(candidate, scene, seed, role, BASE)]
            rows.append(dict(scene=scene, seed=seed, verdict=verdict, base=base))
            judges.add(judge_)
        result = following(rows)
        done = result["status"] != "not_judged"
        scenes = [
            [
                [panes.layout(index, s, seed, "trigger", name) for seed in seeds]
                for name in (image, BASE)
            ]
            for s in panes.plan["scenes"]
            if s in VARIED
            and all((index, s, seed, "trigger", BASE) in panes.cells for seed in seeds)
        ]
        return dict(
            following=result,
            judged_by=judges.pop() if done and len(judges) == 1 else None,
            variety=variety(scenes),
            quality=quality(list(panes.changes(index, image).values())),
        )

    @staticmethod
    def compare_quality(panes, candidates):
        """Only two epochs of one run can show quality getting worse with training."""
        if len(candidates) != 2 or not epochs_ordered(panes.plan["candidates"]):
            return
        early, late = sorted(candidates, key=lambda c: c["epoch"])
        worse = worsening(
            *(panes.changes(c["candidate"] - 1, ORIGINAL) for c in (early, late))
        )
        if worse:
            late["configurations"][0]["warnings"].append(
                "Further from the base than the earlier epoch in every matched image: "
                + ", ".join(worse)
                + "."
            )
            late["configurations"][0]["warning_explanations"].append(
                explain("warning:worse_than_earlier")
            )

    def choice(self, panes, candidates):
        plan = panes.plan
        stamps = [self.reference_stamps(dict(plan=c)) for c in plan["candidates"]]
        comparable = bool(
            panes.embedder
            and len(stamps) == 2
            and len(stamps[0]) == len(stamps[1]) == 3
            and all(x is not None for s in stamps for x in s)
            and sorted(stamps[0]) == sorted(stamps[1])
        )
        rows = [
            dict(
                candidate=c["candidate"],
                epoch=c["epoch"],
                verdict=c["configurations"][0]["verdict"],
                likeness={
                    (s["scene"], s["seed"]): s["points"]
                    for s in c["configurations"][0]["likeness"]["seeds"]
                },
                complete=not c["configurations"][0]["missing"],
            )
            for c in candidates
        ]
        chosen = choose_epoch(
            rows, comparable=comparable, ordered=epochs_ordered(plan["candidates"])
        )
        if chosen["candidate"] is None:
            return dict(chosen, **explain("choice:none"))
        if chosen["provisional"]:
            return dict(chosen, **explain("choice:provisional"))
        return dict(chosen, **explain("choice:settled"))

    @staticmethod
    def same_base(panes):
        """Identical plain base images across two checkpoints show that settings really match."""
        if len(panes.plan["candidates"]) != 2:
            return None
        sides = [
            {
                k[1:]: c["sha256"]
                for k, c in panes.cells.items()
                if k[0] == n and k[3] == "class" and k[4] == BASE
            }
            for n in (0, 1)
        ]
        shared = sides[0].keys() & sides[1].keys()
        return all(sides[0][k] == sides[1][k] for k in shared) if shared else None

    @staticmethod
    def advice_verdict(panes):
        saved = panes.plan.get("hypothesis")
        if not saved:
            return None
        rows = []
        for scene in BLEED:
            if scene not in panes.plan["scenes"]:
                continue
            for seed in panes.plan["seeds"]:
                rows.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        **{
                            name: {
                                key: panes.points(0, scene, seed, role, image)
                                for key, image in (
                                    ("original", ORIGINAL),
                                    ("changed", "A"),
                                    ("base", BASE),
                                )
                            }
                            for name, role in (
                                ("plain", "class"),
                                ("trigger", "trigger"),
                            )
                        },
                    )
                )
        found = hypothesis_verdict(rows)
        if panes.missing():
            found.update(
                verdict="inconclusive",
                reason="The test did not finish with every planned image intact.",
            )
        return dict(
            found,
            **explain(f"hypothesis:{found['verdict']}"),
            **{k: saved[k] for k in ("id", "blocks", "strength", "label", "predicted")},
        )

    def trigger_grid(self, record, seed, scene, candidate):
        """(rows, columns) of one scene: every image by role, the base control last."""
        panes = Panes(self.store, record)
        plan = panes.plan
        check(scene in plan["scenes"], "Choose one of the test's scenes.")
        check(seed in plan["seeds"], "Choose a seed in the test.")
        check(
            1 <= candidate <= len(plan["candidates"]),
            "Choose one of the test's checkpoints, counted from 1.",
        )
        columns = [ORIGINAL, *(v for v in plan["variants"] if v != BASE), BASE]
        rows = []
        for role in ("trigger", "class"):
            cells = {
                name: panes.cells[(candidate - 1, scene, seed, role, name)]
                for name in columns
                if (candidate - 1, scene, seed, role, name) in panes.cells
            }
            if cells:
                rows.append(
                    dict(
                        role=role,
                        prompt=next(iter(cells.values()))["case"]["prompt"],
                        images={k: c["sha256"] for k, c in cells.items()},
                    )
                )
        check(rows, "This scene has no complete, intact images.")
        return rows, columns


def explain_verdict(verdict, missing, accepting):
    """What one configuration's verdict means. Only a judged acceptance run can be accepted."""
    if verdict == "inconclusive" and missing:
        return explain("trigger:unfinished")
    if verdict == "pass" and accepting:
        return explain("trigger:accepted")
    return explain(f"trigger:{verdict}")


def explain_gates(gates):
    """One explanation per rule that did not pass. Gate names are rule or rule:scene."""
    found = {}
    for gate, state in gates.items():
        if state == "pass":
            continue
        rule, _, scene = gate.partition(":")
        kind = f"{rule}:fail" if state == "fail" else f"gate:{state}"
        found[gate] = explain(kind, scene=scene)
    return found


def variety_warnings(found):
    """(warnings, their explanations)."""
    if found is None or found["excess"] <= VARIETY_WARNING:
        return [], []
    return [
        "Seeds share one composition more than the base does, a possible sign of overfitting. Not calibrated."
    ], [explain("warning:same_layout")]


def group_report(places, status, answers, missing):
    """What a person counted in the group images. Never part of a verdict."""
    return dict(
        report_only=True,
        complete=not missing,
        missing=missing,
        note="The scorer reads one face, so only a person's count is shown.",
        **explain("group:report"),
        feedback=status,
        images=[
            dict(
                candidate=key[0] + 1,
                seed=key[2],
                role=key[3],
                image=key[4],
                look_like_subject=answers[item][0] if item in answers else None,
            )
            for key, item in places.items()
        ],
    )
