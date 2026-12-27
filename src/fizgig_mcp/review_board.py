"""What review_dataset knows about each picture while it joins the signals, and the plans a
person can run for one. A signal that says nothing about a picture leaves it unknown."""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .datasets import MEDIA_EXTS, is_mask
from .findings import finding, plan, proposal

# How much each signal moves a picture up the list. Facts about files and a person's verdict
# weigh more than a trainer's or a scan's estimate. An order for looking, not a quality score.
WEIGHTS = dict(
    caption_contradicts_picture=6,
    caption_missing=5,
    caption_empty=5,
    caption_unusable=5,
    identical_picture=5,
    excluded_by_trainer=4,
    loss_high_all_through=4,
    trigger_missing=3,
    look_outlier=3,
    near_duplicate=2,
    loss_high_early=2,
    caption_not_utf8=2,
    shared_name=2,
    loss_high_lately=1,
    caption_changed_in_run=1,
    no_mask=1,
)
OLD_CAPTION = (
    "The run first copies the old caption to backups/<experiment id>/ in the MCP's state folder "
    "(FIZGIG_STATE). Copy that file back by hand to undo."
)
NEW_CAPTION = (
    "This makes a new caption file. To undo, check that nobody edited it since and move it out "
    "of the folder by hand."
)
RESTORE = "plan_picture_restore with the experiment id of the removal moves it back."
MASKS_KEPT = (
    "Existing masks are kept. Undo by moving the new -masklabel files out by hand."
)


@dataclass
class Board:
    """What is known per picture while the signals are joined."""

    area: str  # the ds- handle every finding belongs to
    snap: object
    ext: str
    shared: frozenset  # pictures whose caption and mask another file shares
    findings: dict = field(default_factory=lambda: defaultdict(list))
    clean: dict = field(default_factory=lambda: defaultdict(set))
    missing: dict = field(default_factory=lambda: defaultdict(set))
    coverage: dict = field(default_factory=dict)

    @cached_property
    def by_id(self):
        return self.snap.by_id

    @cached_property
    def ids(self):
        return [p.id for p in self.snap.pictures]

    def cover(self, signal, state, why=None, **extra):
        self.coverage[signal] = dict(state=state, why=why, **extra)
        if state == "unknown":
            for image in self.ids:
                self.missing[image].add(signal)

    def settle(self, signal, unknown=()):
        """Pictures a measured signal found nothing about are clean; unknown ones stay so."""
        for image in self.ids:
            if image in unknown:
                self.missing[image].add(signal)
            else:
                self.clean[image].add(signal)

    def add(self, area, image, signal, action, plan=None, others=(), **kw):
        about = dict(scope="picture", dataset=self.area, images=[image])
        if others:
            about["others"] = list(others)
        row = finding(
            "review",
            signal,
            about,
            proposal=proposal(action, None if image in self.shared else plan),
            **kw,
        )
        self.findings[image].append(dict(row, weight=WEIGHTS[signal], area=area))
        return row

    # -- the plans a person can run

    def caption_plan(self, image):
        return plan(
            "plan_caption_edit",
            OLD_CAPTION if self.by_id[image].caption else NEW_CAPTION,
            dict(
                dataset=self.area,
                operation="set",
                images=[image],
                caption_ext=self.ext,
            ),
            ["texts"],
        )

    def removal_plan(self, image):
        arguments = dict(dataset=self.area, images=[image], caption_ext=self.ext)
        return plan("plan_picture_removal", RESTORE, arguments)

    def mask_plan(self):
        return plan("plan_masks", MASKS_KEPT, dict(dataset=self.area), ["kind"])


def shared_names(snap):
    """Pictures whose stem another picture, clip or recording also has, as Fizgig's plans refuse."""
    names = [p.name for p in snap.pictures] + [
        n
        for n in snap.others
        if Path(n).suffix.lower() in MEDIA_EXTS and not is_mask(n)
    ]
    stems = defaultdict(int)
    for name in names:
        stems[Path(name).stem.casefold()] += 1
    return frozenset(
        p.id for p in snap.pictures if stems[Path(p.name).stem.casefold()] > 1
    )
