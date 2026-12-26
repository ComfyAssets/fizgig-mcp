"""Offline example of a reader such as Curate: findings, a person's decisions, and undo.

Everything is made up. The reader matches the file to its own frozen dataset by content hash,
shows each finding on its item, and keeps the person's decisions in a list of its own. Nothing is
changed in the dataset: accepted findings are work for the next freeze.

    uv run python docs/examples/evaluation_review.py
"""

import hashlib
import json
from pathlib import Path

from fizgig_mcp.evaluation_file import (
    assign_items,
    finding_state,
    parse,
    understood,
)

FILE = Path(__file__).with_name("evaluation_fizgig.json")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# The reader's own frozen dataset: its item number -> (media, caption, mask) hashes. The caption
# of item 12 was edited after the training, and item 14 is new.
FROZEN = {
    11: (sha("picture 1"), sha("caption 1"), sha("mask 1")),
    12: (sha("picture 2"), sha("caption 2, edited"), sha("mask 2")),
    13: (sha("picture 3"), sha("caption 3"), None),
    14: (sha("picture 9"), sha("caption 9"), None),
}


class Review:
    """One evaluation's decisions. The dataset itself is never touched."""

    def __init__(self, evaluation, frozen):
        self.evaluation = evaluation
        self.findings = {f.id: f for f in evaluation.findings}
        self.dataset = evaluation.datasets[0]
        # Each item gets one of the reader's own, by all three hashes first.
        numbers = list(frozen)
        found = assign_items(self.dataset, list(frozen.values()))
        self.matches = {self.dataset.dataset: {i: s for i, (s, _) in found.items()}}
        self.own = {i: None if n is None else numbers[n] for i, (_, n) in found.items()}
        self.log = []  # every decision, newest last; undo takes the newest away

    def rows(self):
        """What a person sees for each finding."""
        return [
            dict(
                finding=f.id,
                signal=f.signal,
                items=[self.own[i] for i in f.about.items],
                state=finding_state(f, self.matches),
                proposal=understood(f.proposal),
                decision=self.decision(f.id),
            )
            for f in self.findings.values()
        ]

    def decision(self, finding):
        return next((d for f, d in reversed(self.log) if f == finding), None)

    def decide(self, finding, decision):
        if finding not in self.findings or decision not in ("accept", "decline"):
            raise ValueError("Unknown finding or decision")
        self.log.append((finding, decision))

    def undo(self):
        return self.log.pop() if self.log else None

    def next_freeze(self):
        """Accepted work on items that are still what the training was judged on. look_at and
        none change nothing by themselves."""
        return [
            {k: row[k] for k in ("finding", "items", "proposal")}
            for row in self.rows()
            if row["decision"] == "accept"
            and row["proposal"] not in ("look_at", "none")
            and row["state"] == "current"
        ]


def example():
    review = Review(parse(FILE.read_bytes()), FROZEN)
    ids = {f.signal: f.id for f in review.findings.values()}
    steps = [dict(step="opened", rows=review.rows())]
    review.decide(ids["no_mask"], "accept")
    review.decide(ids["loss_high_all_through"], "accept")
    review.decide(ids["caption_contradicts_picture"], "accept")
    steps.append(dict(step="three accepted", next_freeze=review.next_freeze()))
    review.decide(ids["no_mask"], "decline")
    steps.append(dict(step="mask declined", next_freeze=review.next_freeze()))
    review.undo()
    steps.append(dict(step="undone", next_freeze=review.next_freeze()))
    return dict(
        evaluation=review.evaluation.evaluation,
        not_measured=[
            m.check for m in review.evaluation.measured if m.state != "measured"
        ],
        steps=steps,
    )


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
