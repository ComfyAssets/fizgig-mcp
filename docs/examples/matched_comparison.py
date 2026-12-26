"""Offline example of compare_runs' matching rules. Every number is made up.

Run A was trained at rank 8 and run B at rank 16; nothing else is recorded as different. Both
rendered a couple prompt, a solo prompt and a prompt without trigger words on seeds 11 and 12,
but one of B's pictures is damaged and A has one extra seed. No Fizgig, ComfyUI, GPU or picture
is needed:

    uv run python docs/examples/matched_comparison.py
"""

import json

from fizgig_mcp.face_scoring import picture_row
from fizgig_mcp.matched_evidence import compare_evidence
from fizgig_mcp.run_compare import row_metrics
from fizgig_mcp.two_subject import THRESHOLDS

NAMES = ["Person1", "Person2"]
ROLES = {"P1": "both", "P2": "Person1", "P3": "none"}

# Per prompt and seed: each face found, as [similarity to Person1, similarity to Person2].
RUN_A = {
    ("P1", 11): [[0.62, 0.08], [0.05, 0.58]],
    ("P1", 12): [[0.58, 0.10], [0.07, 0.60]],
    ("P1", 13): [[0.60, 0.10], [0.07, 0.61]],
    ("P2", 11): [[0.64, 0.06]],
    ("P2", 12): [[0.60, 0.05]],
    ("P3", 11): [[0.05, 0.04]],
    ("P3", 12): [[0.08, 0.06]],
}
RUN_B = {
    ("P1", 11): [[0.71, 0.12], [0.09, 0.66]],
    ("P1", 12): [[0.69, 0.11], [0.10, 0.60]],
    ("P2", 11): [[0.70, 0.07]],
    ("P2", 12): "damaged",
    ("P3", 11): [[0.21, 0.09]],
    ("P3", 12): [[0.26, 0.12]],
}


def cell(prompt, seed, faces):
    role = ROLES[prompt]
    found = dict(
        key=(prompt, seed), prompt=prompt, label=None, seed=seed, role=role,
        state="ok", metrics={}, flags=[],
    )  # fmt: skip
    if faces == "damaged":
        return found | dict(state="damaged")
    row = picture_row(role, NAMES, faces, THRESHOLDS)
    return found | dict(metrics=row_metrics(row, role, NAMES), flags=row["flags"])


def side(faces, rank):
    return dict(
        training=dict(network="lora", rank=rank, learning_rate=2e-4, epoch=40, seed=42),
        dataset=dict(
            pictures={
                "picture-1": ("caption-1", None),
                "picture-2": ("caption-2", None),
            },
            fingerprint="made-up",
            copies=0,
            reasons=[],
        ),
        render=dict(width=1024, height=1024, strength=1.0, workflow="made-up"),
        evaluation=dict(face_model="adaface", **THRESHOLDS),
        cells=[cell(*key, value) for key, value in faces.items()],
    )


def example():
    return compare_evidence(side(RUN_A, rank=8), side(RUN_B, rank=16))


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
