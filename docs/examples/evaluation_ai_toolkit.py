"""Offline example: an evaluation file for a made-up AI Toolkit run.

It shows that the format needs no Fizgig. The run folder is invented here, in the layout AI
Toolkit is known for: a job configuration and numbered LoRA files. No real run was read, so what
AI Toolkit measures is written as unknown, not as impossible. Without a trainer's records only the
files themselves can be judged: missing and empty captions.

    uv run python docs/examples/evaluation_ai_toolkit.py
"""

import json
import re
import tempfile
from pathlib import Path

from fizgig_mcp.catalog import sha
from fizgig_mcp.datasets import snapshot
from fizgig_mcp.evaluation_build import (
    capabilities,
    convert_all,
    describe,
    evaluation,
    measured_checks,
)
from fizgig_mcp.public_values import SETTINGS, one_of
from fizgig_mcp.review_board import Board, shared_names
from fizgig_mcp.review_candidates import add_captions, add_names, ranked

UNREAD = "This example does not read it from an AI Toolkit run."
STEP = re.compile(r"_(\d{9})\.safetensors$")


def made_up_run(root):
    """Returns the job's output folder. Every name and value is invented."""
    photos, output = root / "photos", root / "output" / "made-up-person"
    photos.mkdir()
    output.mkdir(parents=True)
    for name, caption in (("one", "zxq, a person"), ("two", ""), ("three", None)):
        (photos / f"{name}.png").write_bytes(b"made-up picture " + name.encode())
        if caption is not None:
            (photos / f"{name}.txt").write_text(caption, "utf-8")
    for step in (500, 1000):
        path = output / f"made-up-person_{step:09d}.safetensors"
        path.write_bytes(b"made-up lora %d" % step)
    process = dict(
        type="sd_trainer",
        trigger_word="zxq",
        network=dict(type="lora", linear=16, linear_alpha=16),
        datasets=[dict(folder_path=str(photos), caption_ext="txt")],
        train=dict(steps=1000, lr=0.0001, optimizer="adamw8bit", batch_size=1),
        model=dict(arch="made_up", name_or_path=str(root / "base.safetensors")),
        sample=dict(seed=42, prompts=["zxq at the beach"]),
    )
    job = dict(job="extension", config=dict(name="made-up-person", process=[process]))
    (output / "config.json").write_text(json.dumps(job), "utf-8")
    return output


def checkpoints(output):
    found = sorted(output.glob("*.safetensors"))
    steps = [int(m[1]) if (m := STEP.search(p.name)) else None for p in found]
    return [
        dict(
            checkpoint=f"c{n}",
            name=None if step is None else f"step {step}",
            sha256=sha(path),
            epoch=None,
            step=step,
        )
        for n, (path, step) in enumerate(zip(found, steps, strict=True), 1)
    ]


def evaluate(output, **fixed):
    """The evaluation of one run folder. fixed: id, time and version of the example."""
    job = json.loads((output / "config.json").read_text("utf-8"))
    process = job["config"]["process"][0]
    train, network = process["train"], process["network"]
    source, key = process["datasets"][0], "d1"
    snap = snapshot(Path(source["folder_path"]), "." + source["caption_ext"])
    board = Board(key, snap, snap.ext, shared_names(snap))
    add_names(board)
    board.cover("names", "measured")
    add_captions(board, None, False)
    described = describe(snap, key)
    findings = convert_all(ranked(board), [], key, described.numbers)
    saved = checkpoints(output)
    return evaluation(
        **fixed,
        can_measure=capabilities(dict(names=True, captions=True)),
        measured=[
            dict(m, why=UNREAD) if m["state"] == "unknown" else m
            for m in measured_checks(board, key, described.numbers, findings)
        ],
        datasets=[described.dataset],
        datasets_complete=len(process["datasets"]) == 1,
        run=dict(
            id="run-1",
            trainer=dict(
                name="AI Toolkit", version=None, commit=None, changed_locally=None
            ),
            family=one_of(process["model"]["arch"], {"made_up"}),
            state=None,
            started_at=None,
            seed=None,  # the job names a seed for its samples only
            epochs_done=None,
            epochs_planned=None,
            steps_done=max((c["step"] or 0 for c in saved), default=None),
            steps_planned=train["steps"],
            settings=dict(
                network=one_of(network["type"], SETTINGS["network"]),
                rank=network["linear"],
                alpha=network["linear_alpha"],
                learning_rate=train["lr"],
                optimizer=one_of(train["optimizer"], SETTINGS["optimizer"]),
                batch=train["batch_size"],
            ),
        ),
        checkpoints=saved,
        findings=findings,
        scores=[],
    )


def example():
    fixed = dict(tool="example", version="1", at="2026-12-24T12:00:00Z", key="a" * 32)
    with tempfile.TemporaryDirectory() as folder:
        found = evaluate(made_up_run(Path(folder).resolve()), **fixed).model_dump()
    for dataset in found["datasets"]:
        dataset["hashed_at"] = fixed["at"]
    return found


if __name__ == "__main__":
    print(json.dumps(example(), indent=2))
