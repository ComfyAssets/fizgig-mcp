"""Classified run-log events. Every log line here is synthetic, in Fizgig 56dfb585's wording."""

import json
from datetime import datetime

import pytest
from dataset_fake import make_lab, private
from platform_marks import unreadable_files

from fizgig_mcp import training_log
from fizgig_mcp.training_log import classify

SECRET = "/data/secret-folder/zwxem-private.png"
BAR = "steps:  10%|#   | 5/50 [00:10<01:00,  1.20s/it, avr_loss=0.08, gn=0.01, lr=1.00e-04]"


def events(*lines):
    return classify([list(lines)])["events"]


def test_epoch_boundaries_and_previews():
    out = classify(
        [
            [
                "INFO:fizgig.dataset.image_dataset:epoch incremented: 0 -> 1",
                "INFO:fizgig.dataset.image_dataset:epoch incremented: 0 -> 1",
                "INFO:__main__:epoch 1/3  avr_loss=0.0858  step=10  1.20s/step",
                f"INFO:__main__:[sample] epoch 1: 5 preview(s) -> {SECRET}",
                BAR + "INFO:fizgig.dataset.image_dataset:epoch incremented: 1 -> 2",
                "INFO:__main__:[sample] epoch 2: previews handed to a helper",
            ]
        ]
    )
    assert out["epochs"] == dict(started=2, first=1, last=2, planned=3)
    assert out["events"]["previews"] == dict(count=2, epochs=[1, 2], outside_epochs=0)
    assert "secret" not in json.dumps(out)


def test_warnings_by_known_tag_only():
    out = classify(
        [
            [
                f"WARNING:fizgig.dataset.image_dataset:[clip] {SECRET}: too big",
                "INFO:x:epoch incremented: 3 -> 4",
                "WARNING:x:[loss-watch] epoch 4: image(s) confirmed STUCK: zwxem-7",
                "WARNING:x:[zwxem-private] hello",
                BAR + "WARNING:x:plain",
            ]
        ]
    )
    assert out["events"]["warnings"] == dict(count=4, epochs=[4], outside_epochs=1)
    assert out["warnings_by_source"] == {"clip": 1, "loss-watch": 1, "other": 2}
    assert "zwxem" not in json.dumps(out)


def test_out_of_memory_kinds():
    e = events(
        "INFO:x:epoch incremented: 1 -> 2",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB",
        "MemoryError",
        "[W123 CUDACachingAllocator.cpp:1] expandable_segments: memory mapping failed "
        "with OOM on device 0 while trying to map 1 bytes",
        "INFO:x:[sample override] active - 1 prompt(s), 'CUDA out of memory'",
        "✖ Training failed (exit code 1) - the GPU ran out of memory.",
        "↻ Out-of-memory recovery (1 of 3): carrying on - Continue, in 5 s.",
    )
    assert e["out_of_memory_gpu"] == dict(count=1, epochs=[2], outside_epochs=0)
    assert e["out_of_memory_ram"]["count"] == 1
    assert e["memory_pressure"]["count"] == 1
    assert e["memory_recovery"]["count"] == 1
    assert e["failed"]["count"] == 1


def test_killed_for_ram_without_any_message():
    e = events("✖ Training failed (exit code -9) - system memory (RAM) ran out.")
    assert e["out_of_memory_ram"]["count"] == 1 and e["failed"]["count"] == 1


def test_nonfinite_values():
    e = events(
        "INFO:x:epoch incremented: 0 -> 1",
        BAR.replace("avr_loss=0.08", "avr_loss=nan"),
        "INFO:__main__:epoch 1/9  avr_loss=nan  step=10",
        "INFO:x:[adaptive_lr] epoch 2: loss=inf (avg inf) lr=1.00e-04 wnorm_Δ=+1% | HOLD (x)",
        BAR.replace("gn=0.01", "gn=inf"),
        f"WARNING:x:NaN in latents for {SECRET} - replaced with 0",
        f"WARNING:x:NaN in text_encoder for {SECRET} — replaced with 0",
        "INFO:x:[sample override] active - 1 prompt(s), 'loss=nan banana'",
    )
    assert e["nonfinite_loss"] == dict(count=3, epochs=[1, 2], outside_epochs=0)
    assert e["nonfinite_gradient"]["count"] == 1
    assert e["nonfinite_cache"]["count"] == 2


def test_epoch_end_counts_when_the_start_line_was_dropped():
    # Fizgig drops a bar-sharing "epoch incremented" line within 60 s of the last bar.
    out = classify(
        [
            [
                "INFO:x:epoch incremented: 0 -> 1",
                "INFO:__main__:epoch 1/3  avr_loss=0.2  step=10",
                "INFO:__main__:epoch 2/3  avr_loss=0.1  step=20",
                "WARNING:x:[adaptive_lr] epoch 2: something odd",
            ]
        ]
    )
    assert out["epochs"]["started"] == 2 and out["epochs"]["last"] == 2


def test_instability_and_plateau():
    e = events(
        "INFO:x:[adaptive_lr] epoch 5: loss=0.5 (avg 0.4) lr=1e-4->5e-5 wnorm_Δ=+90% | "
        "REDUCE+ROLLBACK (stability: wnorm_Δ +90% > 50%)",
        "INFO:x:[adaptive_lr] epoch 6: loss=0.5 (avg 0.4) lr=5e-5 | HOLD (loss plateau, streak 1/2)",
        "INFO:x:[loss-watch] epoch 9: training has PLATEAUED — no image has improved",
    )
    assert e["instability"]["epochs"] == [5]
    assert e["plateau"]["epochs"] == [9]


def test_resume_errors_and_preview_failure():
    e = events(
        f"INFO:x:[resume] from {SECRET}: continuing at epoch 12/40",
        "ERROR:x:boom",
        "Traceback (most recent call last):",
        "WARNING:x:[previews] the epoch 13 preview failed (RuntimeError: x) - previews are off",
    )
    assert e["resume"]["epochs"] == [12]
    assert e["errors"]["count"] == 2 and e["preview_failed"]["epochs"] == [13]


@pytest.mark.parametrize(
    ("line", "outcome", "early"),
    [
        ("✔ Run complete.", "completed", False),
        ("■ Stopped during Training.", "stopped", True),
        ("⏸ Paused. Resume continues from the saved state.", "paused", True),
        ("✖ Training failed (exit code 1).", "failed", True),
        ("INFO:x:nothing", None, None),
    ],
)
def test_outcome_and_early_stop(line, outcome, early):
    out = classify(
        [["INFO:x:epoch incremented: 6 -> 7", "INFO:x:epoch 7/20  avr_loss=0.1", line]]
    )
    assert out["outcome"] == dict(
        state=outcome, stopped_early=early, last_epoch=7, planned_epochs=20
    )


def test_epoch_lists_are_bounded(monkeypatch):
    monkeypatch.setattr(training_log, "MAX_EPOCHS", 3)
    e = events(*(f"INFO:x:[sample] epoch {n}: 1 preview(s) -> x" for n in range(1, 9)))
    assert e["previews"] == dict(count=8, epochs=[6, 7, 8], outside_epochs=0)


def test_resumed_run_reads_several_logs():
    out = classify(
        [
            ["INFO:x:epoch incremented: 0 -> 1", "⏸ Paused. Resume continues"],
            ["WARNING:x:early", "INFO:x:epoch incremented: 1 -> 2", "✔ Run complete."],
        ]
    )
    assert out["outcome"]["state"] == "completed" and out["epochs"]["started"] == 2
    assert out["events"]["warnings"]["outside_epochs"] == 1


# -- which files belong to the run, through get_training_signals


@pytest.fixture
def logs(tmp_path, monkeypatch):
    f, w = make_lab(tmp_path, monkeypatch)
    (tmp_path / "src" / "fizgig").mkdir(parents=True)
    (tmp_path / "src" / "fizgig" / "face_utils.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("FIZGIG_SOURCE", str(tmp_path / "src"))
    monkeypatch.delenv("FIZGIG_PYTHON", raising=False)
    folder = tmp_path / "user_data" / "logs"
    folder.mkdir(parents=True)
    f.times = dict(started_at=1_700_000_000.4, ended_at=1_700_009_000.0)

    def write(at, *lines, lora="subject"):
        stamp = datetime.fromtimestamp(at).strftime("%Y-%m-%d_%H%M%S")
        path = folder / f"{stamp}_{lora}.log"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return f, w, write


def run_of(w):
    return w.list_runs()["runs"][-1]["run"]


def test_signals_carry_the_runs_own_events(logs):
    f, w, write = logs
    write(
        1_700_000_001,
        "INFO:x:epoch incremented: 0 -> 1",
        f"WARNING:x:[clip] {f.folder}/a.png",
    )
    write(1_700_005_000, "INFO:x:[resume] from x: continuing at epoch 2/9")
    write(1_699_990_000, "ERROR:x:an older run")
    write(1_700_020_000, "ERROR:x:a newer run")
    write(1_700_000_002, "ERROR:x:another name", lora="other")
    s = w.get_training_signals(run_of(w))
    log = s["log_events"]
    assert s["availability"]["log"] is True and log["logs_read"] == 2
    assert log["events"]["resume"]["epochs"] == [2]
    assert log["events"]["warnings"]["count"] == 1
    assert "errors" not in log["events"]
    private(f, s)
    assert "user_data" not in json.dumps(s) and ".log" not in json.dumps(s)


def test_a_same_named_runs_log_is_not_claimed(logs):
    f, w, write = logs
    write(1_700_000_001, "INFO:x:ok")
    write(1_700_004_001, "ERROR:x:the other run")
    other = f.run_record() | dict(id="run02", output_dir="/elsewhere")
    f.more_runs = [other | dict(started_at=1_700_004_000.0, ended_at=1_700_005_000.0)]
    log = w.get_training_signals(run_of(w))["log_events"]
    assert log["logs_read"] == 1 and "errors" not in log["events"]


def test_live_run_reads_its_open_log(logs):
    f, w, write = logs
    f.train_here()
    f.times["ended_at"] = None
    write(1_700_000_001, "INFO:x:epoch incremented: 2 -> 3")
    log = w.get_training_signals()["log_events"]
    assert log["epochs"]["last"] == 3 and log["outcome"]["state"] is None


def test_planned_epochs_come_from_the_settings_when_the_log_lacks_them(logs):
    f, w, write = logs
    f.times["values"] = dict(MAX_TRAIN_EPOCHS="64")
    write(
        1_700_000_001, "INFO:x:epoch incremented: 0 -> 1", "■ Stopped during Training."
    )
    log = w.get_training_signals(run_of(w))["log_events"]
    assert log["epochs"]["planned"] == log["outcome"]["planned_epochs"] == 64


def test_events_can_be_left_out(logs):
    f, w, write = logs
    write(1_700_000_001, "INFO:x:ok")
    assert "log_events" not in w.get_training_signals(run_of(w), events=False)


def test_missing_log_is_said_not_raised(logs, monkeypatch):
    f, w, write = logs
    s = w.get_training_signals(run_of(w))
    assert s["availability"]["log"] is False and "20 newest" in s["log_events"]["note"]
    monkeypatch.delenv("FIZGIG_SOURCE")
    s = w.get_training_signals(run_of(w))
    assert s["availability"]["log"] is False
    assert "FIZGIG_PYTHON" in s["log_events"]["note"]


def test_a_linked_log_is_not_read(logs):
    f, w, write = logs
    real = write(1_700_000_001, "ERROR:x:linked")
    real.rename(f.root / "elsewhere.log")
    real.symlink_to(f.root / "elsewhere.log")
    assert w.get_training_signals(run_of(w))["availability"]["log"] is False


def test_a_huge_log_keeps_its_end(logs, monkeypatch):
    f, w, write = logs
    monkeypatch.setattr(training_log, "LOG_LIMIT", 64)
    write(1_700_000_001, "ERROR:x:early", "x" * 200, "✔ Run complete.")
    log = w.get_training_signals(run_of(w))["log_events"]
    assert log["truncated"] is True and log["outcome"]["state"] == "completed"
    assert "errors" not in log["events"]


@unreadable_files
def test_unreadable_log_is_unavailable(logs):
    f, w, write = logs
    write(1_700_000_001, "ERROR:x:boom").chmod(0)
    assert w.get_training_signals(run_of(w))["availability"]["log"] is False


# -- the numbers from the loss log


def test_nan_loss_does_not_break_the_reply(logs):
    f, w, _ = logs
    f.epoch_means = [[10, 1, 0.5], [20, 2, float("nan")], [30, 3, float("inf")]]
    s = w.get_training_signals(run_of(w))
    json.dumps(s, allow_nan=False)
    assert s["loss"]["nonfinite_epochs"] == [2, 3]
    assert s["loss"]["epoch_mean"] == [[1, 0.5]]


def test_diverging_epochs_are_named(logs):
    f, w, _ = logs
    f.epoch_means = [
        [10 * e, e, v] for e, v in enumerate((0.5, 0.4, 0.41, 0.7, 0.9), 1)
    ]
    assert w.get_training_signals(run_of(w))["loss"]["diverging_epochs"] == [4, 5]
