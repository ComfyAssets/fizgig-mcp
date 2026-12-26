"""Outputs that rest on Fizgig training previews carry the preview-quality block. Synthetic only."""

import test_royale
from test_royale import finish, plan

from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import SnapshotReader

tour = test_royale.tour

KREA = dict(FAMILY_TURBO_STRENGTH="0.7", SAMPLE_STEPS="10", SAMPLE_CFG_SCALE="1.0")
PLAIN = dict(FAMILY_TURBO_STRENGTH="0", SAMPLE_STEPS="30", SAMPLE_CFG_SCALE="4")


def with_values(tour, monkeypatch, values):
    f, w, run = tour
    real = w.api

    def request(route, *args, **kwargs):
        out = real(route, *args, **kwargs)
        if route == "runs":
            out["runs"][0]["values"] = {**out["runs"][0]["values"], **values}
        return out

    monkeypatch.setattr(w, "api", request)
    return f, w, run, w.list_checkpoints(run)["items"][0]["checkpoint"]


def test_sample_review_carries_the_turbo_block(tour, monkeypatch):
    f, w, run, ck = with_values(tour, monkeypatch, KREA)
    out = w.review_sample_prompts(ck)
    q = out["preview_quality"]
    assert (q["turbo"], q["turbo_strength"], q["steps"], q["cfg"]) == (
        True,
        0.7,
        10,
        1.0,
    )
    assert q["conclusive"] is False
    assert "Turbo" in out["interpretation"]


def test_sample_review_unknown_turbo_is_inconclusive(tour):
    f, w, run = tour
    ck = w.list_checkpoints(run)["items"][0]["checkpoint"]
    q = w.review_sample_prompts(ck)["preview_quality"]
    assert q["turbo"] is None and q["conclusive"] is False


def test_advisor_trend_is_downgraded_on_turbo_previews(tour, monkeypatch):
    f, w, run, ck = with_values(tour, monkeypatch, KREA)
    r = finish(w, plan(w, run)["plan_id"])
    out = w.review_sample_prompts(ck, advisor=True)
    cal = out["observations"]["calibration"]
    assert cal["preview_quality"]["turbo"] is True
    assert cal["trend"]["needs_full_quality_check"] is True
    finding = out["interpretation"][0]
    assert finding["status"] == "needs_full_quality_check"
    assert finding["finding"].startswith("Needs a full-quality check")
    assert "cannot establish reliable trigger control" in finding["finding"]
    assert finding["experiment_ids"] == [r["experiment_id"]]
    assert any("Turbo" in c for c in out["confounds"])
    signal = next(
        s for s in out["experiment_summary"]["signals"] if s["source"] == "previews"
    )
    assert signal["needs_full_quality_check"] is True
    assert signal["finding"].startswith("Needs a full-quality check")


def test_advisor_full_quality_previews_keep_the_finding(tour, monkeypatch):
    f, w, run, ck = with_values(tour, monkeypatch, PLAIN)
    finish(w, plan(w, run)["plan_id"])
    out = w.review_sample_prompts(ck, advisor=True)
    cal = out["observations"]["calibration"]
    assert cal["preview_quality"]["conclusive"] is True
    assert cal["trend"]["needs_full_quality_check"] is False
    finding = out["interpretation"][0]
    assert finding["finding"].startswith("Triggered preview likeness rose")
    assert "status" not in finding
    assert not any("Turbo LoRA" in c for c in out["confounds"])


def test_advisor_unknown_turbo_is_downgraded(tour):
    f, w, run = tour
    ck = w.list_checkpoints(run)["items"][0]["checkpoint"]
    finish(w, plan(w, run)["plan_id"])
    out = w.review_sample_prompts(ck, advisor=True)
    assert out["observations"]["calibration"]["preview_quality"]["turbo"] is None
    assert out["interpretation"][0]["status"] == "needs_full_quality_check"


def test_saved_only_advisor_reports_unknown_preview_quality(tour):
    f, w, run = tour
    ck = w.list_checkpoints(run)["items"][0]["checkpoint"]
    finish(w, plan(w, run)["plan_id"])
    reader = Workbench(w.client, SnapshotReader(w.client.url))
    out = reader.review_sample_prompts(ck, advisor=True, saved_only=True)
    q = out["observations"]["calibration"]["preview_quality"]
    assert q["turbo"] is None and q["conclusive"] is False
