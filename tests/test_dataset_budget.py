"""Every dataset write that backs files up shows the backup size and refuses at the preview
when it would exceed the remaining FIZGIG_STORAGE_MB budget."""

import pytest
from dataset_fake import finish, make_lab, writes

from fizgig_mcp.client import Problem
from fizgig_mcp.datasets import image_id

IDS = [image_id(f"{s}.png") for s in "abc"]


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def look_scan(w):
    return w.plan_dataset_screen("current", "scan", checks=["look"], baselines=IDS)


PLANS = {
    "masks": lambda w: w.plan_masks("current", kind="person", overwrite=True),
    "captions": lambda w: w.plan_caption_edit(
        "current", "replace", find="red jacket", replace="blue coat"
    ),
    "look": look_scan,
}


def ready(f, w, name):
    if name == "look":
        finish(w, look_scan(w)["plan_id"])
    if name == "masks":
        assert any(f.folder.glob("*-masklabel.png"))


@pytest.mark.parametrize("name", list(PLANS))
def test_preview_shows_the_backup_size(ds, name):
    f, w = ds
    ready(f, w, name)
    plan = PLANS[name](w)
    assert plan["backup_mb"] > 0


@pytest.mark.parametrize("name", list(PLANS))
def test_preview_refuses_a_backup_over_the_budget(ds, name):
    f, w = ds
    ready(f, w, name)
    before = len(writes(f))
    w.store.limit = 1
    with pytest.raises(Problem, match="budget"):
        PLANS[name](w)
    assert len(writes(f)) == before


def test_the_budget_counts_earlier_backups(ds):
    f, w = ds
    plan = PLANS["captions"](w)
    used = w.store.root / "backups" / "old"
    used.mkdir(parents=True)
    (used / "x").write_bytes(b"x" * 1000)
    w.store.limit = 1000
    with pytest.raises(Problem, match="budget"):
        PLANS["captions"](w)
    assert plan["backup_mb"] > 0
