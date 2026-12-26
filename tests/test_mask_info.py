"""get_mask_info: mask coverage per folder, as counts and opaque ids (Fizgig 56dfb585 masks/info)."""

import json

import pytest
from dataset_fake import make_lab, private


@pytest.fixture
def ds(tmp_path, monkeypatch):
    return make_lab(tmp_path, monkeypatch)


def add(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")


def by_role(reply):
    return {row["role"]: row for row in reply["folders"]}


def test_top_folder_counts_match_fizgig(ds):
    f, w = ds
    r = w.get_mask_info("current")
    [top] = r["folders"]
    assert top["folder"] == "top" and top["role"] == "training_folder"
    assert (top["pictures"], top["with_mask"], top["without_mask"]) == (6, 4, 2)
    assert top["coverage_percent"] == 66.7 and top["mask_formats"] == {"png": 4}
    assert top["agrees_with_fizgig"] is True
    assert r["totals"] == dict(
        pictures=6, with_mask=4, without_mask=2, orphan_masks=0, coverage_percent=66.7
    )
    assert r["kinds_available"] == ["head", "person"]
    assert r["mask_kind_recorded"] is False
    assert r["dataset"] == w.dataset("current")[0]
    assert ("GET", "masks/info") in f.calls and not f.posts
    private(f, r)


def test_subfolders_are_counted_without_their_names(ds):
    f, w = ds
    add(f.folder / "holiday-snaps", "x.png", "y.png", "x-masklabel.png")
    add(f.folder / "holiday-snaps" / "deep-one", "z.png")
    add(f.folder / "originals_2", "o.png")
    add(f.folder / "excluded_by_look", "l.png")
    add(f.folder / "fizgig_detail_crops" / "1.0mp", "c.png", "c-masklabel.png")
    add(f.folder / ".hidden", "h.png")
    (f.folder / "empty").mkdir()
    r = w.get_mask_info("current")
    assert [x["role"] for x in r["folders"]].count("subfolder") == 2
    roles = by_role(r)
    assert set(roles) == {
        "training_folder",
        "subfolder",
        "originals",
        "excluded",
        "detail_crops",
    }
    assert roles["detail_crops"]["with_mask"] == 1
    assert r["folder_count"] == 6 and r["folders_omitted"] == 0
    # Set-aside folders never train and crops repeat a picture per size: not in the totals.
    assert r["totals"]["pictures"] == 6 + 2 + 1
    text = json.dumps(r)
    for name in ("holiday", "deep-one", "originals_2", "1.0mp", "hidden", "x.png"):
        assert name not in text
    ids = {x["folder"] for x in r["folders"]}
    assert len(ids) == 6 and ids == {
        x["folder"] for x in w.get_mask_info("current")["folders"]
    }


def test_top_folder_only(ds):
    f, w = ds
    add(f.folder / "more", "x.png")
    r = w.get_mask_info("current", subfolders=False)
    assert [x["folder"] for x in r["folders"]] == ["top"]


def test_orphan_masks_and_other_formats(ds):
    f, w = ds
    add(f.folder, "gone-masklabel.png", "e-MaskLabel.webp")
    [top] = w.get_mask_info("current")["folders"]
    assert top["orphan_masks"] == 1 and top["with_mask"] == 5
    assert top["mask_formats"] == {"png": 4, "webp": 1}


def test_linked_subfolders_are_not_followed(ds):
    f, w = ds
    add(f.root / "outside", "x.png")
    (f.folder / "link").symlink_to(f.root / "outside")
    r = w.get_mask_info("current")
    assert r["folder_count"] == 1 and r["linked_folders_skipped"] == 1
    assert "outside" not in json.dumps(r)


def test_folder_list_is_capped(ds, monkeypatch):
    f, w = ds
    monkeypatch.setattr("fizgig_mcp.mask_info.MAX_FOLDERS", 2)
    for i in range(3):
        add(f.folder / f"s{i}", "x.png")
    r = w.get_mask_info("current")
    assert len(r["folders"]) == 2 and r["folder_count"] == 4
    assert r["folders_omitted"] == 2 and r["totals"]["pictures"] == 9
    assert len([c for c in f.calls if c[1] == "masks/info"]) == 2


def test_no_pictures_has_no_coverage(ds):
    f, w = ds
    for p in f.folder.iterdir():
        p.unlink()
    r = w.get_mask_info("current")
    assert r["folders"][0]["pictures"] == 0
    assert r["totals"]["coverage_percent"] is None


def test_mask_maker_unavailable(ds):
    f, w = ds
    f.litert = False
    f.sam = "/models/sam.pt"
    r = w.get_mask_info("current")
    assert r["kinds_available"] == [] and r["sam_available"] is True
    assert "/models" not in json.dumps(r)
