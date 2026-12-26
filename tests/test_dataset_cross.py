"""Every dataset write route: a lost reply means one POST, an unknown record and no retry."""

import pytest
from dataset_fake import finish, make_lab, writes

from fizgig_mcp.client import WRITE_POSTS
from fizgig_mcp.datasets import image_id

IDS = [image_id(f"{s}.png") for s in "abc"]


def scanned(w, checks):
    plan = w.plan_dataset_screen(
        "current", "scan", checks=checks, baselines=IDS if "look" in checks else None
    )
    return finish(w, plan["plan_id"])["experiment_id"]


PLANS = {
    "masks/make": lambda w: w.plan_masks("current", kind="person"),
    "prep/run": lambda w: w.plan_image_prep("current", "Resize Only"),
    "look/scan": lambda w: w.plan_dataset_screen(
        "current", "scan", checks=["look"], baselines=IDS
    ),
    "dupes/scan": lambda w: w.plan_dataset_screen(
        "current", "scan", checks=["duplicates"]
    ),
    "look/move": lambda w: w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["look"],
        exclude=[image_id("f.png")],
        scan_experiment=scanned(w, ["look"]),
    ),
    "dupes/move": lambda w: w.plan_dataset_screen(
        "current",
        "exclude",
        checks=["duplicates"],
        exclude=[IDS[2]],
        scan_experiment=scanned(w, ["duplicates"]),
    ),
    "captions/replace": lambda w: w.plan_caption_edit(
        "current", "replace", find="red", replace="blue"
    ),
    "captions/add": lambda w: w.plan_caption_edit("current", "add", end="sharp"),
    "captions/save": lambda w: w.plan_caption_edit(
        "current", "set", images=[IDS[0]], texts=["zwxem, x"]
    ),
    "captions/remove": lambda w: w.plan_picture_removal("current", [IDS[0]]),
    "captions/restore": lambda w: w.plan_picture_restore(
        finish(w, w.plan_picture_removal("current", [IDS[0]])["plan_id"])[
            "experiment_id"
        ]
    ),
    "captions/ai": lambda w: w.plan_recaption("current", [IDS[0]]),
}


def fault(f, route, kind):
    f.fault, f.fault_route = kind, route
    # Preview and run_experiment each make a dry run first: the apply is the third POST.
    f.fault_at = 3 if route in ("captions/replace", "captions/add") else 1


def test_every_dataset_write_route_is_covered():
    dataset_routes = WRITE_POSTS - {
        "profile/run",
        "royale/render",
        "state",
        "studio/load",
        "studio/render",
        "studio/setup_save",
        "start",  # training itself: test_lifecycle.py
        "pause",
        "resume",
        "stop",
        "captions/unload",  # follows a recaption: test_dataset_recaption.py
    }
    assert dataset_routes | {"captions/replace", "captions/add"} == set(PLANS)


@pytest.mark.parametrize("route", sorted(PLANS))
def test_lost_reply_is_unknown_and_sent_once(tmp_path, monkeypatch, route):
    f, w = make_lab(tmp_path, monkeypatch)
    plan = PLANS[route](w)
    fault(f, route, "timeout_after_send")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "unknown" and r["write"] == "sent"
    assert w.run_experiment(plan["plan_id"]) == r
    assert [p for p, _ in writes(f)].count(route) == 1


@pytest.mark.parametrize("route", sorted(PLANS))
def test_missing_acknowledgement_is_unknown(tmp_path, monkeypatch, route):
    f, w = make_lab(tmp_path, monkeypatch)
    plan = PLANS[route](w)
    fault(f, route, "no_ok")
    assert finish(w, plan["plan_id"])["state"] == "unknown"


@pytest.mark.parametrize("route", sorted(PLANS))
def test_refusal_is_failed(tmp_path, monkeypatch, route):
    f, w = make_lab(tmp_path, monkeypatch)
    plan = PLANS[route](w)
    fault(f, route, "error_400")
    r = finish(w, plan["plan_id"])
    assert r["state"] == "failed" and str(f.root) not in r["detail"]
