"""Setup replay against the synthetic Fizgig (upstream 80b90f5 setup handling)."""

import hashlib
import io
import json

import httpx
import pytest
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from test_workbench import Fake, finish, preview, sweep

from fizgig_mcp.client import Client, Problem
from fizgig_mcp.jobs import Prompt, Seed
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store
from fizgig_mcp.suites import SUITES


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("FIZGIG_PASSWORD", "fake-pw")
    monkeypatch.setenv("FIZGIG_STATE", str(tmp_path / "store"))
    monkeypatch.setenv("FIZGIG_ENABLE", "studio,sweep,setup")
    monkeypatch.setenv("FIZGIG_URL", "http://localhost:9101")
    monkeypatch.setenv("FIZGIG_LIBRARIES", json.dumps({"local": str(tmp_path)}))
    monkeypatch.setenv("FIZGIG_REFERENCES", "[]")
    f = Fake(tmp_path)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    run = w.list_runs()["runs"][0]["run"]
    ck = w.list_checkpoints(run=run)["items"][0]["checkpoint"]
    return f, w, ck


def saved(w, ck, name="Kept"):
    """Sweep, then save the trigger pair with block a at 0.8 on seed 101."""
    r = finish(w, sweep(w, ck)["plan_id"])
    pair = r["pairs"][1]["pair"]
    assert finish(w, w.save_studio_setup(pair, name)["plan_id"])["state"] == "complete"
    return pair


def bodies(f, route):
    return [body for path, body in f.posts if path == route]


def ui_setup(f, dit="distilled"):
    """A setup as the web UI's studioSetupData() writes it, with UI-only extras."""
    values = dict(
        primary=str(f.path),
        donor="",
        primary_scale="1",
        donor_scale="1",
        prompt="  token person ",
        seed="101",
        res="1024",
        width="256",
        height="256",
        negative="",
        turbo=True,
        ref_path="",
        ref_mp="1.0",
        ref_strength="1",
        lucky_min="0.5",
        lucky_max="1.5",
        h3_steps="4",
        pb_on=False,
        prompt_b="",
        pb_blend=0.5,
        src_on=False,
        src_mode="Whole song",
        sound_on=False,
        dit_choice=dit,
        metrics_ref="",
    )
    return dict(
        fizgig_repair_setup=1,
        family="test",
        values={f"repair_{k}_var": v for k, v in values.items()},
        blocks={
            "a": dict(
                primary_enabled=True,
                primary_strength=0.8,
                donor_enabled=True,
                donor_strength=1,
            ),
            "b": dict(
                primary_enabled=True,
                primary_strength=1,
                donor_enabled=True,
                donor_strength=1,
            ),
        },
        web=dict(
            kf={},
            kfRect={},
            kfFree={},
            region=None,
            mix=dict(mode="off", rows=[], upto="0", hist="0.5"),
            dmix=None,
        ),
    )


def test_exact_round_trip(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    original = next(
        b["state"]
        for b in bodies(f, "studio/render")
        if b["state"]["seed"] == 101
        and b["state"]["prompt"] == "token person"
        and b["state"]["blocks"]["a"]["primary_strength"] == 0.8
    )
    sent = len(f.posts)
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert len(f.posts) == sent
    assert plan["operation"] == "replay" and plan["renders"] == 2 and plan["enabled"]
    assert plan["comparison"] == dict(pair=pair, controls_match=True, differences=[])
    assert plan["controls"]["seed"] == 101 and plan["controls"]["fast"] is True
    assert f.setups["Kept"]["values"]["repair_ref_mp_var"] == "1.0"
    assert plan["primary_scale"] == 1.0
    assert str(f.root) not in json.dumps(plan)
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and r["completed"] == r["total"] == 1
    (load, load_body), (render, body) = f.posts[-2:]
    assert load == "studio/load" and render == "studio/render"
    assert load_body == dict(
        family="test",
        primary=str(f.path),
        donor="",
        fast=True,
        turbo=False,
        negative="",
        h3_model="",
        base="",
        canvas=None,
        frankenstein=False,
    )
    assert body["state"] == original
    assert body["panes"] == "both" and body["mix"] == dict(primary=None, donor=None)
    rep = r["reproduction"]
    assert rep["verdict"] == "exact" and rep["controls_match"]
    assert rep["sha256_match"] == dict(baseline=True, tweaked=True)
    assert rep["metric_deltas"]["clip"] == dict(baseline=0, tweaked=0)
    assert rep["pixels"] == {}
    assert rep["pixels_identical"] == dict(baseline=True, tweaked=True)
    assert "warning" not in rep
    replayed = r["pairs"][0]["pair"]
    data, images = w.get_comparison(replayed, True)
    assert data["sha256"] == w.get_comparison(pair)[0]["sha256"] and len(images) == 2
    with pytest.raises(Problem, match="comparison pair"):
        w.save_studio_setup(replayed, "Again")
    assert str(f.root) not in json.dumps(r)


def test_controls_differ(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    f.setups["Kept"]["values"]["repair_seed_var"] = "7"
    f.setups["Kept"]["blocks"]["b"]["primary_strength"] = 0.5
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert not plan["comparison"]["controls_match"]
    assert plan["comparison"]["differences"] == [
        dict(control="seed", setup=7, pair=101),
        dict(control="block b", setup=[True, 0.5], pair=[True, 1.0]),
    ]
    rep = finish(w, plan["plan_id"])["reproduction"]
    # The fake renders identical pixels, but differing controls are never "reproduced".
    assert rep["sha256_match"] == dict(baseline=True, tweaked=True)
    assert rep["verdict"] == "controls differ" and not rep["controls_match"]


def test_pixels_differ(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    f.tint = "#fe0000"
    rep = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])["reproduction"]
    assert rep["verdict"] == "pixels differ" and rep["controls_match"]
    assert rep["sha256_match"] == dict(baseline=True, tweaked=False)
    assert set(rep["pixels"]) == {"tweaked"}
    assert rep["pixels"]["tweaked"]["max_abs"] == 1
    assert 0 < rep["pixels"]["tweaked"]["mean_abs"] < 1
    assert "nondetermin" in rep["note"]


def test_ui_format_setup(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    f.setups["From UI"] = ui_setup(f, dit="base")
    plan = w.replay_studio_setup(ck, "From UI", pair)
    assert plan["comparison"]["differences"] == [
        dict(control="fast", setup=False, pair=True),
        dict(control="turbo", setup=True, pair=False),
    ]
    r = finish(w, plan["plan_id"])
    (_, load), (_, body) = f.posts[-2:]
    assert load["fast"] is False and load["turbo"] is True
    assert body["state"]["prompt"] == "token person"
    assert body["state"]["blocks"]["a"] == dict(
        primary_enabled=True,
        primary_strength=0.8,
        donor_enabled=True,
        donor_strength=1.0,
    )
    assert body["state"]["donor_scale"] == 1.0
    assert r["reproduction"]["verdict"] == "controls differ"


def test_without_pair(lab):
    f, w, ck = lab
    f.setups["From UI"] = ui_setup(f)
    plan = w.replay_studio_setup(ck, "From UI")
    assert "comparison" not in plan and plan["references"] == []
    r = finish(w, plan["plan_id"])
    assert r["state"] == "complete" and "reproduction" not in r
    assert len(r["pairs"]) == 1


def edit(path, value):
    def apply(setup):
        *keys, last = path
        target = setup
        for key in keys:
            target = target[key]
        if value is KeyError:
            del target[last]
        else:
            target[last] = value

    return apply


V = "values"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (edit((V, "repair_donor_var"), "other.safetensors"), "donor"),
        (edit((V, "repair_ref_path_var"), "ref.png"), "reference"),
        (edit(("web", "kf"), {"first": "frame.png"}), "keyframe"),
        (edit(("web", "region"), [0, 1]), "section"),
        (edit(("web", "mix"), {"mode": "mix", "rows": [["x", 1]]}), "mix"),
        (edit(("web", "mix"), {"mode": "epochs", "rows": []}), "mix"),
        (edit(("web", "dmix"), {"on": True}), "mix"),
        (edit((V, "repair_pb_on_var"), True), "repair_pb_on_var"),
        (edit((V, "repair_sound_on_var"), True), "repair_sound_on_var"),
        (edit((V, "repair_seed_var"), "0"), "random"),
        (edit((V, "repair_seed_var"), "12x"), "seed"),
        (edit((V, "repair_seed_var"), "\u00b2"), "seed"),
        (edit((V, "repair_turbo_var"), KeyError), "repair_turbo_var"),
        (edit((V, "repair_turbo_var"), "yes"), "true or false"),
        (edit((V, "repair_prompt_var"), "   "), "prompt"),
        (edit((V, "repair_primary_scale_var"), "abc"), "number"),
        (edit((V, "repair_primary_scale_var"), "2.5"), "0–2"),
        (edit(("blocks", "z"), {"primary_enabled": True}), "block"),
        (edit(("blocks", "b"), KeyError), "block"),
        (edit(("blocks", "a", "primary_strength"), 3), "0–2"),
        (edit(("blocks", "a", "primary_enabled"), 1), "true or false"),
        (edit((V, "repair_width_var"), "512"), "size"),
        (edit(("family",), "other"), "family"),
        (edit((V, "repair_primary_var"), "/elsewhere.safetensors"), "checkpoint"),
    ],
)
def test_rejects_unfaithful_setups(lab, change, message):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    change(setup)
    with pytest.raises(Problem, match=message):
        w.replay_studio_setup(ck, "From UI")
    assert not f.posts


def test_missing_setup(lab):
    f, w, ck = lab
    with pytest.raises(Problem, match="No setup"):
        w.replay_studio_setup(ck, "Nothing")


def test_pair_from_another_checkpoint(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    data = w.store.get("pair", pair)
    data["settings"]["source_sha256"] = "0" * 64
    w.store.put(pair, data)
    with pytest.raises(Problem, match="another checkpoint"):
        w.replay_studio_setup(ck, "Kept", pair)


def test_setup_edited_after_preview(lab):
    f, w, ck = lab
    f.setups["From UI"] = ui_setup(f)
    plan = w.replay_studio_setup(ck, "From UI")
    f.setups["From UI"]["values"]["repair_prompt_var"] = "token person, smiling"
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(plan["plan_id"])
    assert not f.posts


def test_grant_and_busy(lab):
    f, w, ck = lab
    f.setups["From UI"] = ui_setup(f)
    w.enabled.discard("studio")
    plan = w.replay_studio_setup(ck, "From UI")
    assert not plan["enabled"]
    with pytest.raises(Problem, match="disabled"):
        w.run_experiment(plan["plan_id"])
    w.enabled.add("studio")
    f.busy = True
    assert w.run_experiment(plan["plan_id"])["state"] == "busy"
    assert not f.posts


@pytest.mark.parametrize(
    "choice",
    [
        dict(render_choice={"value": "samples", "checkpoint": "Use X", "look": False}),
        dict(follow_ck="Previews on the SFT model - 8 steps, CFG 1."),
        dict(follow_look="with the look LoRA at 0.5"),
        dict(follow_turbo="Turbo LoRA"),
    ],
)
@pytest.mark.parametrize("tool", ["replay", "compare"])
def test_model_choice_change_stops_before_load(lab, choice, tool):
    f, w, ck = lab
    if tool == "replay":
        f.setups["From UI"] = ui_setup(f)
        key = w.replay_studio_setup(ck, "From UI")["plan_id"]
    else:
        key = preview(w, ck)
    f.choices.update(choice)
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(key)
    assert not f.posts


@pytest.mark.parametrize(
    ("raw", "value"),
    [
        (" 0.5 ", 0.5),
        ("5e-1", 0.5),
        (".5", 0.5),
        ("+0.5", 0.5),
        ("1.", 1.0),
        (0.5, 0.5),
    ],
)
def test_number_grammar_accepted(lab, raw, value):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    setup["values"]["repair_primary_scale_var"] = raw
    setup["blocks"]["a"]["primary_strength"] = raw
    plan = w.replay_studio_setup(ck, "From UI")
    assert plan["controls"]["primary_scale"] == value
    assert plan["controls"]["blocks"]["a"] == [True, value]


@pytest.mark.parametrize(
    "raw",
    [
        "\uff10.\uff15",
        "\u0660.5",
        "0x1",
        "Infinity",
        "",
        "1_0",
        "nan",
        "1e400",
        "\u00bd",
    ],
)
@pytest.mark.parametrize("where", ["scale", "block"])
def test_number_grammar_refused(lab, raw, where):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    if where == "scale":
        setup["values"]["repair_primary_scale_var"] = raw
    else:
        setup["blocks"]["a"]["primary_strength"] = raw
    with pytest.raises(Problem, match="number|finite"):
        w.replay_studio_setup(ck, "From UI")


def test_line_endings_like_textareas(lab):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    setup["values"]["repair_prompt_var"] = "\ufefftoken\r\nperson\rsmiling\r\n"
    setup["values"]["repair_negative_var"] = "blurry\r\nugly\r"
    finish(w, w.replay_studio_setup(ck, "From UI")["plan_id"])
    (_, load), (_, body) = f.posts[-2:]
    assert body["state"]["prompt"] == "token\nperson\nsmiling"
    assert load["negative"] == "blurry\nugly"


SECRET_URL = "https://user:hunter2@example.invalid/x"


def fp(value):
    return dict(
        length=len(value), sha256=hashlib.sha256(value.encode()).hexdigest()[:12]
    )


@pytest.mark.parametrize(
    "prompt",
    [
        'token person "C:\\My Photos\\private\\face.png"',
        "token person ../private/face.png",
        "token person https://example.invalid/private",
        "token person private",
    ],
)
@pytest.mark.parametrize("with_pair", [True, False])
def test_setup_prompt_is_fingerprinted(lab, prompt, with_pair):
    f, w, ck = lab
    pair = saved(w, ck) if with_pair else None
    if not with_pair:
        f.setups["Kept"] = ui_setup(f)
    f.setups["Kept"]["values"]["repair_prompt_var"] = prompt
    plan = w.replay_studio_setup(ck, "Kept", pair)
    r = finish(w, plan["plan_id"])
    (_, body) = f.posts[-1]
    assert body["state"]["prompt"] == prompt
    replayed = w.get_comparison(r["pairs"][0]["pair"])[0]
    assert "private" not in json.dumps(
        [plan, r, replayed, w.store.get("plan", plan["plan_id"])]
    )
    assert plan["controls"]["prompt"] == fp(prompt)
    assert plan["cases"] == [dict(prompt=fp(prompt), seed=101)]
    assert r["pairs"][0]["prompt"] == fp(prompt)
    assert "prompt_masked" not in plan
    if with_pair:
        rows = {x["control"]: x for x in plan["comparison"]["differences"]}
        assert rows["prompt"] == dict(
            control="prompt", setup=fp(prompt), pair=fp("token person")
        )
        assert r["reproduction"]["differences"] == plan["comparison"]["differences"]


def test_prompt_shown_only_when_it_equals_the_pair_prompt(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert plan["controls"]["prompt"] == "token person"
    assert plan["cases"] == [dict(prompt="token person", seed=101)]
    r = finish(w, plan["plan_id"])
    assert r["pairs"][0]["prompt"] == "token person"
    f.setups["Alone"] = ui_setup(f)
    alone = w.replay_studio_setup(ck, "Alone")
    assert alone["controls"]["prompt"] == fp("token person")


def test_negative_is_fingerprinted(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    negative = f"blurry, C:\\Users\\someone\\secret.png, {SECRET_URL}"
    f.setups["Kept"]["values"]["repair_negative_var"] = negative
    plan = w.replay_studio_setup(ck, "Kept", pair)
    r = finish(w, plan["plan_id"])
    (_, load), _ = f.posts[-2:]
    assert load["negative"] == negative
    stored = json.dumps([plan, r, w.get_comparison(r["pairs"][0]["pair"])[0]])
    for secret in ("someone", "hunter2", "example.invalid", "blurry"):
        assert secret not in stored
    assert plan["controls"]["negative"] == fp(negative)
    rows = {x["control"]: x for x in plan["comparison"]["differences"]}
    assert rows["negative"]["pair"] == fp("")
    assert set(rows) == {"negative"}


def test_negative_is_bounded(lab):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    setup["values"]["repair_negative_var"] = "x" * 2049
    with pytest.raises(Problem, match="negative"):
        w.replay_studio_setup(ck, "From UI")


def test_verdict_uses_decoded_pixels(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    data = w.store.get("pair", pair)
    with Image.open(io.BytesIO(w.store.read_image(data["sha256"][1]))) as img:
        out = io.BytesIO()
        img.save(out, "PNG", compress_level=0)
    data["sha256"][1] = w.store.image(out.getvalue())
    w.store.put(pair, data)
    rep = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])["reproduction"]
    assert rep["verdict"] == "exact"
    assert rep["sha256_match"] == dict(baseline=True, tweaked=False)
    assert rep["pixels_identical"] == dict(baseline=True, tweaked=True)
    # pixels is {} only when both SHA-256 match; a re-encoded pane keeps its entry.
    assert set(rep["pixels"]) == {"tweaked"}
    assert rep["pixels"]["tweaked"]["max_abs"] == 0
    assert "encoding" in rep["note"]


def test_compares_against_original_layout(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    data = w.store.get("pair", pair)
    record = w.get_experiment(data["experiment_id"])
    record["plan"]["block_ids"] = ["a", "c"]
    w.store.put(record["experiment_id"], record)
    data["settings"]["overrides"] = {"a": 0.8, "c": 0.5}
    w.store.put(pair, data)
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert plan["comparison"]["differences"] == [
        dict(control="block b", setup=[True, 1.0], pair=None),
        dict(control="block c", setup=None, pair=[True, 0.5]),
    ]
    rep = finish(w, plan["plan_id"])["reproduction"]
    assert rep["verdict"] == "controls differ"


def test_baseline_label_uses_primary_scale(lab):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    setup["values"]["repair_primary_scale_var"] = "0.6"
    plan = w.replay_studio_setup(ck, "From UI")
    assert plan["primary_scale"] == 0.6
    assert "0.6" in plan["baseline"] and "1.0" in plan["baseline"]
    assert "1.0" not in plan["baseline"].split("slider")[0].replace("0.6", "")


@pytest.mark.parametrize("value", ["0.25", "0.5", "1.0", "2.0", "1"])
def test_reference_size_options(lab, value):
    f, w, ck = lab
    pair = saved(w, ck)
    f.setups["Kept"]["values"]["repair_ref_mp_var"] = value
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert plan["comparison"]["controls_match"]
    assert finish(w, plan["plan_id"])["reproduction"]["verdict"] == "exact"


def test_reference_size_outside_options(lab):
    f, w, ck = lab
    f.setups["From UI"] = setup = ui_setup(f)
    setup["values"]["repair_ref_mp_var"] = "3"
    with pytest.raises(Problem, match="reference size"):
        w.replay_studio_setup(ck, "From UI")


def scored(f, w, ck):
    photo = f.root / "private.png"
    photo.write_bytes(b"synthetic")
    w.photos = [photo]
    ref = w.list_runs()["references"][0]
    r = finish(w, sweep(w, ck, ref)["plan_id"])
    pair = r["pairs"][1]["pair"]
    assert (
        finish(w, w.save_studio_setup(pair, "Kept")["plan_id"])["state"] == "complete"
    )
    return pair


def test_likeness_deltas_with_same_embedder(lab):
    f, w, ck = lab
    pair = scored(f, w, ck)
    plan = w.replay_studio_setup(ck, "Kept", pair)
    assert plan["references"]
    rep = finish(w, plan["plan_id"])["reproduction"]
    assert rep["metric_deltas"]["like"] == dict(baseline=0, tweaked=0)
    assert "warning" not in rep


@pytest.mark.parametrize("embedder", ["other", None])
def test_likeness_deltas_withheld_for_other_embedder(lab, embedder):
    f, w, ck = lab
    pair = scored(f, w, ck)
    f.embedder = embedder
    rep = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])["reproduction"]
    assert rep["metric_deltas"]["like"] == dict(baseline=None, tweaked=None)
    assert "embedder" in rep["warning"]


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_pair_kept_when_original_snapshot_is_unusable(lab, damage):
    f, w, ck = lab
    pair = saved(w, ck)
    name = w.store.get("pair", pair)["sha256"][1]
    target = w.store.root / f"{name}.png"
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(b"not a png")
    f.tint = "#fe0000"
    r = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])
    assert r["state"] == "complete" and r["completed"] == 1 and len(r["pairs"]) == 1
    rep = r["reproduction"]
    assert rep["verdict"] == "unverified"
    assert rep["pixels_identical"] == dict(baseline=True, tweaked=None)
    assert "unavailable" in rep["pixels"]["tweaked"]


def test_pair_persisted_before_analysis(lab, monkeypatch):
    f, w, ck = lab
    pair = saved(w, ck)

    def broken(*args):
        raise RuntimeError("analysis failed")

    monkeypatch.setattr(type(w), "reproduction", broken)
    r = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])
    assert r["state"] == "partial" and r["completed"] == 1 and len(r["pairs"]) == 1


@pytest.mark.parametrize("text", [" token", "token ", "token\n", "\ttoken"])
def test_prompt_rejects_surrounding_whitespace(text):
    with pytest.raises(ValidationError, match="leading or trailing"):
        TypeAdapter(Prompt).validate_python(text)


def test_prompt_and_seed_bounds():
    assert TypeAdapter(Prompt).validate_python("token person") == "token person"
    assert TypeAdapter(Seed).validate_python(1) == 1
    with pytest.raises(ValidationError):
        TypeAdapter(Seed).validate_python(0)


def test_suite_seeds_are_valid_seeds():
    seeds = [row[1] for rows in SUITES.values() for row in rows]
    assert seeds and all(TypeAdapter(Seed).validate_python(x) for x in seeds)


def run_patched(w, key, change):
    """Submit a plan, then apply change in the worker thread before it does anything."""
    original = w.work

    def work(*args):
        change()
        return original(*args)

    w.work = work
    return finish(w, key)


def studio_plan(f, w, ck, tool):
    if tool == "replay":
        f.setups["From UI"] = ui_setup(f)
        return w.replay_studio_setup(ck, "From UI")["plan_id"]
    if tool == "compare":
        return preview(w, ck)
    return sweep(w, ck)["plan_id"]


TOOLS = ["replay", "compare", "sweep"]


@pytest.mark.parametrize("tool", TOOLS)
def test_int8_toggle_after_preview_is_refused(lab, tool):
    f, w, ck = lab
    key = studio_plan(f, w, ck, tool)
    f.int8 = "1"
    with pytest.raises(Problem, match="changed"):
        w.run_experiment(key)
    assert not f.posts


@pytest.mark.parametrize("tool", TOOLS)
def test_plan_shows_model_choices(lab, tool):
    f, w, ck = lab
    f.int8 = "1"
    f.choices["follow_ck"] = "SFT"
    data = w.store.get("plan", studio_plan(f, w, ck, tool))
    plan = w.prepare(data["args"])[0]
    assert plan["model_choices"] == dict(
        render_choice=None,
        follow_ck="SFT",
        follow_look="",
        follow_turbo="",
        inference_int8="1",
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda f: f.choices.update(follow_ck="Previews on the SFT model"),
        lambda f: f.choices.update(render_choice={"value": "samples"}),
        lambda f: setattr(f, "int8", "1"),
    ],
)
@pytest.mark.parametrize("tool", TOOLS)
def test_worker_rechecks_model_choices_before_load(lab, tool, change):
    f, w, ck = lab
    key = studio_plan(f, w, ck, tool)
    r = run_patched(w, key, lambda: change(f))
    assert r["state"] == "failed" and "Model choices changed" in r["detail"]
    assert not bodies(f, "studio/load")


@pytest.mark.parametrize("tool", TOOLS)
def test_int8_toggle_during_activity_check_blocks_load(lab, tool):
    f, w, ck = lab
    key = studio_plan(f, w, ck, tool)
    api, load = w.api, w.studio_load

    def toggling(route, *args, **kwargs):
        if route == "run":
            f.int8 = "1"
        return api(route, *args, **kwargs)

    def studio_load(*args):
        w.api = toggling
        try:
            return load(*args)
        finally:
            w.api = api

    w.studio_load = studio_load
    r = finish(w, key)
    assert r["state"] == "failed" and "Model choices changed" in r["detail"]
    assert not bodies(f, "studio/load")


def test_corrupt_snapshot_is_restored_on_reuse(lab):
    f, w, ck = lab
    pair = saved(w, ck)
    name = w.store.get("pair", pair)["sha256"][1]
    target = w.store.root / f"{name}.png"
    target.write_bytes(b"not a png")
    r = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])
    assert r["state"] == "complete"
    data, images = w.get_comparison(r["pairs"][0]["pair"], True)
    assert len(images) == 2 and data["sha256"][1] == name
    assert hashlib.sha256(target.read_bytes()).hexdigest() == name
    assert not list(w.store.root.glob("*.tmp"))


def test_store_rewrites_corrupt_file(lab):
    f, w, ck = lab
    data = b"synthetic bytes"
    name = w.store.image(data)
    target = w.store.root / f"{name}.png"
    target.write_bytes(b"other")
    assert w.store.image(data) == name
    assert w.store.read_image(name) == data


def test_likeness_deltas_withheld_for_blank_embedders(lab):
    f, w, ck = lab
    f.embedder = ""
    pair = scored(f, w, ck)
    rep = finish(w, w.replay_studio_setup(ck, "Kept", pair)["plan_id"])["reproduction"]
    assert rep["metric_deltas"]["like"] == dict(baseline=None, tweaked=None)
    assert "embedder" in rep["warning"]
