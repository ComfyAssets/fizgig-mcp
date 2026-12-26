"""Render profiles: read from a local file and checked against /object_info before use."""

import copy
import json

import pytest
from comfy_fake import example, node_infos

from fizgig_mcp.client import Problem
from fizgig_mcp.comfy_profiles import build, check_graph, load_profiles

NAME = "moss-full"
LORA = "set/subjecta-000001.safetensors"


@pytest.fixture
def raw(tmp_path, monkeypatch):
    path = tmp_path / "profiles.json"
    monkeypatch.setenv("FIZGIG_COMFY_PROFILES", str(path))

    def write(change=None):
        data = example()
        if change:
            change(data["profiles"][NAME])
        path.write_text(json.dumps(data), encoding="utf-8")
        return load_profiles()

    return write


def problems(raw, change=None, infos=None):
    found, broken = raw(change)
    assert not broken, broken
    return check_graph(found[NAME], infos or node_infos([LORA]))


def test_the_shipped_examples_are_valid(raw):
    found, broken = raw()
    assert set(found) == {"moss-full", "krea2-muse"} and not broken
    for p in found.values():
        assert check_graph(p, node_infos([LORA])) == []


def test_build_fills_every_slot_and_leaves_the_template_alone(raw):
    p = raw()[0][NAME]
    before = copy.deepcopy(p.graph)
    values = dict(
        lora=LORA, strength=0.8, positive="subjecta", negative="blur", seed=7
    ) | dict(width=512, height=768)
    graph = build(p, values, "fizmcp/x/r001")
    for slot, value in values.items():
        key, name = p.slots[slot]
        assert graph[key]["inputs"][name] == value
    assert graph["11"]["inputs"]["filename_prefix"] == "fizmcp/x/r001"
    assert p.graph == before


def set_input(node, name, value):
    return lambda p: p["graph"][node]["inputs"].update({name: value})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (set_input("9", "sampler_name", "nope"), "sampler_name"),
        (set_input("1", "unet_name", "gone.safetensors"), "unet_name"),
        (set_input("2", "clip_name", "gone.safetensors"), "clip_name"),
        (set_input("9", "steps", 0), "steps"),
        (set_input("9", "steps", "25"), "steps"),
        (set_input("9", "cfg", 1000), "cfg"),
        (set_input("9", "stepz", 3), "stepz"),
        (set_input("5", "single_layers", 22), "single_layers"),
        (set_input("9", "model", ["99", 0]), "model"),
        (set_input("9", "model", ["3", 0]), "model"),
        (set_input("9", "model", ["1", 4]), "model"),
        (lambda p: p["graph"]["9"]["inputs"].pop("cfg"), "cfg"),
        (lambda p: p["graph"]["5"].update(class_type="Gone"), "Gone"),
        # A LoRA node outside the image's own chain would be silently ignored.
        (set_input("5", "model", ["1", 0]), "lora"),
        (lambda p: p["graph"].update({"12": p["graph"]["11"]}), "one SaveImage"),
        (lambda p: p["graph"].pop("11"), "one SaveImage"),
        (lambda p: p["slots"].update(seed=["9", "nope"]), "seed"),
        (lambda p: p["slots"].update(seed=["77", "seed"]), "seed"),
        (lambda p: p["slots"].update(seed=["9", "model"]), "seed"),
        (lambda p: p["slots"].update(seed=["6", "text"]), "seed"),
        (lambda p: p["slots"].update(width=p["slots"]["height"]), "same input"),
        (set_input("8", "batch_size", 4), "batch"),
        (lambda p: p["slots"].update(negative=["11", "filename_prefix"]), "SaveImage"),
        (
            lambda p: (
                p["graph"]["9"]["inputs"].update({"cfg.extra": 7}),
                p["slots"].update(seed=["9", "cfg.extra"]),
            ),
            "dynamic",
        ),
    ],
)
def test_a_wrong_profile_is_reported(raw, change, message):
    found = problems(raw, change)
    assert found and any(message in x for x in found), found


def test_other_output_nodes_and_paid_api_nodes_are_refused(raw):
    infos = node_infos([LORA])
    infos["VAEDecode"]["output_node"] = True
    assert any("VAEDecode" in x for x in problems(raw, infos=infos))
    infos = node_infos([LORA])
    infos["KSampler"]["api_node"] = True
    assert any("API" in x for x in problems(raw, infos=infos))


def test_a_cycle_is_reported_not_followed_forever(raw):
    assert problems(raw, set_input("4", "model", ["5", 0]))


def test_problem_texts_carry_no_folders(raw):
    found = problems(raw, set_input("1", "unet_name", "private/dir/gone.safetensors"))
    assert "private" not in " ".join(found) and "gone.safetensors" in found[0]


def test_one_malformed_profile_does_not_hide_the_others(raw):
    found, broken = raw(lambda p: p["slots"].pop("seed"))
    assert set(found) == {"krea2-muse"} and "seed" in broken[NAME]


def test_exported_titles_are_dropped(raw):
    found, _ = raw(lambda p: p["graph"]["1"].update(_meta=dict(title="Load")))
    assert set(found[NAME].graph["1"]) == {"class_type", "inputs"}


@pytest.mark.parametrize("text", [None, "[", "[]", '{"version": 2, "profiles": {}}'])
def test_a_missing_or_unreadable_file_is_a_clear_problem(tmp_path, monkeypatch, text):
    path = tmp_path / "p.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("FIZGIG_COMFY_PROFILES", str(path))
    with pytest.raises(Problem, match="FIZGIG_COMFY_PROFILES") as e:
        load_profiles()
    assert str(tmp_path) not in str(e.value)


def test_unset_profiles_say_how_to_start(monkeypatch):
    monkeypatch.delenv("FIZGIG_COMFY_PROFILES", raising=False)
    with pytest.raises(Problem, match="profiles.example.json"):
        load_profiles()
