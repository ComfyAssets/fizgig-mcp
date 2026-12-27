"""Render profiles: named ComfyUI graphs in API format with marked slots, kept outside Git.

FIZGIG_COMFY_PROFILES names a JSON file {"version": 1, "profiles": {name: profile}}. A slot is
[node id, input name]; the values the graph already holds there are the profile's defaults.
A profile is checked against ComfyUI's /object_info before it is used, more strictly than
ComfyUI does: an unknown input name, or a slot on a node that does not feed the image, would
otherwise be ignored silently and the render would not be what the plan says.
"""

import copy
import json
import math
import os
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
)

from .client import Problem
from .jobs import check

FILE_LIMIT = 4 * 1024**2
SLOT_TYPES = {
    "lora": None,  # an enum
    "strength": "FLOAT",
    "positive": "STRING",
    "negative": "STRING",
    "seed": "INT",
    "width": "INT",
    "height": "INT",
}
PROFILE_NAME = r"^[A-Za-z0-9][\w.-]{0,63}$"
NODE_ID = r"^[\w:.-]{1,64}$"


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    class_type: Annotated[str, Field(min_length=1, max_length=200)]
    inputs: dict[str, Any]
    meta: Any = Field(default=None, alias="_meta")  # titles in ComfyUI's API export


def pair(value):
    if len(value) != 2:
        raise ValueError("a slot is [node id, input name]")
    return value


Slot = Annotated[list[str], AfterValidator(pair)]


class Slots(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    lora: Slot
    strength: Slot
    positive: Slot
    negative: Slot
    seed: Slot
    width: Slot
    height: Slot


class ProfileFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    description: Annotated[str, Field(max_length=500)] = ""
    seconds_per_render: Annotated[FiniteFloat, Field(gt=0, le=7200)] | None = None
    slots: Slots
    graph: Annotated[
        dict[Annotated[str, Field(pattern=NODE_ID)], Node],
        Field(min_length=1, max_length=200),
    ]


class Profile:
    """One profile that fits the file format. check_graph() says whether it can run."""

    def __init__(self, name, raw):
        parsed = ProfileFile.model_validate(raw)
        self.name = name
        self.description = parsed.description
        self.seconds = parsed.seconds_per_render
        self.slots = {k: tuple(v) for k, v in parsed.slots.model_dump().items()}
        self.graph = {
            k: dict(class_type=n.class_type, inputs=n.inputs)
            for k, n in parsed.graph.items()
        }

    @property
    def classes(self):
        return sorted({n["class_type"] for n in self.graph.values()})

    def default(self, slot):
        key, name = self.slots[slot]
        return self.graph.get(key, {}).get("inputs", {}).get(name)

    def settings(self):
        """The fixed values, by node class and input: what a render with it always uses."""
        slots = set(self.slots.values())
        return {
            f"{n['class_type']}#{key}.{name}": shown(value)
            for key, n in self.graph.items()
            for name, value in n["inputs"].items()
            if not isinstance(value, list)
            and (key, name) not in slots
            and name != "filename_prefix"
        }

    def stored(self):
        """Everything that decides a render, for the plan's binding."""
        return dict(slots=self.slots, graph=self.graph)


def shown(value):
    """A value fit for a reply: model names lose their folder."""
    if isinstance(value, str) and re.search(r"\.\w{2,12}$", value):
        return PurePosixPath(value.replace("\\", "/")).name[:200]
    return value[:200] if isinstance(value, str) else value


def load_profiles():
    """(profiles by name, reason by name for malformed ones)."""
    value = os.getenv("FIZGIG_COMFY_PROFILES", "").strip()
    check(
        value,
        "No render profiles: copy profiles.example.json (fizgig-mcp doctor says where it "
        "is), adjust its model names and set FIZGIG_COMFY_PROFILES to that file.",
    )
    try:
        path = Path(value).expanduser()
        if not path.is_file() or path.stat().st_size > FILE_LIMIT:
            raise ValueError
        data = json.loads(path.read_bytes())
        profiles = data["profiles"]
        if data["version"] != 1 or not isinstance(profiles, dict) or not profiles:
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, RecursionError, RuntimeError):
        raise Problem(
            "FIZGIG_COMFY_PROFILES is not a readable version 1 render profile file."
        ) from None
    found, broken = {}, {}
    for name, raw in profiles.items():
        if not re.fullmatch(PROFILE_NAME, name):
            broken["(unnamed)"] = "A profile name may hold letters, digits, _, . and -."
            continue
        try:
            found[name] = Profile(name, raw)
        except ValidationError as e:
            first = e.errors(include_input=False, include_url=False)[0]
            where = ".".join(map(str, first["loc"]))
            broken[name] = f"{where}: {first['msg']}"[:300]
    return found, broken


def build(profile, values, prefix):
    """The graph for one render. The template is never changed."""
    graph = copy.deepcopy(profile.graph)
    for slot, value in values.items():
        key, name = profile.slots[slot]
        graph[key]["inputs"][name] = value
    for n in graph.values():
        if n["class_type"] == "SaveImage":
            n["inputs"]["filename_prefix"] = prefix
    return graph


# -- checks against /object_info


def inputs_of(info):
    """(all declared inputs, names of the required ones) of one node class."""
    groups = info.get("input")
    groups = groups if isinstance(groups, dict) else {}
    parts = [
        groups.get(k) if isinstance(groups.get(k), dict) else {}
        for k in ("required", "optional")
    ]
    return {**parts[1], **parts[0]}, set(parts[0])


def spec_of(declared):
    """(type, options, enum values or None) of one declared input."""
    if not isinstance(declared, list) or not declared:
        return "*", {}, None
    kind = declared[0]
    extra = declared[1] if len(declared) > 1 and isinstance(declared[1], dict) else {}
    if isinstance(kind, list):
        return "COMBO", extra, kind
    if kind == "COMBO":
        options = extra.get("options")
        return "COMBO", extra, options if isinstance(options, list) else []
    return kind, extra, None


def value_problem(value, declared):
    """Why a fixed value does not fit its declared input, or None."""
    kind, extra, options = spec_of(declared)
    if options is not None:
        known = value in options
        return None if known else f'"{shown(value)}" is not available in this ComfyUI'
    expected = dict(INT=(int,), FLOAT=(int, float), STRING=(str,), BOOLEAN=(bool,))
    if kind not in expected:
        return None
    if not isinstance(value, expected[kind]) or (
        isinstance(value, bool) and kind != "BOOLEAN"
    ):
        return f"needs a {kind} value"
    if kind in ("INT", "FLOAT"):
        low, high = extra.get("min", -math.inf), extra.get("max", math.inf)
        if not math.isfinite(value) or not low <= value <= high:
            return f"{value} is outside {low} to {high}"
    return None


def is_link(value):
    return isinstance(value, list)


def link_problem(link, declared, graph, infos):
    if (
        len(link) != 2
        or not isinstance(link[0], str)
        or type(link[1]) is not int
        or link[0] not in graph
    ):
        return "links to a node that is not in the graph"
    source = infos.get(graph[link[0]]["class_type"])
    if not source:
        return None  # reported on its own
    outputs = source.get("output") or []
    if not 0 <= link[1] < len(outputs):
        return "links to an output that does not exist"
    kind, given = spec_of(declared)[0], outputs[link[1]]
    if "*" in (kind, given) or not isinstance(kind, str) or not isinstance(given, str):
        return None
    if not set(given.split(",")) & set(kind.split(",")):
        return f"needs {kind}, but the link gives {given}"
    return None


def node_problems(key, node, graph, infos, slots):
    label = f"Node {key} ({node['class_type'][:80]})"
    info = infos.get(node["class_type"])
    if not info:
        return [f"{label} is not installed in this ComfyUI."]
    if info.get("api_node"):
        return [f"{label} is a paid API node, which would send prompts elsewhere."]
    declared, required = inputs_of(info)
    found = [
        f"{label}: required input {n} is missing."
        for n in sorted(required - set(node["inputs"]))
    ]
    for name, value in node["inputs"].items():
        if name not in declared:
            # A V3 dynamic input is written as parent.child and declared by its parent.
            if name.split(".")[0] not in declared or "." not in name:
                found.append(f"{label}: unknown input {name[:80]}.")
            continue
        if is_link(value):
            reason = link_problem(value, declared[name], graph, infos)
        elif (key, name) in slots:
            continue  # filled per render and checked then
        else:
            reason = value_problem(value, declared[name])
        if reason:
            found.append(f"{label}: {name} {reason}.")
    return found


def feeding(graph, key):
    """The ids of every node the given one depends on, itself included."""
    seen, todo = set(), [key]
    while todo:
        current = todo.pop()
        if current in seen or current not in graph:
            continue
        seen.add(current)
        todo += [
            v[0]
            for v in graph[current]["inputs"].values()
            if is_link(v) and v and isinstance(v[0], str)
        ]
    return seen


def slot_problems(profile, infos, used):
    graph, found = profile.graph, []
    if len(set(profile.slots.values())) != len(profile.slots):
        found.append("Two slots name the same input.")
    for slot, (key, name) in profile.slots.items():
        node = graph.get(key)
        if not node or name not in node["inputs"] or is_link(node["inputs"][name]):
            found.append(f"Slot {slot} does not name a plain input of a node.")
            continue
        if key not in used:
            found.append(f"Slot {slot} is on a node that does not feed the image.")
        if node["class_type"] == "SaveImage":
            found.append(f"Slot {slot} is on the SaveImage node, which the MCP fills.")
            continue
        info = infos.get(node["class_type"])
        declared = inputs_of(info)[0].get(name) if info else None
        if declared is None:
            if info:
                found.append(
                    f"Slot {slot} is on a dynamic input, which slots cannot use."
                )
            continue
        kind, _, options = spec_of(declared)
        if (options is None) if slot == "lora" else (kind != SLOT_TYPES[slot]):
            found.append(f"Slot {slot} is on an input of another type.")
        elif slot in ("negative", "strength", "width", "height"):
            reason = value_problem(node["inputs"][name], declared)
            if reason:
                found.append(f"Slot {slot}: the default {reason}.")
    return found


def output_problems(graph, infos):
    found = [
        f"Node {k} ({n['class_type'][:80]}) is another output node; a profile may only "
        "save one image."
        for k, n in graph.items()
        if n["class_type"] != "SaveImage"
        and (infos.get(n["class_type"]) or {}).get("output_node")
    ]
    if sum(n["class_type"] == "SaveImage" for n in graph.values()) != 1:
        found.append("The graph needs exactly one SaveImage node.")
    if any(n["inputs"].get("batch_size", 1) != 1 for n in graph.values()):
        found.append("The batch size must be 1: every render is one image.")
    return found


def check_graph(profile, infos):
    """Every reason this ComfyUI could not run the profile as written, empty when it can."""
    graph = profile.graph
    slots = set(profile.slots.values())
    found = output_problems(graph, infos)
    for key, node in graph.items():
        found += node_problems(key, node, graph, infos, slots)
    saves = [k for k, n in graph.items() if n["class_type"] == "SaveImage"]
    used = set().union(*(feeding(graph, k) for k in saves))
    if cyclic(graph):
        found.append("The graph contains a cycle.")
    return found + slot_problems(profile, infos, used)


def cyclic(graph):
    """Detect any directed cycle in O(V + E) with iterative three-color DFS."""

    def feeders(key):
        return (
            v[0]
            for v in graph[key]["inputs"].values()
            if is_link(v) and v and isinstance(v[0], str) and v[0] in graph
        )

    state = {}  # 1 = visiting, 2 = done
    for start in graph:
        if state.get(start):
            continue
        stack = [(start, feeders(start))]
        state[start] = 1
        while stack:
            key, left = stack[-1]
            nxt = next(left, None)
            if nxt is None:
                state[key] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                return True
            elif not state.get(nxt):
                state[nxt] = 1
                stack.append((nxt, feeders(nxt)))
    return False


def offered(profile, infos, slot):
    """The enum values a slot accepts."""
    key, name = profile.slots[slot]
    info = infos[profile.graph[key]["class_type"]]
    return spec_of(inputs_of(info)[0][name])[2] or []


def fill_problem(profile, infos, slot, value):
    """Why a render's own value does not fit its slot, or None."""
    key, name = profile.slots[slot]
    info = infos[profile.graph[key]["class_type"]]
    return value_problem(value, inputs_of(info)[0][name])


ProfileName = Annotated[str, Field(pattern=PROFILE_NAME)]
