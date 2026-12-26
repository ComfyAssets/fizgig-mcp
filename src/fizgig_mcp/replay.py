"""Open a saved Studio setup and render it the way the Fizgig web UI does.

Upstream mapping at shootthesound/Fizgig 80b90f5, src/fizgig/web/static/app.js:
studioSetupLoad -> studioSetupApply -> studioStart -> studioLoadBody / studioState / studioRender.

* family: the setup's family selects the layout. A family change resets every block to
  {pe: true, ps: 1, de: true, ds: 1}; otherwise blocks keep their current values.
* values: each repair_<name>_var sets one control. A missing key leaves the control as it
  was and a SELECT value outside its options is skipped, so the result would depend on the
  page's previous state. Replay therefore requires every key a still render reads.
* blocks: only IDs in the layout are applied: {pe: !!primary_enabled, ps: Number(...),
  de: !!donor_enabled, ds: Number(...)}. Missing IDs keep their previous slider.
* repair_dit_choice_var: "base" ticks "full", anything else "fast". The load sends
  fast = (choice != "full"). Families that follow the Samples tab force fast upstream.
* load (studioLoadBody): family, primary.trim(), donor.trim(), fast, turbo (checkbox,
  "Reuse unchanged blocks"), negative.trim(), h3_model "", base "", canvas null,
  frankenstein from the page's own tick (not in the setup; replay loads without it).
* render (studioState): prompt.trim(), seed parseInt (0 means a random seed),
  preview_width/height Number(select)||768, primary_scale/donor_scale/ref_megapixels/
  ref_strength Number() with a default of 1 when not finite, ref_image_path "" unless the
  family shows a reference row. studioRender adds panes ("both" with both panes shown),
  mix {primary: null, donor: null} without a mix, and the setup itself, which only
  "Save every render" stores. Replay omits that copy; it does not reach the worker.
* web: kf (H3 keyframes), region (song section), mix and dmix (epoch / LoRA mixes) are
  applied after the load. Replay refuses any that are active, as it refuses a donor, a
  reference image and the audio toggles (pb_on, src_on, sound_on).
* Model preferences stay external, but the plan binds the choices the page keys a load on
  (studioLoadKey: render_choice, follow_ck, follow_look, follow_turbo) and the sampler options.
* Privacy: prompt and negative text from a setup never reach tool output or records. Both read
  as {length, sha256}; a prompt equal to the comparison pair's prompt is shown as is.
* Text and numbers: prompt and negative are textareas, so CRLF and lone CR read as LF before
  trim(). Number() accepts more than Python's float and less (no Unicode digits), so replay
  accepts only the ASCII decimal grammar both read alike and refuses anything else.
* repair_ref_mp_var is a SELECT over "0.25", "0.5", "1.0" and "2.0"; older MCP saves wrote "1".
  Without a reference image it does not reach the pixels (generate_baseline ignores it), so it
  is not compared.
"""

import hashlib
import io
import math
import re
from typing import Annotated

from PIL import Image, ImageChops, ImageStat
from pydantic import Field

from .catalog import Handle, sha
from .client import Problem, digest
from .jobs import check, js_trim
from .studio import identity, shared_embedder

SetupName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9 _-]{0,63}$")]

REQUIRED = (
    "primary",
    "donor",
    "primary_scale",
    "donor_scale",
    "prompt",
    "seed",
    "width",
    "height",
    "negative",
    "turbo",
    "ref_path",
    "ref_mp",
    "ref_strength",
    "dit_choice",
)
AUDIO = ("pb_on", "src_on", "sound_on")
NUMBER = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
REF_MP = ("0.25", "0.5", "1.0", "2.0", "1")
TEXT_LIMIT = 2048
PANES = ("baseline", "tweaked")
METRICS = ("grid", "texture", "clip", "sat", "like")
# Donor controls have no effect without a donor (upstream same_as_baseline ignores them).
COMPARED = (
    "family",
    "prompt",
    "seed",
    "width",
    "height",
    "negative",
    "fast",
    "turbo",
    "primary_scale",
    "ref_strength",
)


def textarea(value):
    """A textarea's value as the page reads it: line breaks normalized to LF, then trim()."""
    return js_trim(value.replace("\r\n", "\n").replace("\r", "\n"))


def fingerprint(value):
    return dict(
        length=len(value), sha256=hashlib.sha256(value.encode()).hexdigest()[:12]
    )


def shown(key, value, known=None):
    """The public form of one control. Setup text is never shown: a prompt or negative reads
    as its fingerprint, except a prompt equal to the comparison pair's, which the MCP holds."""
    if key == "prompt" and value == known:
        return value
    if key in ("prompt", "negative"):
        return fingerprint(value)
    return value


def text(values, key):
    name = f"repair_{key}_var"
    check(
        name in values,
        f"Setup lacks {name}. Studio would keep its current control. Replay refused.",
    )
    check(isinstance(values[name], str), f"Setup {name} is not text.")
    return values[name]


def flag(value, name):
    check(isinstance(value, bool), f"Setup {name} is not true or false.")
    return value


def number(value, name, bounded=False):
    plain = isinstance(value, (int, float)) and not isinstance(value, bool)
    check(
        plain or (isinstance(value, str) and NUMBER.fullmatch(js_trim(value))),
        f"Setup {name} is not a plain ASCII number. Studio may read it differently.",
    )
    x = float(js_trim(value) if isinstance(value, str) else value)
    check(math.isfinite(x), f"Setup {name} is not finite.")
    check(not bounded or 0 <= x <= 2, f"Setup {name} must be within 0–2.")
    return x


def seed(value):
    raw = js_trim(str(value)) if isinstance(value, (str, int)) else ""
    check(
        not isinstance(value, bool) and re.fullmatch(r"[0-9]{1,10}", raw),
        "Setup seed is not a number.",
    )
    check(
        int(raw) != 0, "Setup seed 0 renders a random seed in Studio. Replay refused."
    )
    check(int(raw) <= 4294967295, "Setup seed is out of range.")
    return int(raw)


def size(value, sizes, name):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    check(
        isinstance(value, (str, int))
        and not isinstance(value, bool)
        and str(value) in sizes,
        f"Setup {name} is not a supported Studio size.",
    )
    return int(str(value))


def reference_size(value):
    # The SELECT takes only its option strings; a number reads as JavaScript's String(value).
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    raw = value if isinstance(value, str) else str(value)
    check(
        isinstance(value, (str, int, float))
        and not isinstance(value, bool)
        and raw in REF_MP,
        "Setup reference size is not one of Studio's options.",
    )
    return float(raw)


def unsupported(d):
    values = d["values"]
    check(not js_trim(text(values, "donor")), "Setup uses a donor LoRA. Not supported.")
    check(
        not js_trim(text(values, "ref_path")),
        "Setup uses a reference image. Not supported.",
    )
    for key in AUDIO:
        name = f"repair_{key}_var"
        check(not values.get(name), f"Setup enables {name}. Not supported.")
    web = d.get("web") or {}
    check(isinstance(web, dict), "Setup web settings are malformed.")
    kf = web.get("kf") or {}
    check(
        isinstance(kf, dict) and not any(kf.values()),
        "Setup uses keyframes. Not supported.",
    )
    check(not web.get("region"), "Setup uses a song section. Not supported.")
    mix, dmix = web.get("mix") or {}, web.get("dmix") or {}
    check(isinstance(mix, dict) and isinstance(dmix, dict), "Setup mix is malformed.")
    check(
        not (mix.get("mode") == "mix" and mix.get("rows"))
        and mix.get("mode") != "epochs"
        and not dmix.get("on"),
        "Setup uses a LoRA mix or epoch blend. Not supported.",
    )


def blocks(d, ids):
    raw = d.get("blocks")
    check(
        isinstance(raw, dict) and set(raw) == set(ids),
        "Setup block IDs differ from the family layout. Studio would keep sliders it lacks.",
    )
    result = {}
    for key in ids:
        b = raw[key]
        check(isinstance(b, dict), f"Setup block {key} is malformed.")
        result[key] = dict(
            primary_enabled=flag(b.get("primary_enabled"), f"block {key}"),
            primary_strength=number(b.get("primary_strength"), f"block {key}", True),
            donor_enabled=flag(b.get("donor_enabled"), f"block {key}"),
            donor_strength=number(b.get("donor_strength"), f"block {key}"),
        )
    return result


def controls(d, path, family, layout):
    """The load and render inputs Studio derives from a setup, or a Problem."""
    check(isinstance(d, dict) and d.get("fizgig_repair_setup"), "Not a Studio setup.")
    check(d.get("family") == family, "Setup family differs from the checkpoint.")
    values = d.get("values")
    check(isinstance(values, dict), "Setup values are malformed.")
    for key in REQUIRED:
        name = f"repair_{key}_var"
        check(
            name in values,
            f"Setup lacks {name}. Studio would keep its current control. Replay refused.",
        )
    unsupported(d)
    check(
        js_trim(text(values, "primary")) == str(path),
        "Setup primary LoRA is not this checkpoint.",
    )
    prompt = textarea(text(values, "prompt"))
    check(0 < len(prompt) <= TEXT_LIMIT, "Setup prompt is empty or too long.")
    negative = textarea(text(values, "negative"))
    check(len(negative) <= TEXT_LIMIT, "Setup negative prompt is too long.")
    sizes = layout["sizes"]
    return dict(
        family=family,
        prompt=prompt,
        seed=seed(values["repair_seed_var"]),
        width=size(values["repair_width_var"], sizes, "width"),
        height=size(values["repair_height_var"], sizes, "height"),
        negative=negative,
        fast=text(values, "dit_choice") != "base",
        turbo=flag(values["repair_turbo_var"], "repair_turbo_var"),
        primary_scale=number(values["repair_primary_scale_var"], "primary scale", True),
        donor_scale=number(values["repair_donor_scale_var"], "donor scale"),
        ref_megapixels=reference_size(values["repair_ref_mp_var"]),
        ref_strength=number(values["repair_ref_strength_var"], "reference strength"),
        blocks=blocks(d, [b["id"] for g in layout["groups"] for b in g["blocks"]]),
    )


def load_body(c, path):
    return dict(
        family=c["family"],
        primary=str(path),
        donor="",
        fast=c["fast"],
        turbo=c["turbo"],
        negative=c["negative"],
        h3_model="",
        base="",
        canvas=None,
        frankenstein=False,
    )


def replay_body(c):
    return dict(
        state=dict(
            blocks=c["blocks"],
            seed=c["seed"],
            prompt=c["prompt"],
            preview_width=c["width"],
            preview_height=c["height"],
            ref_image_path="",
            ref_megapixels=c["ref_megapixels"],
            ref_strength=c["ref_strength"],
            primary_scale=c["primary_scale"],
            donor_scale=c["donor_scale"],
        ),
        panes="both",
        mix=dict(primary=None, donor=None),
    )


def pair_controls(data, block_ids):
    """The controls compare() sent for a saved pair, in the same normalized form."""
    s = data["settings"]
    return dict(
        family=s["family"],
        prompt=data["case"]["prompt"],
        seed=data["case"]["seed"],
        width=s["width"],
        height=s["height"],
        negative="",
        fast=s.get("fast", True),
        turbo=s.get("turbo", False),
        primary_scale=1.0,
        ref_strength=1.0,
        blocks={k: [True, float(s["overrides"].get(k, 1.0))] for k in block_ids},
    )


def differences(setup, pair):
    """Rows for each differing control, in public form. A block missing on one side is None."""
    rows = [
        dict(control=k, setup=shown(k, setup[k]), pair=shown(k, pair[k]))
        for k in COMPARED
        if setup[k] != pair[k]
    ]
    keys = list(setup["blocks"]) + [
        k for k in pair["blocks"] if k not in setup["blocks"]
    ]
    for key in keys:
        mine, theirs = setup["blocks"].get(key), pair["blocks"].get(key)
        if mine != theirs:
            rows.append(dict(control=f"block {key}", setup=mine, pair=theirs))
    return rows


def sliders(c):
    return {
        k: [b["primary_enabled"], b["primary_strength"]] for k, b in c["blocks"].items()
    }


def pixel_stats(a, b):
    with Image.open(io.BytesIO(a)) as x, Image.open(io.BytesIO(b)) as y:
        if x.size != y.size:
            return dict(size_differs=True)
        diff = ImageChops.difference(x.convert("RGB"), y.convert("RGB"))
        stat = ImageStat.Stat(diff)
        return dict(
            mean_abs=round(sum(stat.mean) / len(stat.mean), 6),
            max_abs=max(high for _, high in stat.extrema),
        )


def metric_deltas(original, replay):
    """Replay minus original per pane, and a warning when likeness scores are not comparable."""
    same_embedder = shared_embedder((original, replay)) is not None
    result = {}
    for name in METRICS:
        a, b = original.get(name) or {}, replay.get(name) or {}
        result[name] = {
            pane: None
            if None in (a.get(pane), b.get(pane))
            or (name == "like" and not same_embedder)
            else round(b[pane] - a[pane], 6)
            for pane in PANES
        }
    scored = any(
        (m.get("like") or {}).get(pane) is not None
        for m in (original, replay)
        for pane in PANES
    )
    warning = (
        "Likeness deltas withheld: the face embedder is unknown or differs between runs."
        if scored and not same_embedder
        else None
    )
    return result, warning


class Replay:
    def replay_studio_setup(
        self,
        checkpoint: Handle,
        name: SetupName,
        compare_pair: Handle | None = None,
    ):
        """Preview opening a saved Fizgig setup and rendering it as the Studio UI does: one baseline and tweaked pair. Optionally compare it with a verified pair of the same checkpoint. Runs under the studio permission via run_experiment."""
        check(name == name.strip(), "Remove trailing spaces.")
        refs = []
        if compare_pair:
            refs = self.store.get("pair", compare_pair)["settings"].get(
                "references", []
            )
        return self.preview(
            dict(
                operation="replay",
                checkpoint=checkpoint,
                name=name,
                compare_pair=compare_pair,
                references=refs,
            )
        )

    def read_setup(self, name):
        names = [x["name"] for x in self.api("studio/setups")["setups"]]
        check(name in names, "No setup with that name. Check Studio's setup list.")
        return self.api("studio/setup", name=name)

    def replay_plan(self, args, path, info):
        """Planning-only checks: reads the setup, never loads, renders or writes."""
        layout = info["layout"]
        check(
            info["can_compare"], "Replay requires a supported still-image LoRA family."
        )
        data = self.read_setup(args["name"])
        c = controls(data, path, info["family"], layout)
        mine = {k: v for k, v in c.items() if k != "blocks"}
        mine["blocks"] = sliders(c)
        known = None
        if args["compare_pair"]:
            known = self.store.get("pair", args["compare_pair"])["case"]["prompt"]
        public = {k: shown(k, v, known) for k, v in mine.items()}
        result = dict(
            setup_name=args["name"],
            setup_sha256=digest(data),
            controls=public,
            cases=[dict(prompt=public["prompt"], seed=c["seed"])],
            width=c["width"],
            height=c["height"],
            primary_scale=c["primary_scale"],
        )
        if args["compare_pair"]:
            result["comparison"] = self.replay_comparison(args, path, mine)
        return result

    def replay_comparison(self, args, path, mine):
        key = args["compare_pair"]
        data = self.store.get("pair", key)
        record = self.get_experiment(data["experiment_id"])
        check(
            record["plan"]["operation"] in ("studio", "sweep")
            and any(x["pair"] == key for x in record["pairs"]),
            "Choose a verified comparison pair.",
        )
        s = data["settings"]
        check(
            self.resolve(s["checkpoint"]) == path and s["source_sha256"] == sha(path),
            "Pair comes from another checkpoint or file version.",
        )
        # The pair's own layout: blocks the setup lacks or adds are differences.
        rows = differences(mine, pair_controls(data, record["plan"]["block_ids"]))
        return dict(pair=key, controls_match=not rows, differences=rows)

    def replay(self, r, path, refs, token, guard):
        p = r["plan"]
        data = self.read_setup(p["setup_name"])
        check(
            digest(data) == p["setup_sha256"],
            "Setup changed after preview. Preview again.",
        )
        c = controls(data, path, p["family"], self.layout(p["family"]))
        s = self.studio_load(p, path, token, guard, load_body(c, path))
        expected = identity(s)
        _, result, pictures = self.studio_render(
            p, replay_body(c), refs, token, expected, s["shown"], distinct=False
        )
        case = p["cases"][0]
        result.update(
            case=case,
            experiment_id=r["experiment_id"],
            settings={k: v for k, v in p.items() if k not in ("cases", "block_ids")},
            sha256=[self.store.image(x) for x in pictures],
        )
        pair = self.store.handle("pair", result)
        # Keep the verified pair before the optional analysis, which reads older snapshots.
        r["pairs"].append(dict(pair=pair, **case, metrics=result["metrics"]))
        r["completed"] = 1
        self.save(r)
        if p.get("comparison"):
            r["reproduction"] = self.reproduction(p, result)
            self.save(r)

    def pane_pixels(self, a, b):
        """Decoded RGB comparison of two snapshots, or why it was not possible."""
        try:
            stats = pixel_stats(self.store.read_image(a), self.store.read_image(b))
        except (OSError, Problem):
            return dict(unavailable="Snapshot missing or corrupt. Pixels not compared.")
        stats["identical"] = not stats.get("size_differs") and stats["max_abs"] == 0
        return stats

    def reproduction(self, p, result):
        comparison = p["comparison"]
        original = self.store.get("pair", comparison["pair"])
        panes = list(zip(PANES, original["sha256"], result["sha256"], strict=True))
        match = {pane: a == b for pane, a, b in panes}
        pixels = {pane: self.pane_pixels(a, b) for pane, a, b in panes if a != b}
        identical = {
            pane: True if match[pane] else pixels[pane].pop("identical", None)
            for pane in PANES
        }
        deltas, warning = metric_deltas(original["metrics"], result["metrics"])
        if not comparison["controls_match"]:
            verdict = "controls differ"
            note = "The setup's controls differ from the pair. Not a reproduction."
        elif None in identical.values():
            verdict = "unverified"
            note = (
                "An original snapshot is missing or corrupt. The replay pair is kept."
            )
        elif all(match.values()):
            verdict = "exact"
            note = "Both panes are byte-identical to the original pair."
        elif all(identical.values()):
            verdict = "exact"
            note = "Decoded pixels are identical. The PNG bytes differ (encoding only)."
        else:
            verdict = "pixels differ"
            note = (
                "Controls match but pixels differ. GPU nondeterminism, a changed "
                "model preference or a different load path can cause this."
            )
        result = dict(
            pair=comparison["pair"],
            verdict=verdict,
            controls_match=comparison["controls_match"],
            differences=comparison["differences"],
            sha256_match=match,
            pixels_identical=identical,
            metric_deltas=deltas,
            pixels=pixels,
            note=note,
        )
        if warning:
            result["warning"] = warning
        return result
