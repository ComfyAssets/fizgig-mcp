import io
import math

from PIL import Image

from .client import Problem, Uncertain

PANES = ("baseline", "tweaked")


def identity(s):
    return {
        k: s[k]
        for k in (
            "family",
            "primary",
            "donor",
            "load_id",
            "primary_seq",
            "state",
            "frankenstein",
        )
    }


def pair_available(s):
    return bool(s["shown"]) and not any(
        s[k]
        for k in (
            "pending",
            "rendering",
            "baseline_skipped",
            "tweaked_skipped",
            "worker_busy",
            "nolora_busy",
        )
    )


def ensure_pair(s):
    if not pair_available(s):
        raise Uncertain("Studio has no stable complete pair.")


def render_body(plan, case):
    blocks = {
        key: dict(
            primary_enabled=True,
            primary_strength=plan["overrides"].get(key, 1.0),
            donor_enabled=False,
            donor_strength=0.0,
        )
        for key in plan["block_ids"]
    }
    return dict(
        panes="both",
        state=dict(
            blocks=blocks,
            **case,
            preview_width=plan["width"],
            preview_height=plan["height"],
            primary_scale=1.0,
            donor_scale=0.0,
            ref_image_path="",
            ref_megapixels=1,
            ref_strength=1,
        ),
    )


def png(data, size=None, preview=False):
    with Image.open(io.BytesIO(data), formats=["PNG"]) as img:
        if img.width * img.height > 16777216 or (size and img.size != size):
            raise Problem("Unexpected Studio image dimensions.")
        rgb = img.convert("RGB")
        rgb.info.clear()
        if preview:
            rgb.thumbnail((768, 768))
        out = io.BytesIO()
        rgb.save(out, "PNG")
        return out.getvalue()


def metrics(api, ref):
    try:
        raw = api("studio/metrics", ref=ref)
    except Uncertain:
        raise
    except Problem:
        return {"warning": "Metrics unavailable. Inspect both images."}
    result = {k: raw.get(k) for k in ("ref_set", "ref_face", "embedder", "like_match")}
    for name in ("grid", "texture", "clip", "sat", "like"):
        a, b = [raw.get(name + "_" + suffix) for suffix in ("base", "tweak")]
        if name == "like" and not raw.get("ref_face"):
            a = b = None
        a, b = [
            v if isinstance(v, (int, float)) and math.isfinite(v) else None
            for v in (a, b)
        ]
        result[name] = dict(
            baseline=a, tweaked=b, delta=None if None in (a, b) else b - a
        )
    return result


def shared_embedder(rows):
    """Return the common, nonblank model label, or None if scores cannot be combined."""
    labels = [row.get("embedder") for row in rows]
    if not labels or not isinstance(labels[0], str) or not labels[0].strip():
        return None
    return labels[0] if all(label == labels[0] for label in labels) else None


def score_references(api, refs):
    if not refs:
        return metrics(api, "")
    results = [metrics(api, ref) for ref in refs]
    if len(results) == 1:
        return results[0]
    scores = results[0].copy()
    scores["reference_count"] = len(results)
    scores["ref_face"] = all(r.get("ref_face") for r in results)
    scores["likeness_by_reference"] = [r.get("like") for r in results]
    if not shared_embedder(results) or any(
        r.get("like", {}).get("delta") is None for r in results
    ):
        scores["like"] = dict(baseline=None, tweaked=None, delta=None)
        scores["warning"] = (
            "A reference or face score is missing or embedders differ. Mean withheld."
        )
    else:
        scores["like"] = {
            k: sum(r["like"][k] for r in results) / len(results)
            for k in ("baseline", "tweaked", "delta")
        }
    return scores


def capture(client, s, images, refs=(), size=None):
    ensure_pair(s)
    token = client.session
    api = client.request
    gen = s["shown"]
    pictures = (
        [png(api("studio/image", which=k, gen=gen), size) for k in PANES]
        if images
        else []
    )
    scores = score_references(api, refs)
    after = api("studio/status")
    ensure_pair(after)
    if (
        token != client.session
        or identity(s) != identity(after)
        or after["shown"] != gen
    ):
        raise Uncertain("Studio changed during capture. Pair discarded.")
    return dict(
        generation=gen,
        load_id=s["load_id"],
        primary_seq=s["primary_seq"],
        metrics=scores,
    ), pictures
