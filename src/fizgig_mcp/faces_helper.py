"""Face similarities for score_two_subjects, run by Fizgig's own Python (FIZGIG_PYTHON -I).

Imports nothing from fizgig_mcp: the MCP's environment has no face packages and Fizgig's has
no fizgig_mcp. Reads one JSON request on stdin:

    {"source": "<Fizgig src folder>", "pad": 0.15, "min_face": 40,
     "subjects": [{"references": ["<photo>", ...]}, {"references": [...]}],
     "images": [{"key": "<opaque id>", "path": "<picture>"}, ...]}

and writes one JSON object on stdout: per-subject reference counts, each subject's
leave-one-out own-set median (its ceiling), the cross-subject centroid similarity, Fizgig's
AdaFace thresholds, and for each image key the similarity of every face to each subject's
centroid. Never paths, file names or embeddings. Errors are fixed codes. CPU only, read-only.

Fizgig facts (56dfb585, fizgig/face_utils.py): FaceDetector().detect_all(path) gives FaceInfo
with bbox (x1, y1, x2, y2); FaceEmbedder(backend="adaface").embed(path) and .embed_pil(image)
return the largest face's embedding ((embedding, bbox) for embed_pil), None without a face.
"""

import json
import os
import sys


class Failure(Exception):
    """A fixed error code for the MCP; never a message with paths."""


def emit(fd, payload):
    with os.fdopen(fd, "w") as out:
        out.write(json.dumps(payload))


def unit(np, v):
    v = np.asarray(v, dtype=np.float32)
    return v / (float(np.linalg.norm(v)) + 1e-9)


def references(np, embedder, paths):
    vectors = []
    for path in paths:
        try:
            v = embedder.embed(path)
        except Exception:
            v = None
        if v is not None:
            vectors.append(unit(np, v))
    return vectors


def own_median(np, vectors):
    """Median similarity of each photo to the centroid of the others (leave-one-out)."""
    if len(vectors) < 2:
        return None
    stack = np.stack(vectors)
    total = stack.sum(0)
    loo = [float(unit(np, total - v) @ v) for v in stack]
    return round(float(np.median(loo)), 4)


def faces(np, image_cls, detector, embedder, path, centroids, pad, min_face):
    from PIL import ImageOps

    with image_cls.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGB")
    width, height = img.size
    out = []
    for face in detector.detect_all(path):
        x1, y1, x2, y2 = face.bbox
        w, h = x2 - x1, y2 - y1
        if w < min_face or h < min_face:
            continue
        box = (
            max(0, int(x1 - pad * w)),
            max(0, int(y1 - pad * h)),
            min(width, int(x2 + pad * w)),
            min(height, int(y2 + pad * h)),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        v = embedder.embed_pil(img.crop(box))[0]
        if v is None:
            continue
        u = unit(np, v)
        out.append([round(float(u @ c), 4) for c in centroids])
    return out


def load(request):
    source = request["source"]
    subjects = request["subjects"]
    images = request["images"]
    if (
        not isinstance(source, str)
        or not isinstance(subjects, list)
        or len(subjects) != 2
        or not isinstance(images, list)
    ):
        raise Failure("bad_request")
    return source, subjects, images


def run(request):
    try:
        source, subjects, images = load(request)
        pad = float(request.get("pad", 0.15))
        min_face = float(request.get("min_face", 40))
    except Failure:
        raise
    except Exception:
        raise Failure("bad_request") from None
    sys.path.insert(0, source)
    try:
        import numpy as np
        from fizgig.face_utils import IDENTITY_THRESHOLDS, FaceDetector, FaceEmbedder
        from PIL import Image

        detector = FaceDetector(backend="insightface")
        embedder = FaceEmbedder(backend="adaface")
        ready = detector.available and embedder.available
    except Exception:
        raise Failure("fizgig_import") from None
    if not ready:
        raise Failure("embedder_unavailable")
    ref_vectors = [references(np, embedder, s["references"]) for s in subjects]
    if any(not v for v in ref_vectors):
        raise Failure("no_reference_faces")
    centroids = [unit(np, np.stack(v).mean(0)) for v in ref_vectors]
    scored = {}
    for item in images:
        key = str(item.get("key")) if isinstance(item, dict) else ""
        try:
            found = faces(
                np, Image, detector, embedder, item["path"], centroids, pad, min_face
            )
            scored[key] = {"faces": found}
        except Exception:
            scored[key] = {"error": "unreadable"}
    thresholds = IDENTITY_THRESHOLDS["adaface"]
    return {
        "ok": True,
        "embedder": "adaface",
        "thresholds": {
            "match": float(thresholds["match"]),
            "borderline": float(thresholds["borderline"]),
        },
        "subjects": [
            {
                "references": len(s["references"]),
                "reference_faces": len(v),
                "own_median": own_median(np, v),
            }
            for s, v in zip(subjects, ref_vectors, strict=True)
        ],
        "cross_similarity": round(float(centroids[0] @ centroids[1]), 4),
        "images": scored,
    }


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # Libraries print to stdout (model loading); keep the real stdout for the one JSON reply.
    reply = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        payload = run(json.loads(sys.stdin.read()))
        status = 0
    except Failure as e:
        payload, status = {"ok": False, "error": str(e)}, 2
    except Exception:
        payload, status = {"ok": False, "error": "bad_request"}, 2
    emit(reply, payload)
    sys.exit(status)


if __name__ == "__main__":
    main()
