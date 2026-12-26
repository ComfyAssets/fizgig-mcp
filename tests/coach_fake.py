"""A synthetic Fizgig for trigger tests: two epochs, labelled blocks, a linear likeness model."""

import io
import json
import random
from pathlib import Path

import httpx
from PIL import Image
from test_workbench import Fake

from fizgig_mcp.catalog import sha
from fizgig_mcp.client import Client
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store
from fizgig_mcp.training import signature

BLOCKS = [f"b{n}" for n in range(6)]
EMBEDDER = "AdaFace (synthetic)"


class CoachFake(Fake):
    def __init__(self, root):
        super().__init__(root)
        self.embedder = EMBEDDER
        self.paths = [root / f"subject-{n:06d}.safetensors" for n in (1, 2)]
        for n, path in enumerate(self.paths):
            path.write_bytes(b"synthetic epoch %d" % n)
        self.path = self.paths[0]
        self.report = root / "subject-000001_test_profile.html"
        self.values = dict(
            CAPTION_TRIGGER_WORD="token",
            FAMILY_DOP=True,
            FAMILY_REG_ON=False,
            FAMILY_DOP_CLASS="woman",
        )
        self.labels = {b: f"Block {b[1:]}" for b in BLOCKS}
        # Similarity each block adds at strength 1, for prompts with and without the trigger.
        self.trigger = dict.fromkeys(BLOCKS, 0.11)
        self.plain = dict.fromkeys(BLOCKS, 0.01)
        self.by_epoch = {}  # path -> (trigger, plain), overriding the two above
        self.jitter = {}  # seed -> similarity added to every LoRA render
        self.frozen = False  # the LoRA draws one composition whatever the seed
        self.stop_after = None  # renders before Studio reports an error
        self.status["primary_blocks"] = list(BLOCKS)
        folder = root / "dataset"
        folder.mkdir()
        for n in range(3):
            photo = folder / f"{n}.png"
            photo.write_bytes(b"training photo %d" % n)
            self.gallery.append(str(photo))
        self.write_range(0.60)

    def write_range(self, p25):
        folder = self.root / "dataset"
        extra = folder / "other.png"
        extra.write_bytes(b"another training photo")
        names = [Path(p).name for p in self.gallery]
        sig, count = signature(folder, names)
        (self.root / "sample").mkdir(exist_ok=True)
        (self.root / "sample" / "likeness_subject.json").write_text(
            json.dumps(
                dict(
                    baselines=names,
                    embedder_label=self.embedder,
                    real=dict(p25=p25, median=0.7, p75=0.75, best=0.9, n=count),
                    real_sig=sig,
                    scores={},
                )
            ),
            encoding="utf-8",
        )

    def state(self):
        return self.posts[-1][1]["state"]

    def strengths(self, pane):
        blocks = self.state()["blocks"]
        return {
            b: 1.0 if pane == "baseline" else blocks[b]["primary_strength"]
            for b in BLOCKS
        }

    def similarity(self, pane):
        state = self.state()
        pair = self.by_epoch.get(self.status["primary"], (self.trigger, self.plain))
        weights = pair["token" not in state["prompt"]]
        on = self.strengths(pane)
        moved = any(on.values())
        return (
            0.01
            + sum(weights[b] * on[b] for b in BLOCKS)
            + (self.jitter.get(state["seed"], 0) if moved else 0)
        )

    def picture(self, pane):
        """The base draws a new composition per seed. A frozen LoRA repeats its own."""
        state, on = self.state(), self.strengths(pane)
        lora = any(on.values())
        # The name, not the path: pytest's folder changes per run and would reseed the picture.
        epoch = lora and Path(self.status["primary"]).name
        key = [state["prompt"], epoch, sorted(on.items())]
        if not (lora and self.frozen):
            key.append(state["seed"])
        noise = random.Random(json.dumps(key))
        small = Image.frombytes("RGB", (8, 8), noise.randbytes(192))
        out = io.BytesIO()
        small.resize((256, 256), Image.Resampling.NEAREST).save(out, "PNG")
        return out.getvalue()

    def measure(self, req):
        assert req.headers["cookie"] == "auth=ok"
        self.gets.append("studio/metrics")
        self.scored.append(req.url.params["ref"])
        body = dict(
            embedder=self.embedder,
            ref_set=True,
            ref_face=True,
            like_base=self.similarity("baseline"),
            like_tweak=self.similarity("tweaked"),
        )
        for name, (base, lora) in dict(
            sat=(55, 70), clip=(0.1, 1.5), texture=(170, 110), grid=(1.08, 1.05)
        ).items():
            for pane, suffix in (("baseline", "base"), ("tweaked", "tweak")):
                moved = any(self.strengths(pane).values())
                body[f"{name}_{suffix}"] = lora if moved else base
        return httpx.Response(200, json=body)

    def __call__(self, req):
        path = req.url.path.removeprefix("/api/")
        if path == "studio/metrics" and req.url.params.get("ref"):
            return self.measure(req)  # the parent model knows only block "a"
        reply = super().__call__(req)
        if req.method != "GET" or reply.status_code != 200:
            return reply
        if path == "studio/image":
            return httpx.Response(200, content=self.picture(req.url.params["which"]))
        if path not in ("studio/layout", "runs", "checkpoints", "studio/status"):
            return reply
        data = reply.json()
        if path == "studio/layout":
            data["groups"] = [
                dict(blocks=[dict(id=b, label=self.labels[b]) for b in BLOCKS])
            ]
        elif path == "runs":
            data["runs"][0]["values"] = self.values
        elif path == "checkpoints":
            data["items"] = [
                dict(path=str(p), kind="lora", size=9, run="subject")
                for p in self.paths
            ]
        elif (
            self.stop_after is not None
            and sum(p == "studio/render" for p, _ in self.posts) > self.stop_after
        ):
            data["error"] = "out of memory"
        return httpx.Response(200, json=data)

    def profile_report(self, groups, gain, singles=(), verified=True):
        """Sidecar and report as Fizgig writes them; singles are (block, likeness, bleed)."""
        from test_recommend import page

        def share(value):
            return dict(change=0.3, score=value)

        rows = [
            dict(
                id=g["blocks"][0],
                label=g["label"],
                blocks=g["blocks"],
                verdict=g["verdict"],
                alone={k: share(v) for k, v in g["alone"].items()},
                left_out={k: share(v) for k, v in g["left_out"].items()},
            )
            for g in groups
        ]
        side = dict(
            hash=sha(self.path),
            version=2,
            architecture="test",
            profile_kind="rendered",
            groups=rows,
            gain=gain,
            rank_for={"0.95": 4, "0.99": 8},
            top_active_blocks=[],
        )
        self.report.with_suffix(".json").write_text(json.dumps(side), encoding="utf-8")
        tags = "".join(
            f'<div class="cell tag-{g["verdict"]}"><b>Only {g["label"]}</b>'
            for g in groups
        )
        text = (
            (
                f'<meta name="fizgig-lora-hash" content="{sha(self.path)}">'
                if verified
                else ""
            )
            + '<div class="lab">Rank holding 95%</div><div class="big">4</div>'
            + '<div class="lab">Rank holding 99%</div><div class="big">8</div>'
            + tags
            + "<h2>Bleed check: “a photo of a woman”</h2>"
            + "<div>Prompt: token, a photo of a woman · 2 seed(s) · 768×768. </div>"
            + page(
                [
                    (g["label"], g["left_out"]["trigger"], g["left_out"]["class"])
                    for g in groups
                ],
                [(self.labels[b], like, bleed) for b, like, bleed in singles],
            )
        )
        self.report.write_text(text, encoding="utf-8")


def coach_lab(tmp_path, monkeypatch, fake=CoachFake):
    for name, value in dict(
        FIZGIG_PASSWORD="fake-pw",
        FIZGIG_STATE=str(tmp_path / "store"),
        FIZGIG_ENABLE="sweep",
        FIZGIG_URL="http://localhost:9101",
        FIZGIG_LIBRARIES="{}",
        FIZGIG_REFERENCES="[]",
    ).items():
        monkeypatch.setenv(name, value)
    f = fake(tmp_path)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    run = w.list_runs()["runs"][0]["run"]
    items = w.list_checkpoints(run=run)["items"]
    return f, w, [x["checkpoint"] for x in items]
