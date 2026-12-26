"""A synthetic ComfyUI and LoRA Manager: routes from ComfyUI 0.49.0 and LoRA Manager 1.3.1.

Every value is made up. History, queue and view answers follow server.py and execution.py.
"""

import io
import json
from pathlib import Path
from urllib.parse import unquote

import httpx
from PIL import Image
from test_workbench import Fake
from waiting import settled

from fizgig_mcp import comfy_profiles
from fizgig_mcp.client import Client
from fizgig_mcp.comfy_client import ComfyClient
from fizgig_mcp.runner import Workbench
from fizgig_mcp.store import Store

EXAMPLE = Path(comfy_profiles.__file__).with_name("profiles.example.json")
SIZE = 256


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def node(required, output, optional=None, **extra):
    return dict(
        input=dict(required=required, optional=optional or {}),
        output=output,
        output_node=False,
        **extra,
    )


def number(kind, low, high):
    return [kind, dict(min=low, max=high)]


def node_infos(loras=()):
    """/object_info for the example profiles' nodes; V3 nodes list enums as COMBO options."""
    models = {"unet_name": [], "clip_name": [], "vae_name": []}
    for p in example()["profiles"].values():
        for n in p["graph"].values():
            for key, names in models.items():
                if key in n["inputs"]:
                    names.append(n["inputs"][key])
    size = dict(
        width=number("INT", 16, 16384),
        height=number("INT", 16, 16384),
        batch_size=number("INT", 1, 4096),
    )
    return {
        "UNETLoader": node(
            dict(
                unet_name=[models["unet_name"]],
                weight_dtype=[["default", "fp8_e4m3fn"], {}],
            ),
            ["MODEL"],
        ),
        "CLIPLoader": node(
            dict(
                clip_name=["COMBO", dict(options=models["clip_name"])],
                type=[["krea2", "moss_image"]],
            ),
            ["CLIP"],
            dict(device=[["default", "cpu"], {}]),
        ),
        "VAELoader": node(dict(vae_name=[models["vae_name"]]), ["VAE"]),
        "LoraLoaderModelOnly": node(
            dict(
                model=["MODEL"],
                lora_name=[list(loras)],
                strength_model=number("FLOAT", -100, 100),
            ),
            ["MODEL"],
        ),
        "SkipLayerGuidanceDiTSimple": node(
            dict(
                model=["MODEL", {}],
                double_layers=["STRING", {}],
                single_layers=["STRING", {}],
                start_percent=number("FLOAT", 0, 1),
                end_percent=number("FLOAT", 0, 1),
            ),
            ["MODEL"],
        ),
        "ModelSamplingAuraFlow": node(
            dict(model=["MODEL"], shift=number("FLOAT", 0, 100)), ["MODEL"]
        ),
        "CLIPTextEncode": node(
            dict(text=["STRING", dict(multiline=True)], clip=["CLIP", {}]),
            ["CONDITIONING"],
        ),
        "EmptyFlux2LatentImage": node(size, ["LATENT"]),
        "EmptySD3LatentImage": node(size, ["LATENT"]),
        "KSampler": node(
            dict(
                model=["MODEL", {}],
                seed=number("INT", 0, 2**64 - 1),
                steps=number("INT", 1, 10000),
                cfg=number("FLOAT", 0, 100),
                sampler_name=[["euler", "er_sde"], {}],
                scheduler=[["simple", "beta"], {}],
                positive=["CONDITIONING", {}],
                negative=["CONDITIONING", {}],
                latent_image=["LATENT", {}],
                denoise=number("FLOAT", 0, 1),
            ),
            ["LATENT"],
        ),
        "VAEDecode": node(dict(samples=["LATENT"], vae=["VAE"]), ["IMAGE"]),
        "SaveImage": dict(
            node(
                dict(images=["IMAGE", {}], filename_prefix=["STRING", {}]),
                [],
            ),
            output_node=True,
        ),
    }


def picture(size, shade):
    out = io.BytesIO()
    Image.new("RGB", size, (shade % 256, 40, 90)).save(out, "PNG")
    return out.getvalue()


class FakeComfy:
    def __init__(self, root):
        self.root = root  # the LoRA folder, or None for no LoRA scan
        self.infos = None  # None: built from the files in root
        self.calls = []
        self.prompts = []  # every accepted or lost /prompt body
        self.frees = []
        self.running = []  # prompt ids another client queued
        self.pending = []
        self.jobs = {}
        self.files = {}
        self.words = {}  # LoRA Manager: scanned file path -> trigger words
        self.scans = []
        self.saves = []
        self.fault = ""
        self.fault_at = 1  # the nth prompt (or trigger save) faults
        self.after_prompt = None
        self.render_size = None

    def loras(self):
        return [
            p.relative_to(self.root).as_posix()
            for p in sorted(self.root.rglob("*.safetensors"))
        ]

    def __call__(self, req):
        path = req.url.path
        self.calls.append((req.method, path))
        if self.fault == "down":
            raise httpx.ConnectError("refused") from ConnectionRefusedError()
        if path == "/system_stats":
            return httpx.Response(
                200,
                json=dict(
                    system=dict(comfyui_version="0.49.0", argv=["/private/main.py"])
                ),
            )
        if path.startswith("/object_info/"):
            name = unquote(path.removeprefix("/object_info/"))
            infos = self.infos or node_infos(self.loras())
            return httpx.Response(
                200, json={name: infos[name]} if name in infos else {}
            )
        if path == "/queue" and req.method == "GET":
            row = lambda i: [0, i, {}, {}, []]  # noqa: E731
            return httpx.Response(
                200,
                json=dict(
                    queue_running=list(map(row, self.running)),
                    queue_pending=list(map(row, self.pending)),
                ),
            )
        if path == "/prompt" and req.method == "POST":
            return self.prompt(json.loads(req.content))
        if path.startswith("/history/"):
            if self.fault == "flaky_history":
                self.fault = ""
                raise httpx.ReadTimeout("slow")
            key = path.removeprefix("/history/")
            job = self.jobs.get(key)
            return httpx.Response(200, json={key: job} if job else {})
        if path == "/view":
            if self.fault == "bad_image":
                return httpx.Response(200, content=b"not a png")
            q = req.url.params
            return httpx.Response(
                200, content=self.files[(q["subfolder"], q["filename"], q["type"])]
            )
        if path == "/free" and req.method == "POST":
            self.frees.append(json.loads(req.content))
            return httpx.Response(500 if self.fault == "free" else 200)
        if path.startswith("/api/lm/loras/"):
            return self.manager(path.removeprefix("/api/lm/loras/"), req)
        raise AssertionError(f"unexpected {req.method} {path}")

    def prompt(self, body):
        self.prompts.append(body)
        fault = self.fault if len(self.prompts) >= self.fault_at else ""
        if fault == "rejected":
            return httpx.Response(
                400,
                json=dict(
                    error=dict(type="prompt_outputs_failed_validation", details="/x/y"),
                    node_errors={},
                ),
            )
        if fault == "lost":
            raise httpx.ReadTimeout("lost response")
        if fault == "other_id":
            return httpx.Response(200, json=dict(prompt_id="someone-else"))
        key = body["prompt_id"]
        if fault != "vanish":
            self.jobs[key] = self.finish(body["prompt"], fault)
        if self.after_prompt:
            self.after_prompt(len(self.prompts))
        return httpx.Response(
            200, json=dict(prompt_id=key, number=len(self.prompts), node_errors={})
        )

    def finish(self, graph, fault):
        if fault in ("error", "error_once", "interrupted"):
            if fault == "error_once":
                self.fault = ""
            message = [
                "execution_interrupted"
                if fault == "interrupted"
                else "execution_error",
                dict(node_type="KSampler", exception_message="secret /x/y"),
            ]
            return dict(
                prompt=[],
                outputs={},
                status=dict(status_str="error", completed=False, messages=[message]),
            )
        save = next(k for k, n in graph.items() if n["class_type"] == "SaveImage")
        latent = next(n for n in graph.values() if "Latent" in n["class_type"])
        prefix = graph[save]["inputs"]["filename_prefix"]
        folder, _, stem = prefix.rpartition("/")
        size = (latent["inputs"]["width"], latent["inputs"]["height"])
        name = f"{stem}_00001_.png"
        self.files[(folder, name, "output")] = picture(
            self.render_size or size, len(self.prompts)
        )
        images = [dict(filename=name, subfolder=folder, type="output")]
        if fault == "two_images":
            images *= 2
        return dict(
            prompt=[],
            outputs={save: dict(images=images)},
            status=dict(status_str="success", completed=True, messages=[]),
        )

    def manager(self, route, req):
        """LoRA Manager: scan makes the sidecar; metadata is 404 without a readable one."""
        if self.fault == "no_manager":
            return httpx.Response(404)
        if route == "scan":
            self.scans.append(req.url.params["folder"])
            for name in self.loras():
                if name.startswith(req.url.params["folder"] + "/"):
                    # It keeps every path with forward slashes, also on Windows.
                    self.words.setdefault((self.root / name).as_posix(), [])
            return httpx.Response(200, json=dict(status="success"))
        if route == "metadata":
            words = self.words.get(req.url.params["file_path"])
            if words is None:
                return httpx.Response(404, json=dict(success=False, error="none"))
            return httpx.Response(
                200,
                json=dict(
                    success=True,
                    metadata=dict(trainedWords=words) if words else {},
                    partial=False,
                    offline=False,
                ),
            )
        assert (req.method, route) == ("POST", "save-metadata")
        body = json.loads(req.content)
        self.saves.append(body)
        fault = self.fault if len(self.saves) >= self.fault_at else ""
        if fault == "save_error":
            return httpx.Response(500, text="failed /x/y")
        if fault == "save_lost":
            raise httpx.ReadTimeout("lost response")
        if fault != "save_silent":  # the plugin answers success when its write failed
            self.words[body["file_path"]] = body["civitai"]["trainedWords"]
        return httpx.Response(200, json=dict(success=True, auto_tags=[]))


class FakeFizgig(Fake):
    def __init__(self, root):
        super().__init__(root)
        self.run_state = dict(running=False, state="idle", web_queue=dict(items=[]))

    def __call__(self, req):
        if req.url.path == "/api/run":
            self.calls.append((req.method, "run"))
            return httpx.Response(200, json=self.run_state)
        if req.url.path == "/api/checkpoints":
            files = sorted(self.root.glob("*.safetensors"))
            return httpx.Response(
                200,
                json=dict(
                    items=[
                        dict(path=str(p), kind="lora", size=9, run="subject")
                        for p in files
                    ]
                ),
            )
        return super().__call__(req)


def make_lab(tmp_path, monkeypatch):
    """(fizgig, comfy, workbench, lora root): two LoRAs already in ComfyUI, comfy granted."""
    loras = tmp_path / "comfy" / "loras"
    (loras / "set").mkdir(parents=True)
    for epoch in (1, 2):
        (loras / "set" / f"subjecta-{epoch:06d}.safetensors").write_bytes(
            b"lora-%d" % epoch
        )
    data = example()
    for p in data["profiles"].values():
        for slot in ("width", "height"):
            key, name = p["slots"][slot]
            p["graph"][key]["inputs"][name] = SIZE
    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps(data), encoding="utf-8")
    runs = tmp_path / "runs"
    runs.mkdir()
    for name, value in dict(
        FIZGIG_PASSWORD="fake-pw",
        FIZGIG_STATE=str(tmp_path / "store"),
        FIZGIG_ENABLE="comfy",
        FIZGIG_URL="http://localhost:9101",
        FIZGIG_LIBRARIES="{}",
        FIZGIG_REFERENCES="[]",
        FIZGIG_COMFY_PROFILES=str(profiles),
        FIZGIG_COMFY_LORAS=json.dumps([str(loras)]),
        FIZGIG_COMFY_URL="http://127.0.0.1:9188",
    ).items():
        monkeypatch.setenv(name, value)
    f = FakeFizgig(runs)
    comfy = FakeComfy(loras)
    c = Client(httpx.MockTransport(f))
    w = Workbench(c, Store(c.url))
    w.comfy = ComfyClient(httpx.MockTransport(comfy))
    return f, comfy, w, loras


def edit_profiles(tmp_path, change):
    path = tmp_path / "profiles.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data["profiles"])
    path.write_text(json.dumps(data), encoding="utf-8")


def finish(w, plan_id):
    reply = w.run_experiment(plan_id)
    assert "experiment_id" in reply, reply
    return settled(w, reply["experiment_id"])
