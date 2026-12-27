"""ComfyUI on loopback: a second upstream, used only to render with a chosen LoRA.

Upstream facts (ComfyUI 0.49.0 server.py and execution.py; LoRA Manager 1.3.1): POST /prompt
{prompt, prompt_id} accepts a client's own canonical UUID and echoes it, and answers 400 with
error.type for an invalid graph. GET /queue rows are [number, prompt_id, ...]. GET /history/<id>
is {} until the job ends, then {<id>: {outputs, status: {status_str, completed, messages}}}.
POST /free only sets flags and has an empty body. LoRA Manager's save-metadata answers
{"success": true} even when its file write failed, and a sidecar it creates for a file it has not
scanned lacks required fields, which hides the LoRA from its list: scan first, read back after.
"""

import json
import os
import re
from urllib.parse import quote

import httpx

from .client import RESPONSE_LIMIT, Problem, Uncertain, loopback_origin

SCAN_TIMEOUT = 600  # seconds: LoRA Manager hashes every new file
MANAGER = "/api/lm/loras/"
DEFAULT_URL = "http://127.0.0.1:8188"


class NotRunning(Uncertain):
    """The loopback port refuses connections: no ComfyUI runs there."""


def was_refused(error):
    """Whether the port refused the connection, unlike any other way to fail."""
    while error is not None and not isinstance(error, ConnectionRefusedError):
        error = error.__cause__ or error.__context__
    return error is not None


class ComfyClient:
    def __init__(self, transport=None):
        if os.getenv("FIZGIG_COMFY_URL", "").strip():
            self.url = loopback_origin("FIZGIG_COMFY_URL", DEFAULT_URL)
        else:  # unset, or left empty as in .env.example
            self.url = DEFAULT_URL
        self.http = httpx.Client(
            base_url=self.url, transport=transport, trust_env=False, timeout=60
        )

    def close(self):
        self.http.close()

    # -- requests

    def read(self, method, path, **options):
        try:
            with self.http.stream(method, path, **options) as r:
                data = bytearray()
                for chunk in r.iter_bytes(65536):
                    data.extend(chunk)
                    if len(data) > RESPONSE_LIMIT:
                        raise Uncertain("ComfyUI response exceeds the size limit.")
                return r.status_code, bytes(data)
        except httpx.HTTPError as e:
            raise (NotRunning if was_refused(e) else Uncertain)(
                f"No answer from ComfyUI at {self.url}. Check that it is running and "
                "FIZGIG_COMFY_URL."
            ) from None

    @staticmethod
    def parse(data, what):
        try:
            result = json.loads(data)
        except (ValueError, RecursionError):
            result = None
        if not isinstance(result, dict):
            raise Uncertain(f"Unexpected {what} answer from ComfyUI.")
        return result

    def get(self, path, what, **options):
        code, data = self.read("GET", path, **options)
        if code >= 500:
            raise Uncertain(f"ComfyUI error {code} on {what}.")
        if code != 200:
            raise Problem(f"ComfyUI rejected {what} (HTTP {code}).")
        return data

    # -- ComfyUI

    def version(self):
        """The reported version, or None. The rest of the reply (paths, argv) is dropped."""
        try:
            stats = self.parse(self.get("/system_stats", "version"), "version")
        except Problem:
            return None
        system = stats.get("system")
        value = system.get("comfyui_version") if isinstance(system, dict) else None
        if isinstance(value, str) and re.fullmatch(r"[\w.+-]{1,40}", value):
            return value
        return None

    def node_info(self, names):
        """/object_info for these node classes only (the full list can exceed the cap)."""
        found = {}
        for name in names:
            path = "/object_info/" + quote(name, safe="")
            info = self.parse(self.get(path, "node info"), "node info").get(name)
            found[name] = info if isinstance(info, dict) else None
        return found

    def queue(self):
        """Prompt ids running or waiting. An unreadable answer is never an empty queue."""
        reply = self.parse(self.get("/queue", "queue"), "queue")
        ids = []
        for part in ("queue_running", "queue_pending"):
            rows = reply.get(part)
            if not isinstance(rows, list) or not all(
                isinstance(r, list) and len(r) > 1 for r in rows
            ):
                raise Uncertain("Unexpected queue answer from ComfyUI.")
            ids += [r[1] for r in rows]
        return ids

    def history(self, prompt_id):
        """The finished job, or None while it has not finished (or was forgotten)."""
        reply = self.parse(self.get("/history/" + prompt_id, "history"), "history")
        job = reply.get(prompt_id)
        if job is not None and not isinstance(job, dict):
            raise Uncertain("Unexpected history answer from ComfyUI.")
        return job

    def submit(self, graph, prompt_id):
        """Queue one graph under our own prompt id. One attempt: anything but a matching
        acknowledgement is Uncertain, except a definite rejection."""
        code, data = self.read(
            "POST", "/prompt", json=dict(prompt=graph, prompt_id=prompt_id)
        )
        if 400 <= code < 500:
            raise Problem(f"ComfyUI rejected the graph ({rejection(data)}).")
        if code != 200 or self.parse(data, "queue").get("prompt_id") != prompt_id:
            raise Uncertain("ComfyUI did not confirm the render.")

    def image(self, filename, subfolder, kind):
        params = dict(filename=filename, subfolder=subfolder, type=kind)
        return self.get("/view", "image", params=params)

    def free(self):
        """Ask ComfyUI to unload its models once its queue is idle."""
        code, _ = self.read(
            "POST", "/free", json=dict(unload_models=True, free_memory=True)
        )
        if code != 200:
            raise Problem(f"ComfyUI rejected freeing its models (HTTP {code}).")

    # -- LoRA Manager

    def scan_loras(self, folder):
        """Let LoRA Manager register new files in one folder, given relative to its root."""
        reply = self.parse(
            self.get(
                MANAGER + "scan",
                "LoRA Manager scan",
                params=dict(folder=folder),
                timeout=SCAN_TIMEOUT,
            ),
            "LoRA Manager",
        )
        if reply.get("status") != "success":
            raise Problem("LoRA Manager did not finish its scan.")

    def lora_words(self, path):
        """The trigger words LoRA Manager holds for a file it has registered on disk."""
        reply = self.parse(
            self.get(
                MANAGER + "metadata", "LoRA metadata", params=dict(file_path=path)
            ),
            "LoRA Manager",
        )
        meta = reply.get("metadata")
        if (
            reply.get("success") is not True
            or reply.get("partial")
            or not isinstance(meta, dict)
        ):
            raise Problem("LoRA Manager has no readable metadata for a LoRA.")
        words = meta.get("trainedWords") or []
        if not isinstance(words, list):
            raise Problem("LoRA Manager returned unexpected trigger words.")
        return words

    def save_words(self, path, words):
        body = dict(file_path=path, civitai=dict(trainedWords=words))
        code, data = self.read("POST", MANAGER + "save-metadata", json=body)
        if code >= 500:
            raise Uncertain(f"LoRA Manager error {code} while saving trigger words.")
        if code != 200 or self.parse(data, "LoRA Manager").get("success") is not True:
            raise Problem("LoRA Manager rejected the trigger words.")


def rejection(data):
    """The error type of a 400 answer; its texts can hold paths and prompts."""
    try:
        kind = json.loads(data)["error"]["type"]
    except (ValueError, KeyError, TypeError, RecursionError):
        kind = None
    if isinstance(kind, str) and re.fullmatch(r"[a-z_]{1,60}", kind):
        return kind
    return "no reason given"
