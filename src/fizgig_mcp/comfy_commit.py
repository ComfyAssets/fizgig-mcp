"""The git commit of the local ComfyUI checkout, for the record only.

ComfyUI reports a version but not its commit, and two checkouts of one version can render
differently. Its folder is looked for among the parents of the FIZGIG_COMFY_LORAS entries: the
one with comfyui_version.py, which must hold the version the running ComfyUI reports. This reads
the checkout on disk, so an update made since ComfyUI started without a version change shows too
early. Anything unclear is "unknown"; nothing here can fail a plan, and git uses no network.
"""

import os
import re
import subprocess

TIMEOUT = 5  # seconds for each git command
UNKNOWN = dict(comfyui_commit="unknown", comfyui_dirty=None)
VERSION_FILE = "comfyui_version.py"
# Users' own files: a deleted placeholder there does not change ComfyUI's code.
USER_FOLDERS = ("custom_nodes", "input", "models", "output", "temp", "user")


def git(folder, *args):
    """git's output, or None when it is missing, slow or fails. Never writes the index."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(folder), *args],
            stdin=subprocess.DEVNULL,  # ours is the MCP message stream
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            env=env | dict(GIT_OPTIONAL_LOCKS="0"),
            check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def disk_version(folder):
    try:
        text = (folder / VERSION_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    found = re.search(r"""^__version__\s*=\s*["']([^"']+)["']""", text, flags=re.M)
    return found[1] if found else None


def comfyui_commit(roots, version):
    """{comfyui_commit, comfyui_dirty} of the checkout around a LoRA root."""
    folders = dict.fromkeys(p for root in roots for p in root.parents)
    folder = next(
        (p for p in folders if version and disk_version(p) == version),
        None,
    )
    # A .git of its own: a plain copy inside another repository has that one's commit.
    if folder is None or not (folder / ".git").exists():
        return dict(UNKNOWN)
    head = git(folder, "rev-parse", "HEAD")
    if not head or not re.fullmatch(r"[0-9a-f]{40,64}", head):
        return dict(UNKNOWN)
    changed = git(
        folder,
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        ".",
        *(f":(exclude){name}" for name in USER_FOLDERS),
    )
    return dict(
        comfyui_commit=head[:12],
        comfyui_dirty=None if changed is None else changed != "",
    )
