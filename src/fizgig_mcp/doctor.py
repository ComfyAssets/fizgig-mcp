"""fizgig-mcp doctor: is this installation ready to use?

Read-only. It sends GET requests, plus the one login POST when a password is set, which is the
only way to learn whether the password works. It never opens the record store (opening it for
the server creates tables and marks interrupted jobs), takes no lock and starts no helper.

The report is meant to be pasted into a bug report: it holds no password or token, and
names configured paths by variable and position. The only paths in it are the settings file, the
state folder and the packaged example profiles, with the home folder written as ~.
"""

import json
import os
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import config
from .catalog import configured_libraries, configured_paths
from .client import Client, Problem, Uncertain
from .comfy_client import ComfyClient
from .comfy_profiles import load_profiles
from .face_scoring import fizgig_source, helper_python
from .gpu_busy import comfy_configured
from .grants import NAMES, enabled
from .review_files import safe_folder
from .store import state_folder, storage_limit

SETTINGS, UNREACHABLE, LOGIN, OPTIONAL = 3, 4, 5, 6
TIMEOUT = 10  # seconds per request
DATASET_GRANTS = {"masks", "prep", "screen", "captions", "remove", "recaption"}
LISTS = (
    "FIZGIG_REFERENCES",
    "FIZGIG_DATASETS",
    "FIZGIG_OUTPUTS",
    "FIZGIG_RENDERS",
    "FIZGIG_COMFY_LORAS",
)
EXAMPLE = Path(__file__).with_name("profiles.example.json")
SOURCES = {
    "option": "named with --config",
    "variable": "named by FIZGIG_CONFIG",
    "checkout": "the source checkout's .env",
    "user": "the per-user file",
}


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # ok, warn, fail or skip
    detail: str
    fix: str = ""
    code: int = 0  # the exit code a failure asks for


def ok(name, detail):
    return Check(name, "ok", detail)


def warn(name, detail, fix):
    return Check(name, "warn", detail, fix)


def skip(name, detail):
    return Check(name, "skip", detail)


def fail(name, code, detail, fix):
    return Check(name, "fail", detail, fix, code)


def private(text):
    """The text with the home folder written as ~."""
    try:
        home = str(Path.home())
    except RuntimeError:
        return text
    if home == Path(home).anchor:
        return text
    return re.sub(re.escape(home) + r"(?![\w.-])", "~", text)


def holds(test, path):
    """A path that cannot even be looked at fails its test."""
    try:
        return test(path)
    except (OSError, ValueError, RuntimeError):
        return False


def present(path):
    return holds(Path.exists, path)


# -- local settings


def check_source(source):
    if source.kind == "none":
        return warn(
            "settings",
            "No settings file. Only environment variables and defaults apply.",
            f"Create {source.path}, or name a file with --config or FIZGIG_CONFIG.",
        )
    where = f"{source.path} ({SOURCES[source.kind]})"
    if os.name == "posix" and source.path.stat().st_mode & 0o077:
        return warn(
            "settings",
            f"{where} is open to other users of this computer.",
            "Allow only yourself to read and change it (chmod 600).",
        )
    return ok("settings", where)


def check_grants():
    asked = {n for n in os.getenv("FIZGIG_ENABLE", "").split(",") if n.strip()}
    granted = enabled()
    detail = (
        "Allowed: " + ", ".join(sorted(granted)) if granted else "Execution is off."
    )
    if unknown := len(asked - NAMES):
        return warn(
            "grants",
            f"{detail} {unknown} name(s) in FIZGIG_ENABLE are unknown and ignored.",
            "Separate names with commas, without spaces. Known: "
            + ", ".join(sorted(NAMES)),
        )
    if granted & DATASET_GRANTS and not configured_paths("FIZGIG_DATASETS", list):
        return warn(
            "grants",
            detail + ". Dataset changes also need FIZGIG_DATASETS.",
            "Set FIZGIG_DATASETS to a JSON array of the folders the MCP may change.",
        )
    if "comfy" in granted and not comfy_configured():
        return warn(
            "grants",
            detail
            + ". ComfyUI renders also need FIZGIG_COMFY_PROFILES and FIZGIG_COMFY_LORAS.",
            "Set both, or remove comfy from FIZGIG_ENABLE.",
        )
    return ok("grants", detail)


def caption_reviews():
    try:
        value = json.loads(os.getenv("FIZGIG_CAPTION_REVIEWS", "{}"))
        return [Path(p) for p in value.values()]
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise Problem(
            "Invalid FIZGIG_CAPTION_REVIEWS. Expected a JSON object of run handles and folders."
        ) from None


def check_paths():
    found = [
        (f"FIZGIG_LIBRARIES {k}", Path.is_dir, p)
        for k, p in configured_libraries().items()
    ]
    # A reference may be one photo. Reviews follow the rule of the reader that imports them.
    tests = {"FIZGIG_REFERENCES": Path.exists}
    lists = [
        (name, tests.get(name, Path.is_dir), configured_paths(name, list))
        for name in LISTS
    ]
    lists.append(("FIZGIG_CAPTION_REVIEWS", safe_folder, caption_reviews()))
    found += [
        (f"{name} entry {i}", test, path)
        for name, test, paths in lists
        for i, path in enumerate(paths, 1)
    ]
    missing = [label for label, test, path in found if not holds(test, path)]
    if missing:
        return fail(
            "paths",
            SETTINGS,
            "Missing, or not a usable folder: " + ", ".join(missing) + ".",
            "Correct or remove these entries. Give absolute paths. Caption review folders "
            "must not be links. Fizgig and the MCP must see the same files.",
        )
    if not found:
        return skip("paths", "No folders configured.")
    return ok("paths", f"All {len(found)} configured paths are usable.")


def check_state():
    storage_limit()
    try:
        folder = state_folder()
    except RuntimeError:
        raise Problem("FIZGIG_STATE names an unknown home folder.") from None
    if present(folder):
        usable = folder.is_dir() and os.access(folder, os.R_OK | os.W_OK | os.X_OK)
        detail = f"{folder} exists."
    else:
        parent = next((p for p in folder.absolute().parents if present(p)), None)
        usable = bool(parent and parent.is_dir() and os.access(parent, os.W_OK))
        detail = f"{folder} will be created on the first start."
    if not usable:
        return fail(
            "state",
            SETTINGS,
            f"{folder} is not a folder you can write to.",
            "Correct its permissions or set FIZGIG_STATE to another folder.",
        )
    return ok("state", detail)


# -- Fizgig


def check_fizgig(transport=None):
    try:
        client = Client(transport)
    except Problem as e:
        yield fail(
            "fizgig",
            SETTINGS,
            str(e),
            "Correct FIZGIG_URL, or remove it for the default.",
        )
        yield skip("login", "Not checked: Fizgig's address is not valid.")
        return
    client.http.timeout = TIMEOUT
    try:
        try:
            client.connect()
        except Problem as e:
            yield fail(
                "fizgig",
                UNREACHABLE,
                str(e),
                "Start Fizgig on this computer and set FIZGIG_URL to its address.",
            )
            yield skip("login", "Not checked: Fizgig did not answer.")
            return
        yield ok("fizgig", f"Fizgig answers at {client.url}.")
        yield check_login(client)
    finally:
        client.close()


def check_login(client):
    password = bool(os.getenv("FIZGIG_PASSWORD"))
    try:
        client.authenticate()
        client.request("about", reauth=False)
    except Uncertain as e:
        return fail(
            "login",
            UNREACHABLE,
            str(e),
            "Check that Fizgig is running, then try again.",
        )
    except Problem as e:
        return fail(
            "login",
            LOGIN,
            str(e),
            "Correct FIZGIG_PASSWORD in the settings file, wait a minute (Fizgig delays "
            "repeated wrong passwords), then try again."
            if password
            else "Set FIZGIG_PASSWORD in the settings file.",
        )
    return ok("login", "Accepted." if password else "No password needed.")


# -- optional integrations


def check_python():
    if not os.getenv("FIZGIG_PYTHON", "").strip():
        return skip(
            "fizgig-python",
            "FIZGIG_PYTHON is not set. Face scoring and the tokenizer check are off.",
        )
    try:
        fizgig_source(helper_python())
    except (Problem, OSError, RuntimeError) as e:
        return fail(
            "fizgig-python",
            OPTIONAL,
            str(e) if isinstance(e, Problem) else "FIZGIG_PYTHON cannot be read.",
            "Set FIZGIG_PYTHON to the Python in Fizgig's venv, or remove it.",
        )
    return ok("fizgig-python", "Found, with Fizgig's source beside it. Not started.")


def comfy_renders():
    """Whether renders or LoRA copies are set up, or allowed. An address alone only makes
    ComfyUI's queue part of the GPU check."""
    return (
        "comfy" in enabled()
        or bool(os.getenv("FIZGIG_COMFY_PROFILES", "").strip())
        or bool(configured_paths("FIZGIG_COMFY_LORAS", list))
    )


def render_profiles():
    profiles, broken = load_profiles()
    if broken:
        raise Problem("Invalid render profile(s): " + ", ".join(sorted(broken)) + ".")
    if not configured_paths("FIZGIG_COMFY_LORAS", list):
        raise Problem("FIZGIG_COMFY_LORAS is empty.")
    return f"{len(profiles)} render profile(s)."


def check_comfy(transport=None):
    if not comfy_configured():
        return skip("comfyui", f"Not configured. Example profiles: {EXAMPLE}")
    client = None
    try:
        renders = render_profiles() if comfy_renders() else "Renders are not set up."
        client = ComfyClient(transport)
        client.http.timeout = TIMEOUT
        client.parse(client.get("/system_stats", "version"), "version")
    except Problem as e:
        return fail(
            "comfyui",
            OPTIONAL,
            str(e),
            "Start ComfyUI and check the FIZGIG_COMFY_ settings, or remove them. "
            f"Example profiles: {EXAMPLE}",
        )
    finally:
        if client is not None:
            client.close()
    return ok("comfyui", f"Answers at {client.url}. {renders}")


# -- the report


def guarded(name, check):
    """A malformed setting is a failed check, never a traceback."""
    try:
        return check()
    except Problem as e:
        return fail(name, SETTINGS, str(e), "Correct this setting, then try again.")


def run(explicit=None, transport=None, comfy_transport=None):
    try:
        source = config.load(explicit)
    except Problem as e:
        return [fail("settings", SETTINGS, str(e), "Nothing else was checked.")]
    return [
        check_source(source),
        guarded("grants", check_grants),
        guarded("paths", check_paths),
        guarded("state", check_state),
        *check_fizgig(transport),
        check_python(),
        guarded("comfyui", lambda: check_comfy(comfy_transport)),
    ]


def exit_code(checks):
    return min((c.code for c in checks if c.status == "fail"), default=0)


def report(checks, as_json):
    code = exit_code(checks)
    if as_json:
        rows = [{k: v for k, v in asdict(c).items() if k != "code"} for c in checks]
        return json.dumps(
            dict(
                version=config.package_version(),
                ok=code == 0,
                exit_code=code,
                checks=rows,
            ),
            indent=2,
        )
    lines = [f"fizgig-mcp {config.package_version()}"]
    for c in checks:
        lines.append(f"{c.status.upper():5} {c.name}: {c.detail}")
        if c.fix:
            lines.append(f"      {c.fix}")
    lines.append("Ready." if code == 0 else f"Not ready (exit code {code}).")
    return "\n".join(lines)


def main(explicit=None, as_json=False, **transports):
    checks = [
        replace(c, detail=private(c.detail), fix=private(c.fix))
        for c in run(explicit, **transports)
    ]
    print(report(checks, as_json))
    return exit_code(checks)
