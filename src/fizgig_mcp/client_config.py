"""fizgig-mcp config CLIENT: how to connect an MCP client to this installation.

It prints and writes nothing. The entry holds two paths, the installed program and its settings
file, so no password, grant or approval rule can end up in a client's configuration.
"""

import json
import os
import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import config
from .client import Problem

SERVER = "fizgig"  # the name of the entry, and the prefix clients give the tools
# Shells expand some of these in quoted text, and clients expand others in their own files.
EXPANDED = re.compile(r"[$%`{]")
# PowerShell runs $(...) inside double quotes and also ends them at a curly quote. Only paths made
# of these characters go into a Windows command.
WINDOWS_PLAIN = re.compile(r"[\w :\\/.,+()~-]+")


@dataclass(frozen=True)
class Client:
    title: str
    file: str  # the user-wide configuration file
    shape: Literal["mcpServers", "codex", "opencode"] = "mcpServers"
    add: str = ""  # the native command, when there is one
    replaces: bool = False  # it overwrites an entry of the same name without asking
    typed: bool = False  # the entry names its transport


CLIENTS = {
    "claude-code": Client(
        "Claude Code",
        "~/.claude.json",
        add="claude mcp add --scope user {name} -- {program} --config {file}",
        typed=True,
    ),
    "codex": Client(
        "Codex CLI",
        "~/.codex/config.toml",
        shape="codex",
        add="codex mcp add {name} -- {program} --config {file}",
        replaces=True,
    ),
    "gemini": Client(
        "Gemini CLI",
        "~/.gemini/settings.json",
        add="gemini mcp add -s user {name} {program} -- --config {file}",
        replaces=True,
    ),
    "opencode": Client(
        "OpenCode",
        "~/.config/opencode/opencode.json",
        shape="opencode",
        add="opencode mcp add {name} --global -- {program} --config {file}",
        replaces=True,
    ),
    "antigravity": Client(
        "Antigravity CLI",
        "~/.gemini/config/mcp_config.json",
        add="agy mcp add {name} -- {program} --config {file}",
        replaces=True,
    ),
    "claude-desktop": Client(
        "Claude Desktop",
        "claude_desktop_config.json (Settings > Developer > Edit Config opens it)",
    ),
    "cursor": Client("Cursor", "~/.cursor/mcp.json", typed=True),
}


def program() -> str:
    """The absolute path of the installed command. A link is kept: an upgrade replaces its target."""
    found = shutil.which(sys.argv[0])
    if not found or Path(found).stem != config.NAME:
        found = shutil.which(config.NAME, path=str(Path(sys.executable).parent))
    if not found:
        raise Problem(
            "The installed fizgig-mcp program was not found. Run its fizgig-mcp command."
        )
    return os.path.abspath(found)


def snippet(client: str, program: str, file: str) -> str:
    """The entry for the client's configuration file, equal to what its add command writes."""
    chosen = CLIENTS[client]
    arguments = ["--config", file]
    if chosen.shape == "codex":
        # A JSON string without control characters is also a TOML basic string.
        command, listed = (
            json.dumps(v, ensure_ascii=False) for v in (program, arguments)
        )
        return f"[mcp_servers.{SERVER}]\ncommand = {command}\nargs = {listed}"
    if chosen.shape == "opencode":
        entry = {"type": "local", "command": [program, *arguments]}
        data = {"mcp": {"servers": {SERVER: entry}}}
    else:
        entry = {"type": "stdio"} if chosen.typed else {}
        data = {
            "mcpServers": {SERVER: {**entry, "command": program, "args": arguments}}
        }
    return json.dumps(data, indent=2, ensure_ascii=False)


def quote(path: str, windows: bool) -> str:
    # A Windows path cannot hold a double quote, and both cmd and PowerShell accept them.
    return f'"{path}"' if windows else shlex.quote(path)


def add_command(client: str, program: str, file: str, windows: bool) -> str | None:
    """None when the client has no such command, or a Windows shell could misread a path."""
    if windows and not all(WINDOWS_PLAIN.fullmatch(p) for p in (program, file)):
        return None
    return (
        CLIENTS[client].add.format(
            name=SERVER, program=quote(program, windows), file=quote(file, windows)
        )
        or None
    )


def report(
    client: str, program: str, file: str, windows: bool = os.name == "nt"
) -> str:
    for path in (program, file):
        if not path.isprintable():
            raise Problem(
                "The path of the program or its settings file has a character that cannot be "
                "written into a client's configuration. Use another folder."
            )
    chosen = CLIENTS[client]
    parts = [f"{chosen.title}: connect {program}"]
    command = add_command(client, program, file, windows)
    if command:
        parts += ["Run this command:", command]
        if chosen.replaces:
            parts.append(
                f"It replaces an entry named {SERVER} without asking. Check for one first."
            )
    elif chosen.add:
        parts.append(
            "No command is shown: a path has a character that PowerShell or cmd could act on. "
            "Use the entry below."
        )
    parts += [
        f"{'Or merge' if command else 'Merge'} this into {chosen.file}:",
        snippet(client, program, file),
    ]
    if EXPANDED.search(program + file):
        parts.append(
            "Warning: a path contains $, %, ` or {, which a shell or the client may expand. "
            "Prefer a folder without them."
        )
    parts.append(
        "Nothing was changed. Restart the client afterwards. If no tools appear, run doctor "
        "with the same --config."
    )
    return "\n\n".join(parts)


def main(client: str, explicit: str | None = None) -> None:
    file = config.find(explicit).path
    if not config.exists(file):
        # Escaped when a control character in it could forge lines of this output.
        shown = str(file) if str(file).isprintable() else repr(str(file))
        raise Problem(
            f"Settings file not found: {shown}. Create it first (it may be empty) or name another "
            "with --config. The client's entry names this file, and the server needs it to start."
        )
    print(report(client, program(), str(file)))
