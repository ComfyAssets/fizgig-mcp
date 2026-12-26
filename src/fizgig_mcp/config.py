"""Where the settings come from.

The process environment always wins. Below it, exactly one env-format file is read:

1. the file named with --config, else by the FIZGIG_CONFIG environment variable;
2. the .env of the source checkout the running package was imported from, when the command is
   started in that checkout;
3. config.env in the per-user configuration folder.

Any other .env in the working directory is ignored: an MCP client may start the server in a
folder somebody else wrote, and such a file could grant operations or redirect the password.
"""

import os
import sys
import tomllib
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
from pathlib import Path
from typing import Literal

from dotenv.parser import parse_stream

from .client import Problem

NAME = "fizgig-mcp"
VARIABLE = "FIZGIG_CONFIG"


def package_version():
    try:
        return version(NAME)
    except PackageNotFoundError:
        return "unknown"


@dataclass(frozen=True)
class Source:
    kind: Literal["option", "variable", "checkout", "user", "none"]
    path: Path  # for "none": the per-user file that does not exist yet
    ignored: bool = False  # the working directory has a .env that was not read


def add_option(parser, **options):
    parser.add_argument(
        "--config",
        metavar="PATH",
        help="absolute path of a settings file in .env format; environment variables take priority",
        **options,
    )


def user_file():
    """config.env in the platform's per-user configuration folder."""
    if sys.platform == "darwin":
        base, fallback = "", ("Library", "Application Support")
    elif sys.platform == "win32":
        base, fallback = os.getenv("APPDATA", ""), ("AppData", "Roaming")
    else:
        base, fallback = os.getenv("XDG_CONFIG_HOME", ""), (".config",)
    try:
        folder = (
            Path(base) if Path(base).is_absolute() else Path.home() / Path(*fallback)
        )
    except RuntimeError:
        raise Problem(
            "No home folder found. Name the settings with --config."
        ) from None
    return folder / NAME / "config.env"


def is_checkout(folder):
    """The running package is this folder's own src/fizgig_mcp, not an install somewhere in it."""
    try:
        folder = folder.resolve()
        if Path(__file__).resolve() != folder / "src" / "fizgig_mcp" / "config.py":
            return False
        project = tomllib.loads((folder / "pyproject.toml").read_text("utf-8"))
        return project["project"]["name"] == NAME
    except (OSError, ValueError, KeyError, TypeError):
        return False


def exists(path):
    try:
        return path.is_file()
    except OSError:
        return False


def find(explicit=None):
    """The one file to read. Reads none of its content."""
    try:
        local = Path.cwd() / ".env"
    except OSError:  # the working directory was deleted
        local = None
    present = local is not None and exists(local)
    named = explicit or os.getenv(VARIABLE, "").strip()
    if named:
        try:
            path = Path(named).expanduser()
        except RuntimeError:
            raise Problem("The settings file's home folder was not found.") from None
        if not path.is_absolute():
            # A relative one would let the working directory choose the file.
            name = "--config" if explicit else VARIABLE
            raise Problem(f"{name} must be an absolute path.")
        kind = "option" if explicit else "variable"
        return Source(kind, path, present and path.absolute() != local)
    if present and is_checkout(local.parent):
        return Source("checkout", local)
    path = user_file()
    # A user file that exists but cannot be read must not pass for an absent one.
    return Source("user" if os.path.lexists(path) else "none", path, present)


def read(path):
    try:
        text = path.read_text("utf-8-sig")
        if "\0" in text:
            raise ValueError
    except FileNotFoundError:
        raise Problem(
            f"Settings file not found: {path}. Create it or correct --config or {VARIABLE}."
        ) from None
    except OSError:
        raise Problem(
            f"Cannot read the settings file {path}. Check that it is a file you may read."
        ) from None
    except ValueError:
        raise Problem(f"The settings file {path} is not a UTF-8 text file.") from None
    values = {}
    for item in parse_stream(StringIO(text)):
        if item.error:
            source = item.original.string
            blank = source[: len(source) - len(source.lstrip())]
            raise Problem(
                f"The settings file {path} has an error in line "
                f"{item.original.line + blank.count(chr(10))} (check its quotes and its = "
                "sign). No setting was read from it."
            )
        # A file naming another file would hide where the settings come from.
        if item.key and item.value is not None and item.key != VARIABLE:
            values[item.key] = item.value
    return values


def load(explicit=None):
    """Add the file's values to the environment, never replacing one. Returns the Source."""
    source = find(explicit)
    if source.kind != "none":
        for key, value in read(source.path).items():
            os.environ.setdefault(key, value)
    if source.ignored:
        print(
            f"Ignored the .env in the working directory. Put your settings in {user_file()} "
            "or name a file with --config.",
            file=sys.stderr,
        )
    return source
