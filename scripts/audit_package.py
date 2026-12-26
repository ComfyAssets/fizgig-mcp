"""Check what a built wheel and sdist contain. Usage: audit_package.py [--deny WORD]... FILE...

Every file must be on the allowlist, every tracked source file must be present, and no text may
hold a home path, a secret or a mention of private working notes. Give
private words (names, trigger words) with --deny: they must not be written down here.
"""

import argparse
import re
import subprocess
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "fizgig_mcp"
SUFFIXES = {".py", ".css", ".html", ".js", ".json"}
SCRIPTS = {
    "fizgig-mcp": "fizgig_mcp.cli:main",
    "fizgig-dashboard": "fizgig_mcp.dashboard:main",
    "fizgig-caption-review": "fizgig_mcp.caption_review_web:main",
    "fizgig-feedback": "fizgig_mcp.feedback:main",
}
# hatchling always adds .gitignore, pyproject.toml, the readme and PKG-INFO to an sdist.
SDIST_FILES = {
    ".env.example",
    ".gitignore",
    "LICENSE",
    "LICENSES/Apache-2.0.txt",
    "PKG-INFO",
    "THIRD_PARTY_NOTICES.md",
    "docs/clients.md",
    "docs/install.md",
    "docs/package-readme.md",
    "pyproject.toml",
}
LICENSES = {"LICENSE", "LICENSES/Apache-2.0.txt", "THIRD_PARTY_NOTICES.md"}
WHEEL_INFO = {"METADATA", "WHEEL", "RECORD", "entry_points.txt"} | {
    f"licenses/{n}" for n in LICENSES
}
FORBIDDEN = {
    "home path": r"(?:/home|/Users)/(?!you\b|me\b|user\b)\w+|[A-Z]:\\+Users\\+\w+",
    "private file": r"PLAN\.md|CLAUDE_HANDOFF|AGENTS\.md|CLAUDE\.md",
    "assistant link": r"claude\.ai/",
    "secret": r"-----BEGIN [A-Z ]*PRIVATE KEY|\bgh[opsu]_\w{20,}|\bgithub_pat_\w{20,}|\bsk-[\w-]{20,}"
    r"|https?://[^/\s:@\"'`]+:[^/\s@\"'`]+@",
    "email address": r"\b[\w.+-]+@(?!github\.com\b)[\w-]+\.(?:com|net|org|io)\b",
}


def contents(archive):
    """{name inside the archive: bytes}, without the sdist's top folder."""
    if archive.name.endswith(".whl"):
        with zipfile.ZipFile(archive) as z:
            return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    with tarfile.open(archive) as t:
        odd = [m.name for m in t if not (m.isfile() or m.isdir())]
        if odd:
            raise SystemExit(f"{archive.name}: links or special files: {odd}")
        return {
            m.name.partition("/")[2]: t.extractfile(m).read() for m in t if m.isfile()
        }


def sources():
    """The package's files in git: what both archives must hold, no more and no less.

    Not the files on disk: a build also packages an untracked local file."""
    done = subprocess.run(
        ["git", "-C", str(PACKAGE), "ls-files", "-z"],
        capture_output=True,
        encoding="utf-8",
    )
    if done.returncode:
        raise SystemExit("Run the audit in a git checkout of fizgig-mcp.")
    return set(filter(None, done.stdout.split("\0")))


def listing_problems(files, wheel):
    prefix = "fizgig_mcp/" if wheel else "src/fizgig_mcp/"
    inside = {n.removeprefix(prefix) for n in files if n.startswith(prefix)}
    rest = {n for n in files if not n.startswith(prefix)}
    if wheel:
        extra = {
            n
            for n in rest
            if not re.match(r"fizgig_mcp-[^/]+\.dist-info/", n)
            or n.partition("/")[2] not in WHEEL_INFO
        }
        found = {n.partition("/")[2] for n in rest}
        yield from (f"missing: {n}" for n in sorted(WHEEL_INFO - found))
    else:
        extra = rest - SDIST_FILES
        yield from (f"missing: {n}" for n in sorted(SDIST_FILES - rest))
    yield from (f"unexpected file: {n}" for n in sorted(extra))
    yield from (f"not in git: {n}" for n in sorted(inside - sources()))
    yield from (f"missing: {prefix}{n}" for n in sorted(sources() - inside))
    yield from (
        f"unexpected type: {n}"
        for n in sorted(inside)
        if Path(n).suffix not in SUFFIXES
    )


def metadata_problems(files, wheel):
    name = next((n for n in files if n.endswith(".dist-info/METADATA")), "PKG-INFO")
    meta = Parser().parsestr(files[name].decode())
    for field in ("Name", "Version", "Summary", "Requires-Python", "Project-URL"):
        if not meta[field]:
            yield f"metadata lacks {field}"
    if meta["Name"] != "fizgig-mcp" or not meta.get_payload().strip():
        yield "metadata has the wrong name or no description"
    if meta["License-Expression"] != "MIT":
        yield "metadata does not state the MIT license"
    if wheel:
        text = files[name.replace("METADATA", "entry_points.txt")].decode()
        found = dict(re.findall(r"^(\S+) = (\S+)$", text, re.M))
        if found != SCRIPTS:
            yield f"console scripts differ: {found}"


def text_problems(files, denied):
    rules = {k: re.compile(v) for k, v in FORBIDDEN.items()}
    if denied:
        words = "|".join(map(re.escape, denied))
        rules["denied word"] = re.compile(rf"(?<![a-z])(?:{words})(?![a-z])", re.I)
    for name, data in sorted(files.items()):
        text = data.decode("utf-8", "replace")
        for label, rule in rules.items():
            for match in rule.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                yield f"{label}: {name}:{line}"


def audit(archive, denied=()):
    archive = Path(archive)
    wheel = archive.name.endswith(".whl")
    files = contents(archive)
    return [
        *listing_problems(files, wheel),
        *metadata_problems(files, wheel),
        *text_problems(files, denied),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--deny", action="append", default=[], metavar="WORD")
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for archive in args.archives:
        problems = audit(archive, args.deny)
        failed |= bool(problems)
        print(f"{archive.name}: {'FAILED' if problems else 'ok'}")
        for p in problems:
            print("  " + p)
    sys.exit(failed)


if __name__ == "__main__":
    main()
