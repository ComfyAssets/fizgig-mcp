"""Build, audit and install the package outside the checkout, then drive it as a client would.

The wheel and the source distribution each go into a new environment with freshly resolved
dependencies; the second is therefore a rebuild from the sdist. Needs uv and the network.
Everything is written to a temporary folder.
"""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = "tests/test_installed_package.py"


def run(*command: str | Path, cwd: Path, **env: str) -> str:
    """The command's output; the whole check stops with it when the command fails."""
    done = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        env=os.environ | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )
    if done.returncode:
        raise SystemExit(f"failed: {' '.join(map(str, command))}\n{done.stdout}")
    return done.stdout


def check(archive: Path) -> str:
    place = archive.parent.parent / ("sdist" if archive.suffix == ".gz" else "wheel")
    place.mkdir()
    venv = place / "venv"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    run("uv", "venv", "--python", sys.executable, venv, cwd=place)
    run("uv", "pip", "install", "--python", venv, archive, cwd=place)
    command = scripts / ("fizgig-mcp.exe" if os.name == "nt" else "fizgig-mcp")
    shown = run(command, "--version", cwd=place).strip()
    test = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TEST]
    out = run(*test, cwd=ROOT, FIZGIG_LIVE="0", FIZGIG_MCP_COMMAND=str(command))
    return f"{archive.name}: installed, {shown}, {out.strip().splitlines()[-1]}"


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    with tempfile.TemporaryDirectory(prefix="fizgig-package-") as folder:
        # Resolved: macOS temporary folders sit behind a link.
        dist = Path(folder).resolve() / "dist"
        run("uv", "build", "--out-dir", dist, cwd=ROOT)
        archives = [*dist.glob("*.whl"), *dist.glob("*.tar.gz")]
        assert len(archives) == 2, archives
        audit = ROOT / "scripts" / "audit_package.py"
        print(run(sys.executable, audit, *archives, cwd=ROOT).strip())
        with ThreadPoolExecutor() as pool:
            for line in pool.map(check, archives):
                print(line)


if __name__ == "__main__":
    main()
