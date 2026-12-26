"""Run the offline suite in parallel pytest processes, one test file at a time each.

Usage: run_tests.py [--jobs N] [FILE]... Extra pytest options go after "--".
Every file runs exactly once, whatever fails; the exit code is 1 if any file failed.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLOW_FILE = 60  # seconds; the slowest tests of such a file are named
FILE_TIMEOUT = 600  # seconds; a stuck test fails here instead of at the job's limit


def discover() -> list[Path]:
    """Every test file, nested ones too. Losing a file that Git tracks is a failure, not a pass."""
    found = {f.relative_to(ROOT).as_posix() for f in ROOT.glob("tests/**/test_*.py")}
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "tests"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout.split("\0")
    tracked = {name for name in listed if Path(name).match("test_*.py")}
    if missing := sorted(tracked - found):
        raise SystemExit("Test files in Git but not found: " + ", ".join(missing))
    if not found:
        raise SystemExit("No test files found.")
    return [ROOT / name for name in found]


def run(file: Path, options: list[str]) -> tuple[Path, int, str, float]:
    began = time.monotonic()
    command = [sys.executable, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider"]
    command += ["--durations=5", "--durations-min=1"]
    # Text opened without an encoding works here and breaks on Windows, so it is an error.
    command += ["-W", "error::EncodingWarning"]
    try:
        done = subprocess.run(
            [*command, *options, str(file)],
            cwd=ROOT,
            env=os.environ | {"FIZGIG_LIVE": "0", "PYTHONWARNDEFAULTENCODING": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=FILE_TIMEOUT,
        )
        code, out = done.returncode, done.stdout
    except subprocess.TimeoutExpired as e:
        code, out = 1, (e.stdout or b"") + b"\nstopped: the file took too long"
    text = out.decode("utf-8", "replace").replace("\r\n", "\n")
    return file, code, text, time.monotonic() - began


def counts(text: str) -> Counter:
    """Passed, failed, skipped and error counts from pytest's last line."""
    last = text.strip().rpartition("\n")[2]
    pairs = re.findall(r"(\d+) (passed|failed|skipped|error)", last)
    return Counter({name: int(number) for number, name in pairs})


def main() -> int:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    # The tests wait more than they compute, so two processes share a core.
    parser.add_argument("--jobs", type=int, default=min(16, 2 * (os.cpu_count() or 2)))
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv[:cut])
    # The console of a Windows runner may not hold every character of a test's output.
    sys.stdout.reconfigure(errors="replace")
    files = args.files or discover()
    # The long files first, judged by size, so none of them starts last.
    files = sorted((f.resolve() for f in files), key=lambda f: -f.stat().st_size)
    total, failed, skips = Counter(), [], []
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        jobs = [pool.submit(run, f, argv[cut + 1 :]) for f in files]
        for job in as_completed(jobs):
            file, code, text, seconds = job.result()
            total += counts(text)
            skips += re.findall(r"^SKIPPED .*", text, re.M)
            print(f"{'FAIL' if code else 'ok':4} {seconds:5.1f}s {file.name}")
            if seconds > SLOW_FILE:
                print(
                    "\n".join(
                        re.findall(r"^ *[\d.]+s (?:call|setup|teardown) .*", text, re.M)
                    )
                )
            if code:
                failed.append((file.name, text))
    for name, text in sorted(failed):
        print(f"\n===== {name}\n{text}")
    print("\n".join(sorted(skips)))
    shown = (f"{total[k]} {k}" for k in ("passed", "failed", "error", "skipped"))
    print(f"{len(files)} files: " + ", ".join(shown))
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
