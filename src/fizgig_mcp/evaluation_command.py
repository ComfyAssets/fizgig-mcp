"""fizgig-mcp evaluation: export a run's evaluation file, or check one.

It is a command and not a tool of the server: the folder it writes to then comes from a person at
this computer, never from a model.
"""

import argparse
import json
from pathlib import Path

from . import config
from .client import Client, Problem
from .evaluation_file import FILE, check_evaluation, load


def add_commands(commands):
    parser = commands.add_parser(
        "evaluation",
        help="write or check a file that says what a training made of its dataset",
        description="An evaluation file holds findings, scores and content hashes of one "
        "training run, for other tools to read. It holds no path, picture, caption, prompt, "
        "trigger word or model file name.",
        allow_abbrev=False,
    )
    actions = parser.add_subparsers(dest="action", metavar="ACTION", required=True)
    write = actions.add_parser(
        "export",
        help=f"write {FILE} for one run into the state folder or one you name",
        description=f"Reads Fizgig and the training folder and writes {FILE}. Starts nothing.",
        allow_abbrev=False,
    )
    write.add_argument("run", metavar="RUN", help="the run handle that list_runs shows")
    write.add_argument(
        "--to",
        metavar="FOLDER",
        help="absolute path of an existing folder outside every dataset "
        "(default: a new one in the state folder, FIZGIG_STATE)",
    )
    write.add_argument(
        "--experiment",
        action="append",
        default=[],
        metavar="ID",
        help="a saved epoch comparison whose scores to add; can be given again",
    )
    read = actions.add_parser(
        "check",
        help="say what in an evaluation file still holds",
        description="Reads the file, and the dataset folders you name. Contacts nothing.",
        allow_abbrev=False,
    )
    read.add_argument("file", metavar="FILE")
    read.add_argument(
        "--dataset",
        action="append",
        default=[],
        metavar="FOLDER",
        help="the folder of the file's first dataset; again for the second one",
    )
    for p in (parser, write, read):
        config.add_option(p, default=argparse.SUPPRESS)


def check(file, folders):
    found = load(file)
    if len(folders) > len(found.datasets):
        raise Problem(f"The file is about {len(found.datasets)} dataset(s) only.")
    keys = [d.dataset for d in found.datasets]
    named = dict(zip(keys, (Path(f) for f in folders), strict=False))
    print(json.dumps(check_evaluation(found, named), indent=2, ensure_ascii=False))


def export(run, folder, experiments):
    from . import evaluation_export
    from .runner import Workbench
    from .store import Store

    client = Client()
    found, target = evaluation_export.export(
        Workbench(client, Store(client.url)), run, folder, experiments
    )
    silent = [m.check for m in found.measured if m.state != "measured"]
    print(
        f"Wrote {target}\n{len(found.datasets[0].items)} pictures, {len(found.findings)} "
        f"findings, {len(found.scores)} scores.\n"
        f"Not measured, which does not mean good: {', '.join(silent) or 'nothing'}."
    )
