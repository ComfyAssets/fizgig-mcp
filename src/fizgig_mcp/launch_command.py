"""What the trainer command of Fizgig's dry run names: its destination and its model files.

Upstream facts (families/launch.py train_command and web/server.py _plan at both revisions in
lifecycle_facts.CHECKED): the command carries the output folder and name as Fizgig resolved them,
with Preferences filled in, and every model file by its full path. A flag and its value are two
tokens or one --flag=value. One shard of a set, or its index, stands for the whole set.
"""

import os
import stat
from pathlib import Path

from .client import Problem
from .lifecycle_facts import FILES_LIMIT, failed_walk, stamp
from .review_files import is_link

FACE_AREAS = (None, "face", "head")  # the areas Fizgig's face finder looks for

WRITTEN = ("--dataset_config", "--stage_dataset_config", "--sample_prompts")


def training(launch):
    """The Training stage's command as text tokens."""
    stages = [s for s in launch["stages"] if isinstance(s, dict)]
    cmd = next((s.get("cmd") for s in stages if s.get("name") == "Training"), None)
    if not isinstance(cmd, list):
        raise Problem(
            "Fizgig's launch check names no training command: unsupported. Use Fizgig's own "
            "page."
        )
    return [str(x) for x in cmd]


def flags(cmd, name):
    """Every value the command gives a flag."""
    found = [following for x, following in zip(cmd, cmd[1:], strict=False) if x == name]
    return found + [x.partition("=")[2] for x in cmd if x.startswith(name + "=")]


def check_command(launch):
    """Refuse a launch whose base model or place of training cannot be checked."""
    cmd = training(launch)
    bases = flags(cmd, "--dit")
    if not bases or not all(os.path.isabs(p) and os.path.exists(p) for p in bases):
        raise Problem(
            "The base model this launch would use cannot be found here, so it cannot be "
            "checked. Use Fizgig's own page."
        )
    # Upstream adds this flag for one reason: a helper computer set to train a share.
    if flags(cmd, "--gradient_checkpointing"):
        raise Problem(
            "A helper computer is set to train a share of each run, which cannot be checked "
            "here. Start or resume in Fizgig, or turn that off on its Helpers tab."
        )


def numbered_epochs(launch):
    """The epochs a LoRA run would save under their number: its schedule (families/train.py
    preview_due) before the last epoch, and always the last one."""
    cmd = training(launch)

    def whole(name, default):
        text = (flags(cmd, name) or [default])[0]
        if not text.isdecimal():
            raise Problem("Fizgig's launch check names an unreadable save schedule.")
        return int(text)

    last = whole("--max_train_epochs", "0")
    every = whole("--save_every_n_epochs", "1")
    until = whole("--save_until_epoch", "0")
    after = whole("--save_every_n_epochs_after", "0")
    found = []
    for epoch in range(1, last):
        later = until and after and epoch >= until
        step = after if later else every
        if step and epoch % step == 0:
            found.append(epoch)
    return [*found, last]


def upstream_path(path):
    """How Fizgig compares output folders (history.py _same_run). Links stay different."""
    return os.path.normcase(os.path.abspath(path))


def writes_to(launch, run, row):
    """Whether the launch carries on the paused run's own record: same folder, same name."""
    cmd = training(launch)
    folders, names = flags(cmd, "--output_dir"), flags(cmd, "--output_name")
    if not folders or not names or not all(map(os.path.isabs, folders)):
        return False
    own = {upstream_path(run["output_dir"]), upstream_path(row["output_dir"])}
    return (
        {upstream_path(p) for p in folders} == own
        and len(own) == 1
        and {n.lower() for n in names} == {run["lora"].lower()}
    )


def model_stamp(path):
    """A file, a set of shards or a folder of model files, each by identity."""
    if not os.path.exists(path):
        return "missing"
    if os.path.isdir(path):
        found = []
        for root, folders, files in os.walk(path, onerror=failed_walk):
            folders.sort()
            if any(is_link(os.path.join(root, x)) for x in folders):
                raise Problem("A model folder holds a link to another folder.")
            found += [stamp(os.path.join(root, x)) for x in sorted(files)]
            if len(found) > FILES_LIMIT:
                raise Problem("A model folder holds too many files to check.")
        return found
    beside = []
    if "-of-" in os.path.basename(path) or path.endswith(".json"):
        beside = [stamp(p) for p in sorted(Path(path).parent.glob("*.safetensors"))]
    return [stamp(path), *beside]


def command_files(launch):
    """Every file and model folder the commands of all stages name, by identity. The output
    folder and the saved state are left out: they are bound on their own. A file that Fizgig
    writes itself at every start (launch.py plan.files) is bound by where it leads, because its
    earlier content is not read; the same file named by another flag is an input as well."""
    cmd = training(launch)
    own = {*flags(cmd, "--output_dir"), *flags(cmd, "--resume")}
    named, written = set(), set()
    for stage in launch["stages"]:
        tokens = [str(x) for x in stage.get("cmd") or ()]
        for before, token in zip(["", *tokens], tokens, strict=False):
            flag, _, value = token.partition("=")
            if not token.startswith("--"):
                flag, value = before, token
            if os.path.isabs(value) and flag in WRITTEN:
                written.add(value)
            elif os.path.isabs(value) and value not in own:
                named.add(value)
    try:
        return [
            *([p, model_stamp(p)] for p in sorted(named)),
            *([p, destination(p)] for p in sorted(written)),
        ]
    except OSError:
        raise Problem("A model file or folder cannot be read.") from None


def destination(path):
    """Where a file that Fizgig overwrites leads. A link would overwrite another file."""
    if os.path.lexists(path):
        s = os.lstat(path)  # of a link itself, which is no regular file
        if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
            raise Problem(
                "A file that Fizgig writes at every start is a link, or shares its content with "
                "another file, which would be overwritten. Replace it with a plain file or "
                "remove it."
            )
    return ["written", os.path.realpath(path)]


def uses_face_finder(launch):
    cmd = training(launch)
    area = (flags(cmd, "--face_area") or [None])[0]
    return bool(flags(cmd, "--face_weight")) and area in FACE_AREAS
