"""A Python that lacks the Unix-only names, as native Windows does. For test_windows_start.py.

It removes the names from os and signal and blocks the Unix-only modules, then runs the code
given as the first argument; the rest becomes sys.argv[1:]. The standard library and the
dependencies load first and keep the real os, because their Linux builds need those names. On
Windows there is nothing to remove. This imitates only missing names: path rules, file locking, permissions and
encodings stay those of the real system.
"""

import os
import signal
import sys
from types import ModuleType

import anyio._backends._asyncio  # noqa: F401
import dotenv  # noqa: F401
import filelock  # noqa: F401
import httpx  # noqa: F401
import mcp.server.stdio  # noqa: F401
import PIL.Image  # noqa: F401

OS_NAMES = (
    "O_CLOEXEC",
    "O_DIRECTORY",
    "O_NOFOLLOW",
    "O_NONBLOCK",
    "chown",
    "fchmod",
    "fchown",
    "fork",
    "geteuid",
    "getpgid",
    "getuid",
    "killpg",
    "mkfifo",
    "setsid",
)
SIGNALS = ("SIGALRM", "SIGHUP", "SIGKILL", "SIGQUIT", "SIGUSR1")
MODULES = ("fcntl", "grp", "pwd", "resource", "termios")


def without_dir_fd(real):
    def call(*args, **kwargs):
        if any(kwargs.get(k) is not None for k in ("dir_fd", "src_dir_fd")):
            raise NotImplementedError("dir_fd unavailable on this platform")
        return real(*args, **kwargs)

    return call


def reduced(module, names):
    copy = ModuleType(module.__name__)
    vars(copy).update({k: v for k, v in vars(module).items() if k not in names})
    sys.modules[module.__name__] = copy
    return copy


def hide():
    """Later imports get copies of os and signal; modules already loaded keep the real ones."""
    reduced(signal, SIGNALS)
    windows = reduced(os, OS_NAMES)
    windows.supports_dir_fd = set()
    for name in ("open", "replace", "rename", "unlink"):
        setattr(windows, name, without_dir_fd(getattr(os, name)))
    for name in MODULES:
        sys.modules[name] = None


if __name__ == "__main__":
    code = sys.argv.pop(1)
    hide()
    exec(compile(code, "<windows_child>", "exec"), {"__name__": "__main__"})
