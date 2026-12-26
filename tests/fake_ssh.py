"""A stand-in for the ssh client and sshd, used by test_remote_stdio.py.

It accepts only the options docs/remote-gpu.md uses, so a forwarding or terminal request
fails the test. Like sshd, it hands the last argument to the remote user's shell in that
user's home folder and opens no port. It passes on none of the client's environment, which
assumes the AcceptEnv rule in the document.
FAKE_SSH_HOME names the folder that plays the remote home.
"""

import os
import sys

ALLOWED = {
    "BatchMode=yes",
    "StrictHostKeyChecking=yes",
    "ClearAllForwardings=yes",
    "ForwardAgent=no",
    "ServerAliveInterval=15",
    "ServerAliveCountMax=3",
}


def main() -> None:
    args = sys.argv[1:]
    seen = set()
    while args and args[0].startswith("-"):
        flag = args.pop(0)
        if flag == "-o":
            flag = args.pop(0)
            if flag not in ALLOWED:
                sys.exit(f"fake ssh: option {flag} is not in the documented command")
        elif flag != "-T":
            sys.exit(f"fake ssh: flag {flag} is not in the documented command")
        seen.add(flag)
    if seen != ALLOWED | {"-T"} or len(args) != 2:
        sys.exit("fake ssh: expected every documented option, a host and one command")
    home = os.environ["FAKE_SSH_HOME"]
    os.chdir(home)
    env = {"PATH": "/usr/bin:/bin", "HOME": home}
    os.execve("/bin/sh", ["sh", "-c", args[1]], env)


if __name__ == "__main__":
    main()
