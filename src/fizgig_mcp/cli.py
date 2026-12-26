"""The fizgig-mcp command: serves MCP over stdio, or runs one subcommand."""

import argparse

from . import client_config, config, evaluation_command
from .client import Problem


def build_parser():
    parser = argparse.ArgumentParser(
        prog="fizgig-mcp",
        description="Serve the Fizgig tools to an MCP client over stdio. "
        "Without a command it waits for MCP messages on stdin.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {config.package_version()}"
    )
    config.add_option(parser)
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")
    doctor = commands.add_parser(
        "doctor",
        help="check the settings, Fizgig, the login and the optional integrations",
        description="Check this installation. Starts nothing and writes nothing.",
        epilog="Exit codes: 0 no failure (warnings allowed), 2 wrong arguments, 3 settings, "
        "4 Fizgig not reachable, 5 login, 6 an optional integration. "
        "With several failures the lowest code is used.",
        allow_abbrev=False,
    )
    # SUPPRESS: without the option here, one given before the command is kept.
    config.add_option(doctor, default=argparse.SUPPRESS)
    doctor.add_argument("--json", action="store_true", help="print one JSON object")
    connect = commands.add_parser(
        "config",
        help="print how to connect an MCP client",
        description="Print the client's own add command and the entry for its configuration "
        "file. Writes nothing. The entry holds the path of this program and of its settings "
        "file, never a password or a grant.",
        allow_abbrev=False,
    )
    connect.add_argument("client", choices=client_config.CLIENTS)
    config.add_option(connect, default=argparse.SUPPRESS)
    evaluation_command.add_commands(commands)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        from . import doctor

        raise SystemExit(doctor.main(args.config, args.json))
    try:
        if args.command == "config":
            return client_config.main(args.client, args.config)
        if args.command == "evaluation" and args.action == "check":
            return evaluation_command.check(args.file, args.dataset)
        config.load(args.config)
        if args.command == "evaluation":
            return evaluation_command.export(args.run, args.to, args.experiment)
    except Problem as exc:
        raise SystemExit(str(exc)) from None
    from . import server

    server.main()


if __name__ == "__main__":
    main()
