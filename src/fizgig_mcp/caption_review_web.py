"""Time-limited page for confirming or changing AI caption verdicts behind a secret link."""

import argparse
import os
import re
import sys
from pathlib import Path

from . import config, review_web
from .caption_review_state import Review
from .client import Problem
from .review_files import ReviewError
from .review_web import allowed_hosts as allowed_hosts
from .review_web import bind_host, netloc, serve


class CaptionHandler(review_web.Handler):
    static = review_web.assets("caption_review")
    image_route = re.compile(r"image/(cap-[0-9a-f]{24})")


def make_server(review, host, port, minutes):
    return review_web.make_server(review, host, port, minutes, CaptionHandler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, help="dataset folder (read only)")
    parser.add_argument("--review", required=True, help="private review folder")
    parser.add_argument("--trigger", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8767, type=int)
    parser.add_argument("--minutes", default=120, type=int)
    config.add_option(parser)
    args = parser.parse_args(argv)
    if not 1 <= args.minutes <= 1440:
        parser.error("Share the page for 1–1440 minutes.")
    if not 0 <= args.port <= 65535:
        parser.error("Choose a port between 0 and 65535.")
    try:
        config.load(args.config)
    except Problem as e:
        parser.error(str(e))
    wildcard = "Pass an explicit address such as 127.0.0.1 or this host's LAN IP, not a wildcard."
    try:
        bind_host(args.host)
    except ValueError:
        parser.error(wildcard)
    try:
        review = Review(
            Path(os.path.abspath(args.folder)),
            Path(os.path.abspath(args.review)),
            args.trigger,
        )
    except ReviewError as e:
        parser.error(str(e))
    try:
        srv = make_server(review, args.host, args.port, args.minutes)
    except ValueError:
        parser.error(wildcard)
    except OSError:
        parser.error("Cannot bind the requested address or port.")
    with srv:
        print(
            f"http://{netloc(srv.host, srv.server_port)}{srv.prefix}",
            file=sys.stderr,
            flush=True,
        )
        serve(srv)


if __name__ == "__main__":
    main()
