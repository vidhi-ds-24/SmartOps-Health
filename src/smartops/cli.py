"""Command-line entry point: `uv run smartops <command>`.

Each pipeline stage registers a subcommand here as it is built, so the whole
project can be reproduced end to end without opening a notebook.
"""

from __future__ import annotations

import argparse

from smartops import __version__
from smartops.config import PATHS


def _info(_: argparse.Namespace) -> None:
    print(f"smartops {__version__}")
    print(f"data dir: {PATHS.data}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smartops", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show version and paths").set_defaults(func=_info)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
