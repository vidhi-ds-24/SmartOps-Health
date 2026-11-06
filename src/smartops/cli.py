"""Command-line entry point: `uv run smartops <command>`.

Each pipeline stage registers a subcommand here as it is built, so the whole
project can be reproduced end to end without opening a notebook.

Data stage, in order:  download -> ingest -> clean -> features   (or `data` to run all four)
Then:                  baselines  (persistence and seasonal naive MAE on val and test)
"""

from __future__ import annotations

import argparse

from smartops import __version__
from smartops.config import PATHS

RAW_PARQUET = "raw.parquet"
FEATURES_PARQUET = "features.parquet"


def _info(_: argparse.Namespace) -> None:
    print(f"smartops {__version__}")
    print(f"data dir: {PATHS.data}")


def _download(args: argparse.Namespace) -> None:
    from smartops.data.download import download

    download(PATHS.raw, force=args.force)


def _verify(_: argparse.Namespace) -> None:
    from smartops.data.download import FILENAME, verify

    print(f"checksum OK: {FILENAME} {verify(PATHS.raw)}")


def _ingest(_: argparse.Namespace) -> None:
    from smartops.data.download import FILENAME, verify
    from smartops.data.ingest import ingest

    verify(PATHS.raw)
    ingest(PATHS.raw / FILENAME, PATHS.interim / RAW_PARQUET)


def _clean(_: argparse.Namespace) -> None:
    from smartops.data.clean import clean
    from smartops.data.download import FILENAME, read_sums

    counts = clean(PATHS.interim / RAW_PARQUET, PATHS.clean, read_sums(PATHS.raw).get(FILENAME))
    for step in counts["waterfall"]:
        print(f"  {step['rows']:>12,}  {step['step']}")


def _features(_: argparse.Namespace) -> None:
    from smartops.features import build_features

    build_features(PATHS.clean / "beds_weekly.parquet", PATHS.processed / FEATURES_PARQUET)


def _baselines(_: argparse.Namespace) -> None:
    from smartops.baselines import score_baselines

    score_baselines(PATHS.processed / FEATURES_PARQUET, PATHS.processed / "baselines.json")


def _data(args: argparse.Namespace) -> None:
    _download(args)
    _ingest(args)
    _clean(args)
    _features(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="smartops", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="show version and paths").set_defaults(func=_info)

    p = sub.add_parser("download", help="download the raw HHS CSV and verify its checksum")
    p.add_argument("--force", action="store_true", help="download again even if present")
    p.set_defaults(func=_download)
    sub.add_parser("verify", help="check data/raw against SHA256SUMS").set_defaults(func=_verify)
    sub.add_parser("ingest", help="raw CSV -> data/interim/raw.parquet").set_defaults(func=_ingest)
    sub.add_parser("clean", help="interim -> data/clean/ tables + counts.json").set_defaults(
        func=_clean
    )
    sub.add_parser(
        "features", help="data/clean -> data/processed/features.parquet (shared model inputs)"
    ).set_defaults(func=_features)
    sub.add_parser(
        "baselines", help="persistence and seasonal naive MAE -> data/processed/baselines.json"
    ).set_defaults(func=_baselines)
    p = sub.add_parser("data", help="run download, ingest, clean and features in order")
    p.add_argument("--force", action="store_true", help="download again even if present")
    p.set_defaults(func=_data)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
