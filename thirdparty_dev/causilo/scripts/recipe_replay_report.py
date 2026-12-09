"""Render the recipe-only comparison against the saved stock upstream runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from precision_report import _report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--upstream-raw", type=Path)
    args = parser.parse_args()
    _report(
        args.raw,
        args.inputs,
        args.destination,
        replay=True,
        upstream_raw=args.upstream_raw,
    )
