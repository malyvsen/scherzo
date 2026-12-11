#!/usr/bin/env python3
"""Fetch Salamander Grand V3 OGG piano samples from the jsDelivr CDN."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scherzo.fetch import fetch_all


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/samples"))
    parser.add_argument(
        "--full", action="store_true", help="pull the complete Salamander set"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fetch_all(args.out, args.full)


if __name__ == "__main__":
    main()
