#!/usr/bin/env python3
"""Fetch Salamander Grand V3 OGG piano samples from the jsDelivr CDN.

Default pulls the subset covering the checked-in fixture's pitch range
(plus all pedal/release/sympathetic noise layers); ``--full`` pulls the
complete 30-root x 16-layer Salamander set. Writes SOURCES.txt beside the
cache. ``#`` in note names is URL-encoded for the CDN.
"""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scherzo.samples import (
    NOTE_ROOTS,
    VELOCITY_LAYERS,
    noise_inventory,
    subset_inventory,
)

logger = logging.getLogger(__name__)

CDN = "https://cdn.jsdelivr.net/npm"
NOTE_PACKAGE = "@audio-samples/piano-velocity{layer}@1.0.5"

SOURCES = """\
Salamander Grand Piano V3 by Alexander Holm
License: CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/)
Source: https://archive.org/details/SalamanderGrandPianoV3
Redistributed as OGG: https://github.com/darosh/samples-piano (MIT license)
Fetched from: {cdn} (note names URL-encoded, e.g. D%231 for D#1)
Scope of this cache: {scope}
"""


def _note_url(filename: str) -> str:
    layer = int(filename.rsplit("v", 1)[1].removesuffix(".ogg"))
    package = NOTE_PACKAGE.format(layer=layer)
    return f"{CDN}/npm/{package}/audio/{urllib.parse.quote(filename, safe='')}"


def plan(full: bool) -> list[tuple[str, str]]:
    """(CDN URL, cache filename) pairs to download."""
    notes = (
        [f"{root}v{layer}.ogg" for layer in VELOCITY_LAYERS for root in NOTE_ROOTS]
        if full
        else subset_inventory()
    )
    jobs = [(_note_url(name), name) for name in notes]
    for package, names in noise_inventory().items():
        jobs.extend(
            (
                f"{CDN}/npm/{package}/audio/{urllib.parse.quote(name, safe='')}.ogg",
                f"{name}.ogg",
            )
            for name in names
        )
    return jobs


def fetch(url: str, dest: Path) -> None:
    if dest.is_file():
        logger.debug("cached %s", dest.name)
        return
    logger.info("fetching %s", dest.name)
    with urllib.request.urlopen(url) as response, open(dest, "wb") as handle:
        handle.write(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/samples"))
    parser.add_argument(
        "--full", action="store_true", help="pull the complete Salamander set"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(full=args.full)
    for url, name in jobs:
        try:
            fetch(url, out / name)
        except Exception as exc:
            raise SystemExit(f"failed to fetch {url}: {exc}") from exc
    scope = (
        "full Salamander Grand V3 set"
        if args.full
        else "fixture-range subset + noise layers"
    )
    (out / "SOURCES.txt").write_text(SOURCES.format(cdn=CDN, scope=scope))
    logger.info("done: %d files in %s", len(jobs), out)


if __name__ == "__main__":
    main()
