"""Sample fetching: Salamander Grand V3 OGGs from the jsDelivr CDN."""

from __future__ import annotations

import logging
import urllib.parse
import urllib.request
from pathlib import Path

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
                f"{CDN}/{package}/audio/{urllib.parse.quote(name, safe='')}.ogg",
                f"{name}.ogg",
            )
            for name in names
        )
    return jobs


def fetch_all(out: Path, full: bool) -> list[Path]:
    """Download the planned set into out, write SOURCES.txt, return cached files."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(full=full)
    for url, name in jobs:
        dest = out / name
        if dest.is_file():
            logger.debug("cached %s", name)
            continue
        logger.info("fetching %s", name)
        try:
            with urllib.request.urlopen(url) as response, open(dest, "wb") as handle:
                handle.write(response.read())
        except Exception as exc:
            raise SystemExit(f"failed to fetch {url}: {exc}") from exc
    scope = (
        "full Salamander Grand V3 set"
        if full
        else "fixture-range subset + noise layers"
    )
    (out / "SOURCES.txt").write_text(SOURCES.format(cdn=CDN, scope=scope))
    logger.info("done: %d files in %s", len(jobs), out)
    return [out / name for _, name in jobs]


def _note_url(filename: str) -> str:
    layer = int(filename.rsplit("v", 1)[1].removesuffix(".ogg"))
    package = NOTE_PACKAGE.format(layer=layer)
    return f"{CDN}/{package}/audio/{urllib.parse.quote(filename, safe='')}"
