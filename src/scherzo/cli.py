"""End-to-end CLI: compose a seed theme into a piano piece and render it."""

from __future__ import annotations

import random
import sys
from datetime import datetime
from pathlib import Path

import cyclopts

from scherzo.compose import compose, tonic_name
from scherzo.fetch import fetch_all
from scherzo.progress import ProgressBar
from scherzo.render import NumpySampler, write_audio
from scherzo.seed import load_seed_theme

app = cyclopts.App(
    name="scherzo", help="Process-first Chopin-style piano piece generator."
)


@app.command
def generate(
    seed_theme: Path = Path("data/seed/lulajze-jezuniu.mid"),
    *,
    seed: int | None = None,
    out: Path | None = None,
    bars: int | None = None,
    proposals: int = 4,
    rounds: int = 30,
) -> None:
    """Compose from a seed theme and render to WAV and MP3.

    Parameters
    ----------
    seed_theme:
        Full-verse Type-1 MIDI the piece grows out of.
    seed:
        RNG seed; a random one is drawn and echoed when omitted.
    out:
        Output stem; defaults to "data/renders/scherzo-TIMESTAMP-seedN".
    bars:
        Total length target; the form still emerges from sectional appetites.
    proposals:
        Hill-climb proposals per round; small values chain better.
    rounds:
        Hill-climb rounds; many small rounds beat few flat shots.
    """
    drawn = seed if seed is not None else random.randrange(2**31)
    print("composing…", file=sys.stderr)
    theme = load_seed_theme(seed_theme)
    piece = compose(theme, seed=drawn, bars=bars, proposals=proposals, rounds=rounds)
    stem = (
        out
        if out is not None
        else Path("data/renders")
        / f"scherzo-{datetime.now():%Y%m%d-%H%M%S}-seed{drawn}"
    )
    sampler = NumpySampler.load(
        Path("data/samples"), pitches=tuple(event.pitch for event in piece.events)
    )
    print(f"rendering {len(piece.events)} notes…", file=sys.stderr)
    bar = ProgressBar()
    audio = sampler.render_events(
        piece.events,
        piece.tempo_bpm,
        tempo_map=piece.effective_tempo_map(),
        pedal_points=piece.pedal_points or None,
        on_progress=bar.update,
    )
    bar.close()
    print("writing…", file=sys.stderr)
    wav = write_audio(stem.with_suffix(".wav"), audio, sampler.sample_rate)
    mp3 = write_audio(stem.with_suffix(".mp3"), audio, sampler.sample_rate)
    print(f"seed: {drawn}")
    print(
        f"key: {tonic_name(piece.tonic)} {piece.mode}, tempo: {piece.tempo_bpm:.1f} bpm, "
        f"form: {'-'.join(name for name, _ in piece.form)}, score: {piece.score:.3f}"
    )
    print(f"wav: {wav}")
    print(f"mp3: {mp3}")


@app.command(name="fetch-samples")
def fetch_samples(
    *,
    full: bool = False,
    out: Path = Path("data/samples"),
) -> None:
    """Download Salamander Grand V3 piano samples from the jsDelivr CDN.

    Parameters
    ----------
    full:
        Pull the complete 30-root set instead of the full-range 3-layer subset.
    out:
        Cache directory receiving the samples and SOURCES.txt.
    """
    fetch_all(out, full)


def main() -> None:
    app()
