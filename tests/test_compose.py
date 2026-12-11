import time
from pathlib import Path

import mido
import numpy as np

from scherzo.compose import (
    GlobalLatent,
    NoteEvent,
    compose,
    duration_beats,
    realize,
    sample_latents,
    score_breakdown,
    write_midi,
)
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def test_same_seed_is_byte_identical(tmp_path: Path) -> None:
    theme = load_seed_theme(FIXTURE)
    first, second = compose(theme, seed=11), compose(theme, seed=11)
    assert first.events == second.events
    write_midi(first, tmp_path / "a.mid")
    write_midi(second, tmp_path / "b.mid")
    assert (tmp_path / "a.mid").read_bytes() == (tmp_path / "b.mid").read_bytes()


def test_different_seeds_diverge() -> None:
    theme = load_seed_theme(FIXTURE)
    assert compose(theme, seed=11).events != compose(theme, seed=12).events


def test_piece_is_playable_and_roundtrips(tmp_path: Path) -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    assert all(21 <= event.pitch <= 108 for event in piece.events)
    assert piece.score > float("-inf")
    assert duration_beats(piece) > 0
    path = tmp_path / "piece.mid"
    write_midi(piece, path)
    heard = sum(
        1
        for track in mido.MidiFile(path).tracks
        for msg in track
        if msg.type == "note_on" and msg.velocity > 0
    )
    assert heard == len(piece.events)


def test_section_presence_follows_appetite() -> None:
    rng = np.random.default_rng(0)
    stormy = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=2.0, tenderness=0.0),
        rng,
        None,
    )
    calm = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=-2.0, tenderness=0.0),
        rng,
        None,
    )
    assert stormy.contrast_bars > 0
    assert calm.contrast_bars == 0
    tender = realize(
        GlobalLatent(key_side=1.0, tempo_drive=0.0, storm=-1.0, tenderness=2.0),
        rng,
        None,
    )
    cold = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=1.0, tenderness=-2.0),
        rng,
        None,
    )
    assert tender.return_bars > 0
    assert cold.return_bars == 0


def test_latent_sampling_correlates_distant_choices() -> None:
    rng = np.random.default_rng(7)
    latents = [sample_latents(rng) for _ in range(2000)]
    keys = np.array([latent.key_side for latent in latents])
    storms = np.array([latent.storm for latent in latents])
    tenderness = np.array([latent.tenderness for latent in latents])
    assert float(np.corrcoef(keys, tenderness)[0, 1]) > 0.2
    assert float(np.corrcoef(storms, tenderness)[0, 1]) < -0.2


def test_scored_piece_beats_unrelated_line() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=42)
    unrelated = tuple(
        NoteEvent(
            pitch=60 + (i % 12), onset_beats=float(i), duration_beats=0.9, velocity=80
        )
        for i in range(64)
    )
    assert (
        score_breakdown(piece.events, theme)["total"]
        > score_breakdown(unrelated, theme)["total"]
    )


def test_short_seeded_run_finishes_in_seconds() -> None:
    theme = load_seed_theme(FIXTURE)
    started = time.perf_counter()
    piece = compose(theme, seed=0, bars=8, proposals=2, rounds=1)
    assert time.perf_counter() - started < 20.0
    assert len(piece.events) > len(theme.notes)
