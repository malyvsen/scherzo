from pathlib import Path

import numpy as np

from scherzo.compose import RealizedParams, render_piece, sample_latents
from scherzo.seed import SeedNote, SeedTheme, load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def _quarter_theme(pitches: list[int], beats_per_bar: int) -> SeedTheme:
    notes = tuple(
        SeedNote(
            pitch=pitch,
            onset_beats=float(i),
            duration_beats=2.0 if i == len(pitches) - 1 else 1.0,
        )
        for i, pitch in enumerate(pitches)
    )
    return SeedTheme(
        notes=notes,
        rhythm=tuple(float(i) for i in range(len(pitches))),
        beats_per_bar=beats_per_bar,
    )


def _major_walk(length: int) -> list[int]:
    scale = (60, 62, 64, 65, 67, 69, 71, 72)
    return [scale[i % len(scale)] for i in range(length)]


def _long_verse():
    theme = _quarter_theme(_major_walk(25), 4)
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=8,
        develop_bars=4,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.0,
        progression_idx=0,
    )
    rng = np.random.default_rng(0)
    return render_piece(theme, params, sample_latents(rng), np.random.default_rng(1))


def test_second_statement_differs_from_first() -> None:
    piece = _long_verse()
    beats = piece.beats_per_bar
    # Recall starts after the 2-bar intro.
    recall_start = 2 * beats
    statement_bars = 7
    statement_beats = statement_bars * beats
    first = sorted(
        (n.pitch, round(n.onset_beats - recall_start, 6))
        for n in piece.score_notes
        if recall_start <= n.onset_beats < recall_start + statement_beats
        and n.pitch < 60
    )
    second = sorted(
        (n.pitch, round(n.onset_beats - recall_start - statement_beats, 6))
        for n in piece.score_notes
        if recall_start + statement_beats
        <= n.onset_beats
        < recall_start + 2 * statement_beats
        and n.pitch < 60
    )
    assert first and second
    assert first != second


def test_return_is_not_a_literal_copy() -> None:
    piece = _long_verse()
    recall_notes = sorted(
        (n.pitch for n in piece.score_notes if n.phrase == "recall" and n.pitch >= 60),
    )
    return_notes = sorted(
        (n.pitch for n in piece.score_notes if n.phrase == "return" and n.pitch >= 60),
    )
    assert recall_notes and return_notes
    assert return_notes != recall_notes
    # Return is compressed: fewer melody notes than the double-statement recall.
    assert len(return_notes) < len(recall_notes)


def test_transition_bars_break_old_abutments() -> None:
    theme = load_seed_theme(FIXTURE)
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=8,
        return_bars=8,
        develop_bars=4,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.0,
        progression_idx=0,
    )
    import numpy as np

    from scherzo.compose import render_piece, sample_latents

    rng = np.random.default_rng(0)
    piece = render_piece(theme, params, sample_latents(rng), np.random.default_rng(1))
    names = [name for name, _ in piece.form]
    assert "intro" in names
    assert "bridge" in names
    # Doodle no longer abuts contrast directly.
    assert names.index("doodle") + 1 != names.index("contrast")
    assert names[names.index("doodle") + 1] == "bridge"
    # Section lengths are not all multiples of 4/8.
    lengths = [bars for _, bars in piece.form]
    assert any(bars not in (4, 8, 16) for bars in lengths)
