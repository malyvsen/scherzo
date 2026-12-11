from dataclasses import replace

from scherzo.compose import Piece
from scherzo.critics import score_breakdown
from scherzo.score import NoteEvent
from scherzo.seed import SeedTheme


def test_unplayable_stack_scores_below_rolled_equivalent(
    lullaby_theme: SeedTheme,
) -> None:
    theme = lullaby_theme
    pitches = (60, 64, 67, 72, 76, 79)
    stack = tuple(
        NoteEvent(
            pitch=pitch,
            onset_beats=0.0,
            duration_beats=1.0,
            velocity=80,
            sustain=True,
        )
        for pitch in pitches
    )
    rolled = tuple(
        NoteEvent(
            pitch=pitch,
            onset_beats=i * 0.1,
            duration_beats=1.0,
            velocity=80,
            sustain=True,
        )
        for i, pitch in enumerate(pitches)
    )
    assert (
        score_breakdown(rolled, theme)["total"] > score_breakdown(stack, theme)["total"]
    )


def test_flat_velocity_scores_below_shaped(
    lullaby_theme: SeedTheme, lullaby_piece_42: Piece
) -> None:
    theme = lullaby_theme
    piece = lullaby_piece_42
    flat = tuple(replace(event, velocity=80) for event in piece.events)
    assert (
        score_breakdown(piece.events, theme)["total"]
        > score_breakdown(flat, theme)["total"]
    )


def test_subtle_humanization_scores_at_or_above_extreme_spread(
    lullaby_theme: SeedTheme,
) -> None:
    theme = lullaby_theme
    pitches = (60, 64, 67)
    subtle = tuple(
        NoteEvent(
            pitch=pitch,
            onset_beats=10.0 + i * 0.012,
            duration_beats=1.0,
            velocity=80,
            sustain=True,
        )
        for i, pitch in enumerate(pitches)
    )
    extreme = tuple(
        NoteEvent(
            pitch=pitch,
            onset_beats=10.0 + i * 0.1,
            duration_beats=1.0,
            velocity=80,
            sustain=True,
        )
        for i, pitch in enumerate(pitches)
    )
    assert (
        score_breakdown(subtle, theme)["total"]
        >= score_breakdown(extreme, theme)["total"]
    )
