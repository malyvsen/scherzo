from dataclasses import replace
from pathlib import Path

from scherzo.compose import Piece
from scherzo.critics import score_breakdown
from scherzo.score import NoteEvent
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def test_unplayable_stack_scores_below_rolled_equivalent() -> None:
    theme = load_seed_theme(FIXTURE)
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
    lullaby_piece_42: Piece, lullaby_theme
) -> None:
    theme = lullaby_theme
    piece = lullaby_piece_42
    flat = tuple(replace(event, velocity=80) for event in piece.events)
    assert (
        score_breakdown(piece.events, theme)["total"]
        > score_breakdown(flat, theme)["total"]
    )
