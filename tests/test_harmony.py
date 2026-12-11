from collections import Counter
from pathlib import Path

from scherzo.compose import compose
from scherzo.score import _cadence_degree
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def _spans(piece):
    spans = []
    cursor = 0.0
    for name, bars in piece.form:
        spans.append((cursor, cursor + bars * piece.beats_per_bar, name))
        cursor += bars * piece.beats_per_bar
    return spans


def test_every_phrase_ends_on_labeled_cadence() -> None:
    piece = compose(load_seed_theme(FIXTURE), seed=11)
    beats = piece.beats_per_bar
    for start, end, name in _spans(piece):
        last_bar = int((end - 1e-9) // beats)
        degrees = {
            note.degree
            for note in piece.score_notes
            if last_bar * beats <= note.onset_beats < (last_bar + 1) * beats
        }
        assert degrees, name
        assert degrees == {_cadence_degree(name)}, (name, degrees)


def test_bass_motion_is_mostly_stepwise() -> None:
    piece = compose(load_seed_theme(FIXTURE), seed=11)
    beats = piece.beats_per_bar
    total_bars = sum(bars for _, bars in piece.form)
    downbeats: list[int] = []
    for bar in range(total_bars):
        candidates = [
            note.pitch
            for note in piece.score_notes
            if bar * beats <= note.onset_beats < bar * beats + 0.5 and note.pitch < 60
        ]
        if candidates:
            downbeats.append(min(candidates))
    assert len(downbeats) > 8
    import itertools

    steps = [abs(b - a) for a, b in itertools.pairwise(downbeats)]
    assert sum(1 for step in steps if step <= 2) / len(steps) > 0.7


def test_develop_visits_non_tonic_and_return_resolves() -> None:
    import numpy as np

    from scherzo.compose import RealizedParams, render_piece, sample_latents

    theme = load_seed_theme(FIXTURE)
    rng = np.random.default_rng(0)
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=8,
        develop_bars=8,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.0,
        progression_idx=0,
    )
    piece = render_piece(theme, params, sample_latents(rng), np.random.default_rng(1))
    develop_degrees = [n.degree for n in piece.score_notes if n.phrase == "develop"]
    assert develop_degrees
    common, _ = Counter(develop_degrees).most_common(1)[0]
    assert common != 0
    return_notes = [n for n in piece.score_notes if n.phrase == "return"]
    assert return_notes
    assert return_notes[-1].degree == 0


def test_bridges_prepare_contrast() -> None:
    piece = compose(load_seed_theme(FIXTURE), seed=11)
    names = [name for name, _ in piece.form]
    assert "bridge" in names
    assert names.index("bridge") < names.index("contrast")
