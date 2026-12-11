import numpy as np

from scherzo.compose import Piece
from scherzo.score import phrase_spans


def test_pedal_changes_align_with_harmonic_onsets(lullaby_piece_11: Piece) -> None:
    piece = lullaby_piece_11
    assert piece.pedal_points
    beats = piece.beats_per_bar
    spans = phrase_spans(piece.form, beats)
    fast = {"develop", "contrast"}

    def phrase_of(onset: float) -> str:
        for start, end, name in spans:
            if onset < end or name == spans[-1][2]:
                return name
        return spans[-1][2]

    for point in piece.pedal_points:
        name = phrase_of(point.onset_beats + 1e-6)
        if name not in fast:
            # Cantabile holds across chords: changes land on bar lines.
            assert round(point.onset_beats % beats, 6) == 0.0


def test_fast_passages_change_pedal_more_often(lullaby_piece_11: Piece) -> None:
    piece = lullaby_piece_11
    beats = piece.beats_per_bar
    spans = phrase_spans(piece.form, beats)
    counts: dict[str, int] = {}
    lengths: dict[str, float] = {}
    for start, end, name in spans:
        lengths[name] = lengths.get(name, 0.0) + (end - start)
    for point in piece.pedal_points:
        for start, end, name in spans:
            if start - 1e-9 <= point.onset_beats < end or (
                point.onset_beats == end == spans[-1][1]
            ):
                counts[name] = counts.get(name, 0) + 1
                break
    assert "develop" in counts and "recall" in counts
    fast_rate = counts.get("develop", 0) / max(1e-6, lengths.get("develop", 1.0))
    slow_rate = counts.get("recall", 0) / max(1e-6, lengths.get("recall", 1.0))
    assert fast_rate > 2.0 * slow_rate


def test_pedal_drives_midi_not_section_sustain(lullaby_piece_11: Piece) -> None:
    piece = lullaby_piece_11
    assert piece.pedal_points
    # Performed sustain is selective now, not True almost everywhere.
    assert any(not e.sustain for e in piece.events)
    assert any(e.sustain for e in piece.events)


def test_audio_peak_guard_holds() -> None:
    from scherzo.render import NumpySampler
    from scherzo.score import NoteEvent

    sr = 22050
    t = np.arange(3 * sr) / sr
    sine = (0.9 * np.sin(2 * np.pi * 261.63 * t) * np.exp(-t / 1.2)).astype(np.float32)
    sine /= np.max(np.abs(sine))
    sampler = NumpySampler.from_audios({("C4", 8): sine}, sample_rate=sr)
    audio = sampler.render_events(
        (
            NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=120),
            NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=120),
            NoteEvent(pitch=60, onset_beats=0.5, duration_beats=1.0, velocity=120),
        ),
        60.0,
    )
    assert float(np.max(np.abs(audio))) <= 1.0 + 1e-6


def test_una_corda_only_as_return_pp_color(lullaby_piece_11: Piece) -> None:
    piece = lullaby_piece_11
    for event in piece.events:
        if event.una_corda:
            # Only return phrases may carry soft pedal now.
            spans = phrase_spans(piece.form, piece.beats_per_bar)
            for start, end, name in spans:
                if start - 1e-9 <= event.onset_beats < end:
                    assert name == "return"
                    break
