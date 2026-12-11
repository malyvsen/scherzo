from pathlib import Path

import numpy as np

from scherzo.compose import compose
from scherzo.perform import phrase_spans
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def _piece(seed: int = 11):
    return compose(load_seed_theme(FIXTURE), seed=seed)


def test_pedal_changes_align_with_harmonic_onsets() -> None:
    piece = _piece()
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


def test_fast_passages_change_pedal_more_often() -> None:
    piece = _piece()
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


def test_pedal_drives_midi_not_section_sustain() -> None:

    piece = _piece()
    assert piece.pedal_points
    # Performed sustain is selective now, not True almost everywhere.
    assert any(not e.sustain for e in piece.events)
    assert any(e.sustain for e in piece.events)


def test_audio_peak_guard_holds() -> None:
    from scherzo.render import NumpySampler

    piece = _piece()
    notes = {}
    from scherzo.samples import NOTE_ROOTS, root_midi

    sr = 22050
    for root in NOTE_ROOTS:
        freq = 440.0 * 2 ** ((root_midi(root) - 69) / 12)
        t = np.arange(3 * sr) / sr
        signal = np.sin(2 * np.pi * freq * t) * np.exp(-t / 1.2)
        notes[(root, 8)] = (0.9 * signal / np.max(np.abs(signal))).astype(np.float32)
    sampler = NumpySampler.from_audios(notes, sample_rate=sr)
    audio = sampler.render_events(
        piece.events,
        piece.tempo_bpm,
        tempo_map=piece.effective_tempo_map(),
        pedal_points=piece.pedal_points or None,
    )
    assert float(np.max(np.abs(audio))) <= 1.0 + 1e-6


def test_una_corda_only_as_return_pp_color() -> None:
    piece = _piece()
    for event in piece.events:
        if event.una_corda:
            # Only return phrases may carry soft pedal now.
            spans = phrase_spans(piece.form, piece.beats_per_bar)
            for start, end, name in spans:
                if start - 1e-9 <= event.onset_beats < end:
                    assert name == "return"
                    break
