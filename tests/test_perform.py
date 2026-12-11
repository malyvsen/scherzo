from pathlib import Path

import numpy as np

from scherzo.compose import NoteEvent, compose
from scherzo.perform import apply_timing, build_tempo_map
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def _two_voice_pair(onset: float = 10.0) -> tuple[NoteEvent, ...]:
    return (
        NoteEvent(pitch=72, onset_beats=onset, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=36, onset_beats=onset, duration_beats=1.0, velocity=70),
    )


def test_tempo_map_has_phrase_arch_and_ritenuto() -> None:
    rng = np.random.default_rng(0)
    form = (("recall", 8), ("doodle", 4), ("develop", 8), ("return", 8))
    tempo_map = build_tempo_map(form, 4, 100.0, rng)
    assert len(tempo_map.points) == 8 * 4 + 4 * 4 + 8 * 4 + 8 * 4 + 1
    beats, bpms = zip(*tempo_map.points, strict=True)
    assert list(beats) == sorted(beats)
    # Final-phrase ritenuto: last point below base.
    assert bpms[-1] < 100.0
    # Mid-phrase push above phrase ends somewhere in the first phrase.
    first_phrase = bpms[: 8 * 4 + 1]
    assert max(first_phrase) > first_phrase[0]
    assert max(first_phrase) > first_phrase[-1]


def test_contrast_presses_forward() -> None:
    form_plain = (("recall", 8), ("develop", 8))
    form_contrast = (("recall", 8), ("contrast", 8))
    plain = build_tempo_map(form_plain, 4, 100.0, np.random.default_rng(1))
    pressed = build_tempo_map(form_contrast, 4, 100.0, np.random.default_rng(1))
    _, plain_bpms = zip(*plain.points, strict=True)
    _, pressed_bpms = zip(*pressed.points, strict=True)
    # Contrast bars (second half) average faster than the plain develop.
    assert sum(pressed_bpms[32:]) / len(pressed_bpms[32:]) > sum(plain_bpms[32:]) / len(
        plain_bpms[32:]
    )


def test_timing_offsets_are_smooth() -> None:
    import itertools

    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    remaining = list(piece.score_notes)
    deltas: list[float] = []
    for performed in sorted(piece.events, key=lambda e: (e.onset_beats, e.pitch)):
        best_idx = min(
            range(len(remaining)),
            key=lambda i: (
                remaining[i].pitch != performed.pitch,
                abs(remaining[i].onset_beats - performed.onset_beats),
            ),
        )
        score = remaining.pop(best_idx)
        assert score.pitch == performed.pitch
        deltas.append(performed.onset_beats - score.onset_beats)
    assert deltas
    diffs = [abs(b - a) for a, b in itertools.pairwise(deltas)]
    # Correlated wander plus intentional asynchrony stays under a tenth of a beat.
    assert max(diffs) < 0.10


def test_melody_leads_bass_on_shared_onsets() -> None:
    form = (("recall", 4),)
    timed, tempo_map = apply_timing(
        _two_voice_pair(), form, 4, 100.0, np.random.default_rng(3)
    )
    by_pitch = {event.pitch: event.onset_beats for event in timed}
    assert by_pitch[72] < by_pitch[36]
    lead_ms = (by_pitch[36] - by_pitch[72]) * 60000.0 / tempo_map.bpm_at(10.0)
    # Smooth wander shares the onset, so the gap is the 10-30ms lead.
    assert 10.0 <= lead_ms <= 30.0


def test_loud_chord_spreads_25_to_40ms() -> None:
    chord = (
        NoteEvent(pitch=60, onset_beats=10.0, duration_beats=1.0, velocity=110),
        NoteEvent(pitch=64, onset_beats=10.0, duration_beats=1.0, velocity=110),
        NoteEvent(pitch=67, onset_beats=10.0, duration_beats=1.0, velocity=115),
    )
    timed, tempo_map = apply_timing(
        chord, (("recall", 4),), 4, 100.0, np.random.default_rng(5)
    )
    onsets = sorted(event.onset_beats for event in timed)
    spread_ms = (onsets[-1] - onsets[0]) * 60000.0 / tempo_map.bpm_at(10.0)
    assert 25.0 <= spread_ms <= 40.0
    # Highest earliest.
    assert timed[0].pitch == 67 or min(timed, key=lambda e: e.onset_beats).pitch == 67


def test_same_seed_rerenders_identically() -> None:
    theme = load_seed_theme(FIXTURE)
    first, second = compose(theme, seed=11), compose(theme, seed=11)
    assert first.events == second.events
    assert first.tempo_map == second.tempo_map
