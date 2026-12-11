from pathlib import Path

import numpy as np

from scherzo.compose import compose
from scherzo.perform import apply_timing, build_tempo_map
from scherzo.score import NoteEvent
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


def test_melody_velocity_exceeds_accompaniment() -> None:
    from scherzo.perform import apply_dynamics_and_articulation

    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    # Re-voice the timed score to isolate the pianist's hierarchy.
    timed = tuple(
        NoteEvent(
            pitch=note.pitch,
            onset_beats=note.onset_beats,
            duration_beats=note.duration_beats,
            velocity=80,
            sustain=note.sustain,
            una_corda=note.una_corda,
        )
        for note in piece.score_notes
    )
    voiced = apply_dynamics_and_articulation(
        timed, piece.form, piece.beats_per_bar, 80, np.random.default_rng(0)
    )
    melody = [e.velocity for e in voiced if e.pitch >= 60]
    accompaniment = [e.velocity for e in voiced if e.pitch < 60]
    assert melody and accompaniment
    assert sum(melody) / len(melody) > sum(accompaniment) / len(accompaniment) + 3.0


def test_downbeats_exceed_weak_beats() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    beats = piece.beats_per_bar
    down = [
        e.velocity
        for e in piece.events
        if min(e.onset_beats % beats, beats - e.onset_beats % beats) < 0.12
    ]
    weak = [
        e.velocity
        for e in piece.events
        if min(e.onset_beats % beats, beats - e.onset_beats % beats) >= 0.12
    ]
    assert down and weak
    assert sum(down) / len(down) > sum(weak) / len(weak)


def test_dynamic_range_wider_but_peak_guarded() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    velocities = [e.velocity for e in piece.events]
    assert max(velocities) <= 120
    assert min(velocities) >= 20
    assert max(velocities) - min(velocities) > 15


def test_articulation_legato_vs_detached() -> None:
    from scherzo.score import phrase_spans

    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    spans = phrase_spans(piece.form, piece.beats_per_bar)

    def phrase_of(onset: float) -> str:
        for start, end, name in spans:
            if onset < end:
                return name
        return spans[-1][2]

    by_phrase: dict[str, list[float]] = {}
    score_by_phrase: dict[str, list[float]] = {}
    for event in piece.events:
        by_phrase.setdefault(phrase_of(event.onset_beats), []).append(
            event.duration_beats
        )
    for note in piece.score_notes:
        score_by_phrase.setdefault(note.phrase, []).append(note.duration_beats)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    assert mean(by_phrase["recall"]) > mean(score_by_phrase["recall"])
    assert mean(by_phrase["doodle"]) < mean(score_by_phrase["doodle"])
