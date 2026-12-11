import numpy as np

from scherzo.compose import (
    _augment_motto,
    _diatonic_neighbor,
    _diatonic_ornament,
    _extract_motto,
    _fragment_motto,
    _invert_motto,
    _recombine_motto,
    _retrograde_motto,
    _transpose_motto,
)
from scherzo.score import NoteEvent

_TONIC = 60
_MAJOR = (0, 2, 4, 5, 7, 9, 11)


def _motto() -> list[NoteEvent]:
    return [
        NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=62, onset_beats=1.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=64, onset_beats=2.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=67, onset_beats=3.0, duration_beats=1.0, velocity=80),
    ]


def test_extract_motto_is_head_only_and_short() -> None:
    melody = [
        NoteEvent(pitch=60 + i, onset_beats=float(i), duration_beats=1.0, velocity=72)
        for i in range(16)
    ]
    motto = _extract_motto(melody, 4)
    assert 2 <= len(motto) <= 5
    assert all(note.onset_beats < 2 * 4 for note in melody[: len(motto)])


def test_transpose_moves_diatonically() -> None:
    transposed = _transpose_motto(_motto(), 1, _TONIC, _MAJOR)
    assert [n.pitch for n in transposed] == [62, 64, 65, 69]


def test_inversion_mirrors_around_first_degree() -> None:
    inverted = _invert_motto(_motto(), _TONIC, _MAJOR)
    assert inverted[0].pitch == 60
    assert [n.pitch for n in inverted] == [60, 59, 57, 53]
    allowed = {(60 + interval) % 12 for interval in _MAJOR}
    assert all(n.pitch % 12 in allowed for n in inverted)


def test_retrograde_reverses_pitch_order() -> None:
    retro = _retrograde_motto(_motto())
    assert [n.pitch for n in retro] == [67, 64, 62, 60]
    assert [n.onset_beats for n in retro] == [0.0, 1.0, 2.0, 3.0]


def test_fragment_and_recombine() -> None:
    motto = _motto()
    head, tail = _fragment_motto(motto, 2), _fragment_motto(list(reversed(motto)), 2)
    combined = _recombine_motto([head, tail])
    assert len(combined) == 4
    assert (
        combined[2].onset_beats >= combined[1].onset_beats + combined[1].duration_beats
    )


def test_augmentation_and_diminution_scale_time() -> None:
    motto = _motto()
    doubled = _augment_motto(motto, 2.0)
    assert [n.duration_beats for n in doubled] == [2.0, 2.0, 2.0, 2.0]
    halved = _augment_motto(motto, 0.5)
    assert [n.duration_beats for n in halved] == [0.5, 0.5, 0.5, 0.5]


def test_diatonic_neighbor_stays_in_key() -> None:
    allowed = {(60 + interval) % 12 for interval in _MAJOR}
    assert _diatonic_neighbor(60, _TONIC, _MAJOR, 1) % 12 in allowed
    assert _diatonic_neighbor(60, _TONIC, _MAJOR, -1) % 12 in allowed


def test_ornaments_stay_in_key_and_steal_time() -> None:
    allowed = {(60 + interval) % 12 for interval in _MAJOR}
    for trial in range(20):
        host = NoteEvent(
            pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80, sustain=True
        )
        ornamented = _diatonic_ornament(
            host, _TONIC, _MAJOR, np.random.default_rng(trial)
        )
        assert all(n.pitch % 12 in allowed for n in ornamented)
        # Steals time: total span equals the host duration.
        span = (
            max(n.onset_beats + n.duration_beats for n in ornamented) - host.onset_beats
        )
        assert span == host.duration_beats
        assert ornamented[0].duration_beats < host.duration_beats
