from pathlib import Path

import mido
import pytest

from scherzo.seed import SeedNote, load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


def _write_melody(
    path: Path, events: list[tuple[int, int, int]], numerator: int | None = None
) -> None:
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    track = mido.MidiTrack()
    if numerator is not None:
        track.append(
            mido.MetaMessage(
                "time_signature", numerator=numerator, denominator=4, time=0
            )
        )
    for pitch, onset_ticks, duration_ticks in events:
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=onset_ticks))
        track.append(mido.Message("note_off", note=pitch, time=duration_ticks))
    mid.tracks.append(track)
    mid.save(path)


def test_load_fixture_is_deterministic() -> None:
    assert load_seed_theme(FIXTURE) == load_seed_theme(FIXTURE)


def test_fixture_melody_content() -> None:
    theme = load_seed_theme(FIXTURE)
    assert [note.pitch for note in theme.notes] == [
        60,
        60,
        67,
        67,
        69,
        69,
        67,
        65,
        65,
        64,
        64,
        62,
        62,
        60,
    ]
    assert theme.notes[0].onset_beats == 0.0
    assert theme.notes[-1] == SeedNote(pitch=60, onset_beats=14.0, duration_beats=2.0)
    assert theme.rhythm == (
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        8.0,
        9.0,
        10.0,
        11.0,
        12.0,
        13.0,
        14.0,
    )


def test_missing_seed_file_names_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mid"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        load_seed_theme(missing)


def test_empty_midi_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.mid"
    mido.MidiFile(type=1).save(path)
    with pytest.raises(ValueError, match=str(path)):
        load_seed_theme(path)


def test_drums_excluded_and_chord_keeps_top_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "two-track.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    melody = mido.MidiTrack()
    melody.append(mido.Message("note_on", note=72, velocity=80, time=0))
    melody.append(mido.Message("note_off", note=72, time=480))
    accompaniment = mido.MidiTrack()
    accompaniment.append(mido.Message("note_on", note=48, velocity=80, time=0))
    accompaniment.append(mido.Message("note_off", note=48, time=960))
    accompaniment.append(
        mido.Message("note_on", note=36, velocity=100, time=0, channel=9)
    )
    accompaniment.append(mido.Message("note_off", note=36, time=480, channel=9))
    mid.tracks.extend([melody, accompaniment])
    mid.save(path)
    with caplog.at_level("INFO", logger="scherzo.seed"):
        theme = load_seed_theme(path)
    assert [note.pitch for note in theme.notes] == [72]
    assert "dropped 1 lower" in caplog.text


def test_staggered_tracks_merge(tmp_path: Path) -> None:
    path = tmp_path / "staggered.mid"
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    first = mido.MidiTrack()
    first.append(mido.Message("note_on", note=72, velocity=80, time=0))
    first.append(mido.Message("note_off", note=72, time=480))
    second = mido.MidiTrack()
    second.append(mido.Message("note_on", note=48, velocity=80, time=480))
    second.append(mido.Message("note_off", note=48, time=480))
    mid.tracks.extend([first, second])
    mid.save(path)
    theme = load_seed_theme(path)
    assert sorted(note.pitch for note in theme.notes) == [48, 72]


def test_triple_meter_detected(tmp_path: Path) -> None:
    path = tmp_path / "triple.mid"
    _write_melody(path, [(60, 0, 480), (62, 0, 480)], numerator=3)
    assert load_seed_theme(path).beats_per_bar == 3


def test_missing_meter_defaults_to_four() -> None:
    assert load_seed_theme(FIXTURE).beats_per_bar == 4


def test_varied_durations_preserved(tmp_path: Path) -> None:
    path = tmp_path / "varied.mid"
    _write_melody(path, [(60, 0, 240), (62, 0, 480), (64, 0, 960)], numerator=4)
    theme = load_seed_theme(path)
    assert [note.duration_beats for note in theme.notes] == [0.5, 1.0, 2.0]
    assert theme.beats_per_bar == 4
