from pathlib import Path

import mido
import pytest

from scherzo.seed import SeedNote, load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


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


def test_drums_excluded_and_tracks_merged(tmp_path: Path) -> None:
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
    theme = load_seed_theme(path)
    assert sorted(note.pitch for note in theme.notes) == [48, 72]
