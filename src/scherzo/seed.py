"""Seed theme ingestion: load a lullaby-like Type-1 MIDI into a melody + rhythm skeleton."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import mido

logger = logging.getLogger(__name__)

_DRUM_CHANNEL = 9
_EIGHTH_NOTE = 0.5


@dataclass(frozen=True)
class SeedNote:
    pitch: int  # MIDI note number, 0-127
    onset_beats: float
    duration_beats: float


@dataclass(frozen=True)
class SeedTheme:
    """Melody notes plus a downsampled rhythm skeleton (unique eighth-note-grid onsets)."""

    notes: tuple[SeedNote, ...]
    rhythm: tuple[float, ...]

    def intervals(self) -> tuple[int, ...]:
        """Successive melodic intervals in semitones."""
        return tuple(
            second.pitch - first.pitch
            for first, second in itertools.pairwise(self.notes)
        )


def load_seed_theme(path: str | Path) -> SeedTheme:
    """Load a seed theme MIDI, raising FileNotFoundError naming the exact path if absent."""
    midi_path = Path(path)
    if not midi_path.is_file():
        raise FileNotFoundError(
            f"seed theme not found: expected a MIDI file at {midi_path} "
            "(place a lullaby-like Type-1 MIDI there)"
        )
    mid = mido.MidiFile(midi_path)
    notes = _extract_notes(mid)
    if not notes:
        raise ValueError(f"seed theme has no usable notes: {midi_path}")
    notes.sort(key=lambda note: (note.onset_beats, note.pitch))
    rhythm = tuple(
        sorted(
            {round(note.onset_beats / _EIGHTH_NOTE) * _EIGHTH_NOTE for note in notes}
        )
    )
    theme = SeedTheme(notes=tuple(notes), rhythm=rhythm)
    logger.debug("loaded seed theme %s: %d notes", midi_path, len(notes))
    return theme


def _extract_notes(mid: mido.MidiFile) -> list[SeedNote]:
    notes: list[SeedNote] = []
    pending: dict[int, list[float]] = {}
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type not in ("note_on", "note_off") or msg.channel == _DRUM_CHANNEL:
                continue
            is_attack = msg.type == "note_on" and msg.velocity > 0
            if is_attack:
                pending.setdefault(msg.note, []).append(tick / mid.ticks_per_beat)
            elif pending.get(msg.note):
                onset = pending[msg.note].pop(0)
                duration = tick / mid.ticks_per_beat - onset
                if duration > 0:
                    notes.append(
                        SeedNote(
                            pitch=msg.note, onset_beats=onset, duration_beats=duration
                        )
                    )
    return notes
