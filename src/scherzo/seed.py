"""Seed theme ingestion: load a full sung verse into a melody + rhythm skeleton.

Meter: ``SeedTheme.beats_per_bar`` is 3 when the MIDI's first time-signature
message has numerator 3, otherwise 4. A missing time signature defaults to 4.

Monophonic-melody policy: every non-drum track is merged, then notes sharing
an onset keep only the highest pitch (a lower-voiced accompaniment is dropped
and counted in the log). Drums (channel 9) are always excluded.

User-supplied MIDI contract: drop in any Type-1 MIDI. Full verses with true
onset/duration rhythms are preferred over opening-phrase skeletons. Missing
files raise ``FileNotFoundError`` naming the exact path; files with no usable
(non-drum) notes raise ``ValueError`` naming the path. Polyphonic input is
reduced per the policy above, never rejected; a missing time signature falls
back to 4/4 rather than failing.
"""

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
    beats_per_bar: int = (
        4  # 3 for triple (3/4) carols, else 4; missing meter defaults to 4
    )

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
    notes = _monophonize(_extract_notes(mid), midi_path)
    if not notes:
        raise ValueError(f"seed theme has no usable notes: {midi_path}")
    notes.sort(key=lambda note: (note.onset_beats, note.pitch))
    rhythm = tuple(
        sorted(
            {round(note.onset_beats / _EIGHTH_NOTE) * _EIGHTH_NOTE for note in notes}
        )
    )
    beats_per_bar = _detect_beats_per_bar(mid)
    theme = SeedTheme(notes=tuple(notes), rhythm=rhythm, beats_per_bar=beats_per_bar)
    logger.debug("loaded seed theme %s: %d notes", midi_path, len(notes))
    return theme


def _detect_beats_per_bar(mid: mido.MidiFile) -> int:
    """First time-signature numerator mapped to bars: 3 stays triple, else 4."""
    for track in mid.tracks:
        for msg in track:
            if msg.type == "time_signature":
                return 3 if msg.numerator == 3 else 4
    return 4


def _monophonize(notes: list[SeedNote], midi_path: Path) -> list[SeedNote]:
    """Keep the highest pitch per onset; log how many lower voices were dropped."""
    by_onset: dict[float, SeedNote] = {}
    for note in notes:
        incumbent = by_onset.get(note.onset_beats)
        if incumbent is None or note.pitch > incumbent.pitch:
            by_onset[note.onset_beats] = note
    dropped = len(notes) - len(by_onset)
    if dropped:
        logger.info(
            "seed theme %s: dropped %d lower voices sharing an onset"
            " (highest pitch wins)",
            midi_path,
            dropped,
        )
    return list(by_onset.values())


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
