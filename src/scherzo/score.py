"""Score model: the composer's fixed score and the pianist's performance of it.

A run grows a voiced score (``ScoreNote`` events carrying hand, phrase, and
harmonic function) and then shapes a performance of that fixed score: a
``TempoMap`` of beat-to-bpm points plus small beat offsets, per-note dynamics
and touch, and harmony-synced ``PedalPoint`` changes. ``NoteEvent`` is the
performed note; ``Performance`` bundles the fixed score with its shaping so
MIDI and audio render from the same data.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal

Voice = Literal["RH", "LH"]


@dataclass(frozen=True)
class NoteEvent:
    pitch: int  # MIDI 21-108
    onset_beats: float
    duration_beats: float
    velocity: int  # 1-127
    sustain: bool = False
    una_corda: bool = False


@dataclass(frozen=True)
class ScoreNote:
    """Composer's voiced score event: fixed pitch/rhythm plus voice and function."""

    pitch: int
    onset_beats: float
    duration_beats: float
    velocity: int
    voice: Voice
    phrase: str  # section name owning the onset ("recall", "doodle", ...)
    degree: int  # fitted progression degree for the bar
    sustain: bool = False
    una_corda: bool = False


@dataclass(frozen=True)
class TempoMap:
    """Monotonic beat-to-bpm points; constant single-point maps sound as today."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        for (first_beat, first_bpm), (second_beat, second_bpm) in itertools.pairwise(
            self.points
        ):
            if second_beat < first_beat:
                raise ValueError("tempo map beats must be non-decreasing")
            if first_bpm <= 0 or second_bpm <= 0:
                raise ValueError("tempo map bpms must be positive")
        if self.points and self.points[0][1] <= 0:
            raise ValueError("tempo map bpms must be positive")

    @staticmethod
    def constant(bpm: float) -> TempoMap:
        return TempoMap(points=((0.0, float(bpm)),))

    def is_constant(self) -> bool:
        return len(self.points) <= 1 or all(
            bpm == self.points[0][1] for _, bpm in self.points
        )

    def bpm_at(self, beat: float) -> float:
        """Stepwise tempo (holds until the next point) so audio matches MIDI."""
        if not self.points:
            raise ValueError("empty tempo map")
        current = self.points[0][1]
        for point_beat, point_bpm in self.points:
            if beat < point_beat:
                break
            current = point_bpm
        return current

    def seconds_at(self, beat: float) -> float:
        """Beat-to-seconds via stepwise integration; exact for constant maps."""
        if not self.points:
            raise ValueError("empty tempo map")
        if self.is_constant():
            bpm = self.points[0][1]
            beat_seconds = 60.0 / bpm
            return beat * beat_seconds
        origin = self.points[0][0]
        if beat < origin:
            return -self._seconds_between(beat, origin)
        total = 0.0
        cursor = origin
        current_bpm = self.points[0][1]
        for point_beat, point_bpm in self.points[1:]:
            if point_beat <= cursor:
                current_bpm = point_bpm
                continue
            segment_end = min(point_beat, beat)
            if segment_end > cursor:
                total += (segment_end - cursor) * (60.0 / current_bpm)
                cursor = segment_end
            current_bpm = point_bpm
            if cursor >= beat:
                break
        if beat > cursor:
            total += (beat - cursor) * (60.0 / current_bpm)
        return total

    def _seconds_between(self, start: float, end: float) -> float:
        return self.seconds_at(end) - self.seconds_at(start)

    def seconds_between(self, start: float, end: float) -> float:
        if end < start:
            raise ValueError("end must not precede start")
        if self.is_constant():
            bpm = self.points[0][1]
            beat_seconds = 60.0 / bpm
            return (end - start) * beat_seconds
        return self.seconds_at(end) - self.seconds_at(start)


@dataclass(frozen=True)
class PedalPoint:
    onset_beats: float
    value: int  # 0-127, 127 = full down


@dataclass(frozen=True)
class Performance:
    """Pianist output: fixed score plus shaping (tempo map, pedal, offsets)."""

    score_notes: tuple[ScoreNote, ...]
    events: tuple[NoteEvent, ...]
    tempo_map: TempoMap
    pedal_points: tuple[PedalPoint, ...]


def phrase_spans(
    form: tuple[tuple[str, int], ...], beats_per_bar: int
) -> list[tuple[float, float, str]]:
    """Beat spans per section: (start, end, name) in section order."""
    spans: list[tuple[float, float, str]] = []
    cursor = 0.0
    for name, bars in form:
        end = cursor + bars * beats_per_bar
        spans.append((cursor, end, name))
        cursor = end
    return spans


def span_index(spans: list[tuple[float, float, str]], beat: float) -> int:
    """Index of the span owning `beat`; trailing spans own their end."""
    for idx, (start, end, _) in enumerate(spans):
        if beat < end or idx == len(spans) - 1:
            return idx
    return len(spans) - 1


def phrase_for_onset(
    onset_beats: float, form: tuple[tuple[str, int], ...], beats_per_bar: int
) -> str:
    """Section name owning an onset; empty form yields an empty phrase."""
    spans = phrase_spans(form, beats_per_bar)
    if not spans:
        return ""
    return spans[span_index(spans, onset_beats)][2]


_CADENCE_DEGREES = {
    "recall": 4,
    "doodle": 4,
    "contrast": 5,
    "develop": 4,
    "return": 0,
    "coda": 0,
    "bridge": 4,
}


def _cadence_degree(section: str) -> int:
    """Labeled cadence degree closing a section: V for open phrases, I to end."""
    return _CADENCE_DEGREES.get(section, 4)
