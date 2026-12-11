"""Pianist: shape a fixed score with tempo, asynchrony, and touch.

Pure functions only; I/O stays at the ``cli.generate`` edge. All randomness
comes from the caller-provided single-seed fork so one seed still yields one
deterministic performance.
"""

from __future__ import annotations

import math

import numpy as np

from scherzo.compose import NoteEvent, TempoMap

_MELODY_SPLIT = 60
_LEAD_MS_LO, _LEAD_MS_HI = 10.0, 30.0
_SPREAD_MS_LO, _SPREAD_MS_HI = 25.0, 40.0
_SMOOTH_MS_STD = 8.0


def phrase_spans(
    form: tuple[tuple[str, int], ...], beats_per_bar: int
) -> list[tuple[float, float, str]]:
    spans: list[tuple[float, float, str]] = []
    cursor = 0.0
    for name, bars in form:
        end = cursor + bars * beats_per_bar
        spans.append((cursor, end, name))
        cursor = end
    return spans


def build_tempo_map(
    form: tuple[tuple[str, int], ...],
    beats_per_bar: int,
    base_bpm: float,
    rng: np.random.Generator,
) -> TempoMap:
    """Phrase-arch rubato plus ritenuto and contrast press, with smooth wander."""
    spans = phrase_spans(form, beats_per_bar)
    total_beats = round(sum(bars for _, bars in form) * beats_per_bar)
    if total_beats <= 0:
        return TempoMap.constant(base_bpm)
    ease_by_phrase = [float(rng.uniform(0.05, 0.15)) for _ in spans]
    raw = rng.normal(0.0, 1.0, total_beats + 1)
    smooth = _smooth_series(raw)
    points: list[tuple[float, float]] = []
    for beat in range(total_beats + 1):
        span_idx = _span_index(spans, float(beat))
        start, end, name = spans[span_idx]
        length = max(1e-6, end - start)
        position = min(1.0, max(0.0, (beat - start) / length))
        arch = math.sin(math.pi * position)
        ease = ease_by_phrase[span_idx]
        factor = 1.0 + 0.05 * arch - ease * (1.0 - arch)
        if span_idx == len(spans) - 1:
            factor *= 1.0 - 0.20 * position
        if name == "contrast":
            factor *= 1.07
        factor *= 1.0 + 0.02 * smooth[beat]
        factor = min(1.35, max(0.60, factor))
        points.append((float(beat), float(base_bpm * factor)))
    return TempoMap(points=tuple(points))


def apply_timing(
    events: tuple[NoteEvent, ...] | list[NoteEvent],
    form: tuple[tuple[str, int], ...],
    beats_per_bar: int,
    base_bpm: float,
    rng: np.random.Generator,
) -> tuple[tuple[NoteEvent, ...], TempoMap]:
    """Shape timing only: tempo map plus small beat offsets (MIDI/audio agree)."""
    tempo_map = build_tempo_map(form, beats_per_bar, base_bpm, rng)
    smooth_offsets = _smooth_offset_series(events, form, beats_per_bar, tempo_map, rng)
    grouped: dict[float, list[int]] = {}
    for idx, event in enumerate(events):
        grouped.setdefault(round(event.onset_beats, 6), []).append(idx)
    offsets = [0.0] * len(list(events))
    for key in sorted(grouped):
        indices = grouped[key]
        group = [events[i] for i in indices]
        onset = group[0].onset_beats
        bpm = tempo_map.bpm_at(onset)
        if len(group) >= 3 and max(e.velocity for e in group) >= 100:
            spread_ms = float(rng.uniform(_SPREAD_MS_LO, _SPREAD_MS_HI))
            ordered = sorted(indices, key=lambda i: events[i].pitch)
            total = len(ordered)
            for rank, idx in enumerate(ordered):
                # Highest earliest (melody lead), lowest latest.
                fraction = 0.5 - (rank / (total - 1)) if total > 1 else 0.0
                ms = fraction * spread_ms
                offsets[idx] += ms * bpm / 60000.0
        elif any(e.pitch >= _MELODY_SPLIT for e in group) and any(
            e.pitch < _MELODY_SPLIT for e in group
        ):
            lead_ms = float(rng.uniform(_LEAD_MS_LO, _LEAD_MS_HI))
            for idx in indices:
                if events[idx].pitch >= _MELODY_SPLIT:
                    offsets[idx] -= lead_ms * bpm / 60000.0
    timed: list[NoteEvent] = []
    for idx, event in enumerate(events):
        delta = smooth_offsets[idx] + offsets[idx]
        onset = max(0.0, event.onset_beats + delta)
        timed.append(
            NoteEvent(
                pitch=event.pitch,
                onset_beats=onset,
                duration_beats=event.duration_beats,
                velocity=event.velocity,
                sustain=event.sustain,
                una_corda=event.una_corda,
            )
        )
    timed.sort(key=lambda e: (e.onset_beats, e.pitch))
    return tuple(timed), tempo_map


_SECTION_OFFSET = {
    "recall": 0.0,
    "doodle": -3.0,
    "contrast": 25.0,
    "develop": 0.0,
    "return": 2.0,
    "coda": 5.0,
}

_SMOOTH_VEL_STD = 2.5


def apply_dynamics_and_articulation(
    events: tuple[NoteEvent, ...] | list[NoteEvent],
    form: tuple[tuple[str, int], ...],
    beats_per_bar: int,
    base_velocity: int,
    rng: np.random.Generator,
) -> tuple[NoteEvent, ...]:
    """Hierarchical dynamics plus legato/detached touch; correlated, peak-guarded."""
    spans = phrase_spans(form, beats_per_bar)
    total_beats = sum(bars for _, bars in form) * beats_per_bar
    count = round(total_beats // 2.0) + 2
    controls = rng.normal(0.0, _SMOOTH_VEL_STD, count)
    melody_boost = float(rng.uniform(8.0, 12.0))
    next_is_contrast = {
        idx: (spans[idx + 1][2] == "contrast" if idx + 1 < len(spans) else False)
        for idx in range(len(spans))
    }
    shaped: list[NoteEvent] = []
    for event in events:
        span_idx = _span_index(spans, event.onset_beats)
        start, end, name = spans[span_idx] if spans else (0.0, 1.0, "")
        length = max(1e-6, end - start)
        position = min(1.0, max(0.0, (event.onset_beats - start) / length))
        arch = math.sin(math.pi * position)
        swell = 6.0 * arch
        beat_pos = event.onset_beats % beats_per_bar if beats_per_bar else 0.0
        near_downbeat = min(beat_pos, beats_per_bar - beat_pos) < 0.12
        near_half = abs(beat_pos - 2.0) < 0.12 if beats_per_bar == 4 else False
        metric = 5.0 if near_downbeat else (3.0 if near_half else 0.0)
        is_melody = event.pitch >= _MELODY_SPLIT
        voice = melody_boost / 2.0 if is_melody else -melody_boost / 2.0
        bass = 4.0 if (not is_melody and near_downbeat) else 0.0
        section = _SECTION_OFFSET.get(name, 0.0)
        crescendo = 0.0
        if name == "contrast":
            crescendo = 10.0 * position
        elif next_is_contrast.get(span_idx, False):
            crescendo = 6.0 * position
        smooth = _interpolated_control(controls, event.onset_beats, 2.0, count)
        raw = (
            base_velocity + section + swell + metric + voice + bass + crescendo + smooth
        )
        velocity = int(min(120, max(20, round(raw))))
        duration = event.duration_beats
        if name in ("recall", "return") and is_melody:
            duration = min(duration * 1.3, duration + 0.4)
        elif name in ("doodle", "contrast"):
            duration = max(0.1, duration * 0.7)
        shaped.append(
            NoteEvent(
                pitch=event.pitch,
                onset_beats=event.onset_beats,
                duration_beats=duration,
                velocity=velocity,
                sustain=event.sustain,
                una_corda=event.una_corda,
            )
        )
    shaped.sort(key=lambda e: (e.onset_beats, e.pitch))
    return tuple(shaped)


def _interpolated_control(
    controls: np.ndarray, beat: float, every: float, count: int
) -> float:
    position = beat / every
    left = math.floor(position)
    right = min(count - 1, left + 1)
    weight = position - left
    left = max(0, min(count - 1, left))
    return float((1.0 - weight) * controls[left] + weight * controls[right])


def _span_index(spans: list[tuple[float, float, str]], beat: float) -> int:
    for idx, (start, end, _) in enumerate(spans):
        if beat < end or idx == len(spans) - 1:
            return idx
    return len(spans) - 1


def _smooth_series(raw: np.ndarray) -> np.ndarray:
    """Two-pass boxcar so adjacent tempo points move together."""
    kernel = np.array([0.25, 0.5, 0.25])
    first = np.convolve(raw, kernel, mode="same")
    return np.convolve(first, kernel, mode="same")


def _smooth_offset_series(
    events: tuple[NoteEvent, ...] | list[NoteEvent],
    form: tuple[tuple[str, int], ...],
    beats_per_bar: int,
    tempo_map: TempoMap,
    rng: np.random.Generator,
) -> list[float]:
    """Correlated wander: sparse controls every 2 beats, linearly interpolated."""
    total_beats = sum(bars for _, bars in form) * beats_per_bar
    controls_every = 2.0
    count = round(total_beats // controls_every) + 2
    controls_ms = rng.normal(0.0, _SMOOTH_MS_STD, count)
    result: list[float] = []
    for event in events:
        position = event.onset_beats / controls_every
        left = math.floor(position)
        right = min(count - 1, left + 1)
        weight = position - left
        left = max(0, min(count - 1, left))
        ms = (1.0 - weight) * float(controls_ms[left]) + weight * float(
            controls_ms[right]
        )
        bpm = tempo_map.bpm_at(event.onset_beats)
        result.append(ms * bpm / 60000.0)
    return result
