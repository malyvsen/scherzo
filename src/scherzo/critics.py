"""Critics: composer judges for the score, pianist judges for the performance.

Composer critics reward motivic economy across the motto transforms, an
activity arc, singable voice-leading, cadential closure on labeled degrees,
bass independence, and clean counterpoint. Pianist critics reward smooth
tempo, shaped dynamics, and clear pedaling. Anti-MIDI penalties punish exact
repetition, grid quantization, and flat velocity, and the per-hand proxy
penalizes unplayable stacks and spans. Extra score info defaults to neutral
so degenerate fixtures score without a form.
"""

from __future__ import annotations

import itertools
import math
import statistics

from scherzo.score import (
    NoteEvent,
    PedalPoint,
    ScoreNote,
    TempoMap,
    _cadence_degree,
    phrase_spans,
)
from scherzo.seed import SeedTheme

_PIANO_LO, _PIANO_HI = 21, 108

# Onsets within this window count as simultaneous: exact stacks group for
# playability while rolled notes stay separate, and only near-grid onsets
# count as quantized.
_ONSET_TOL_BEATS = 0.002

_ARCH_TEMPLATE = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.6, 0.3)
_ARC_DENSITY_WEIGHT = 0.375
_ARC_PITCH_WEIGHT = 0.375
_ARC_VELOCITY_WEIGHT = 0.25

_MOTIVIC_MIN_TYPES = 4
_MOTIVIC_FULL_TYPES = 8

_MELODY_MIN_PITCH = 54  # sustained seed-register voices

# Exposure: a tune is covered when a softer note sounds with it inside this
# onset window; above-cover only counts when close (third/sixth, not octaves).
_EXPOSURE_WINDOW_BEATS = 0.06
_EXPOSURE_CLOSE_ABOVE = 9
_EXPOSURE_GAP_RAMP = 2.0
_EXPOSURE_GAP_FULL = 8.0
_EXPOSURE_GAP_NONE = 20.0
_EXPOSURE_LEAD_TOL_BEATS = 0.05


def score_breakdown(
    events: tuple[NoteEvent, ...],
    seed: SeedTheme,
    score_notes: tuple[ScoreNote, ...] | None = None,
    tempo_map: TempoMap | None = None,
    pedal_points: tuple[PedalPoint, ...] | None = None,
    form: tuple[tuple[str, int], ...] | None = None,
    beats_per_bar: int | None = None,
) -> dict[str, float]:
    """Split critics: composer (motivic, arc, voice, cadence, bass, counterpoint).

    Pianist (tempo, dynamics, pedal) plus anti-MIDI (repetition, grid, flat),
    per-hand playability, and a soft exposure preference for a covered
    sotto-voce tune (covered above and below, small velocity gap, no lead).
    Extra info defaults to neutral for fixtures.
    """
    beats = beats_per_bar if beats_per_bar is not None else seed.beats_per_bar
    motivic = _motivic_score(events, seed)
    arc = _arc_score(events, beats)
    voice = _voice_score(events)
    cadence = _cadence_closure(score_notes, form, beats)
    bass_ind = _bass_independence(score_notes if score_notes is not None else events)
    counterpoint = _counterpoint_score(
        score_notes if score_notes is not None else events
    )
    tempo_smooth = _tempo_smoothness(tempo_map)
    dynamic_shape = _dynamic_shape(events)
    pedal_clarity = _pedal_clarity(pedal_points, form, beats)
    anti_repetition = _anti_repetition(events)
    grid_quant = _grid_quantization(events)
    flat_vel = _flat_velocity(events)
    exposure = _exposure_score(events)
    playability = _playability_penalty(
        events, score_notes if score_notes is not None else None
    )
    total = (
        0.25 * motivic
        + 0.20 * arc
        + 0.15 * voice
        + 0.10 * cadence
        + 0.10 * bass_ind
        + 0.05 * counterpoint
        + 0.05 * tempo_smooth
        + 0.05 * dynamic_shape
        + 0.05 * pedal_clarity
        + 0.10 * exposure
        - playability
        - (0.10 * anti_repetition + 0.05 * grid_quant + 0.05 * flat_vel)
    )
    return {
        "motivic": motivic,
        "arc": arc,
        "voice": voice,
        "cadence": cadence,
        "bass": bass_ind,
        "counterpoint": counterpoint,
        "tempo": tempo_smooth,
        "dynamics": dynamic_shape,
        "pedal": pedal_clarity,
        "exposure": exposure,
        "anti_repetition": anti_repetition,
        "grid": grid_quant,
        "flat": flat_vel,
        "total": total,
    }


def _cadence_closure(
    score_notes: tuple[ScoreNote, ...] | None,
    form: tuple[tuple[str, int], ...] | None,
    beats_per_bar: int,
) -> float:
    if not score_notes or not form:
        return 0.0
    spans = phrase_spans(form, beats_per_bar)
    hits, total = 0, 0
    for _start, end, name in spans:
        last_bar = int((end - 1e-9) // beats_per_bar)
        degrees = {
            n.degree
            for n in score_notes
            if last_bar * beats_per_bar
            <= n.onset_beats
            < (last_bar + 1) * beats_per_bar
        }
        if degrees:
            total += 1
            if degrees == {_cadence_degree(name)}:
                hits += 1
    return hits / total if total else 0.0


def _bass_independence(
    notes: tuple[ScoreNote, ...] | tuple[NoteEvent, ...],
) -> float:
    """Bass avoids doubling the melody pitch-class."""
    by_bar: dict[int, list] = {}
    for n in notes:
        bar = int(n.onset_beats // 4)
        by_bar.setdefault(bar, []).append(n)
    if not by_bar:
        return 0.0
    independent = 0
    total = 0
    for bar_notes in by_bar.values():
        lows = [n for n in bar_notes if n.pitch < 60]
        highs = [n for n in bar_notes if n.pitch >= 60]
        if not lows or not highs:
            continue
        total += 1
        bass_pcs = {n.pitch % 12 for n in lows}
        melody_pcs = {n.pitch % 12 for n in highs}
        if bass_pcs.isdisjoint(melody_pcs):
            independent += 1
    return independent / total if total else 0.0


def _counterpoint_score(
    notes: tuple[ScoreNote, ...] | tuple[NoteEvent, ...],
) -> float:
    """No parallel fifths/octaves; non-chord tones resolve stepwise."""
    ordered = sorted(notes, key=lambda n: (n.onset_beats, n.pitch))
    if len(ordered) < 4:
        return 0.0
    # Parallel check on outer voices per onset.
    by_onset: dict[float, list[int]] = {}
    for n in ordered:
        by_onset.setdefault(round(n.onset_beats, 3), []).append(n.pitch)
    onsets = sorted(by_onset)
    parallels = 0
    checks = 0
    for first, second in itertools.pairwise(onsets):
        low_a, high_a = min(by_onset[first]), max(by_onset[first])
        low_b, high_b = min(by_onset[second]), max(by_onset[second])
        interval_a = (high_a - low_a) % 12
        interval_b = (high_b - low_b) % 12
        if interval_a in (0, 7) and interval_b in (0, 7):
            checks += 1
            # Parallel if both outer voices move in the same direction.
            move_low = low_b - low_a
            move_high = high_b - high_a
            if move_low != 0 and move_high != 0 and (move_low > 0) == (move_high > 0):
                parallels += 1
    if checks == 0:
        return 1.0
    return max(0.0, 1.0 - parallels / checks)


def _tempo_smoothness(tempo_map: TempoMap | None) -> float:
    if tempo_map is None or tempo_map.is_constant():
        return 0.5
    bpms = [bpm for _, bpm in tempo_map.points]
    diffs = [abs(b - a) for a, b in itertools.pairwise(bpms)]
    if not diffs:
        return 1.0
    mean_bpm = sum(bpms) / len(bpms)
    worst = max(diffs) / max(1e-6, mean_bpm)
    return max(0.0, 1.0 - worst * 5.0)


def _dynamic_shape(events: tuple[NoteEvent, ...]) -> float:
    if not events:
        return 0.0
    velocities = [e.velocity for e in events]
    span = max(velocities) - min(velocities)
    return min(1.0, span / 30.0)


def _pedal_clarity(
    pedal_points: tuple[PedalPoint, ...] | None,
    form: tuple[tuple[str, int], ...] | None,
    beats_per_bar: int,
) -> float:
    if not pedal_points or not form:
        return 0.0
    # Changes on bar lines (or half-beats in fast flutter) count as clear.
    aligned = 0
    for point in pedal_points:
        beat_pos = point.onset_beats % 1.0
        bar_pos = point.onset_beats % beats_per_bar
        if (
            min(bar_pos, beats_per_bar - bar_pos) < 0.01
            or min(beat_pos, 1.0 - beat_pos) < 0.01
        ):
            aligned += 1
    return aligned / len(pedal_points)


def _anti_repetition(events: tuple[NoteEvent, ...]) -> float:
    line = _melody_line(events)
    bigrams = _bigrams(line)
    return _loop_penalty(bigrams)


def _grid_quantization(events: tuple[NoteEvent, ...]) -> float:
    if not events:
        return 0.0
    quantized = sum(
        1
        for e in events
        if abs(e.onset_beats - round(e.onset_beats * 2.0) / 2.0) <= _ONSET_TOL_BEATS
    )
    return quantized / len(events)


def _flat_velocity(events: tuple[NoteEvent, ...]) -> float:
    if not events:
        return 0.0
    velocities = [e.velocity for e in events]
    if max(velocities) == min(velocities):
        return 1.0
    stdev = statistics.pstdev(velocities)
    return 1.0 if stdev < 2.0 else 0.0


def _max_pitch_per_onset(events: tuple[NoteEvent, ...]) -> list[int]:
    by_onset: dict[float, int] = {}
    for event in events:
        by_onset[event.onset_beats] = max(
            event.pitch, by_onset.get(event.onset_beats, 0)
        )
    return [by_onset[onset] for onset in sorted(by_onset)]


def _melody_line(events: tuple[NoteEvent, ...]) -> list[int]:
    """Melody estimate: sustained seed-register voices, max pitch per onset."""
    filtered = tuple(
        event for event in events if event.sustain and event.pitch >= _MELODY_MIN_PITCH
    )
    return _max_pitch_per_onset(filtered)


def _bigrams(line: list[int]) -> list[tuple[int, int]]:
    steps = [b - a for a, b in itertools.pairwise(line)]
    return list(itertools.pairwise(steps))


def _loop_penalty(piece_bigrams: list[tuple[int, int]]) -> float:
    """Penalize long exact runs of the same interval-bigram."""
    if len(piece_bigrams) < 4:
        return 0.0
    max_run, run = 1, 1
    for prev, cur in itertools.pairwise(piece_bigrams):
        run = run + 1 if cur == prev else 1
        max_run = max(max_run, run)
    if max_run < 4:
        return 0.0
    return min(0.9, 0.2 * (max_run - 3))


def _motivic_score(events: tuple[NoteEvent, ...], seed: SeedTheme) -> float:
    seed_bigrams = set(_bigrams([note.pitch for note in seed.notes]))
    piece_bigrams = _bigrams(_melody_line(events))
    if not piece_bigrams or not seed_bigrams:
        return 0.0
    piece_types = set(piece_bigrams)
    shared = piece_types & seed_bigrams
    if not shared:
        return 0.0
    precision = len(shared) / len(piece_types)
    recall = len(shared) / len(seed_bigrams)
    f1 = 2 * precision * recall / (precision + recall)
    count = len(piece_types)
    if count <= _MOTIVIC_MIN_TYPES:
        diversity = 0.0
    elif count >= _MOTIVIC_FULL_TYPES:
        diversity = 1.0
    else:
        diversity = (count - _MOTIVIC_MIN_TYPES) / (
            _MOTIVIC_FULL_TYPES - _MOTIVIC_MIN_TYPES
        )
    return f1 * diversity * (1.0 - _loop_penalty(piece_bigrams))


def _normalize_values(values: list[float]) -> list[float]:
    """Min-max to [0, 1]; flat input maps to the middle so it carries no shape."""
    low, high = min(values), max(values)
    if high <= low:
        return [0.5] * len(values)
    return [(value - low) / (high - low) for value in values]


def _arc_score(events: tuple[NoteEvent, ...], beats_per_bar: int) -> float:
    if not events:
        return 0.0
    span = max(event.onset_beats for event in events) + beats_per_bar
    windows = 8
    counts = [0] * windows
    pitch_sums = [0.0] * windows
    velocity_sums = [0.0] * windows
    for event in events:
        window = min(windows - 1, int(event.onset_beats / span * windows))
        counts[window] += 1
        pitch_sums[window] += event.pitch
        velocity_sums[window] += event.velocity
    total = sum(counts)
    mean_pitch = sum(pitch_sums) / total if total else 60.0
    mean_velocity = sum(velocity_sums) / total if total else 80.0
    pitch_means = [
        pitch_sums[w] / counts[w] if counts[w] else mean_pitch for w in range(windows)
    ]
    velocity_means = [
        velocity_sums[w] / counts[w] if counts[w] else mean_velocity
        for w in range(windows)
    ]

    density = _normalize_values([float(count) for count in counts])
    pitch = _normalize_values(pitch_means)
    velocity = _normalize_values(velocity_means)
    energy = [
        _ARC_DENSITY_WEIGHT * d + _ARC_PITCH_WEIGHT * p + _ARC_VELOCITY_WEIGHT * v
        for d, p, v in zip(density, pitch, velocity, strict=True)
    ]
    mean_energy = sum(energy) / windows
    mean_template = sum(_ARCH_TEMPLATE) / windows
    covariance = sum(
        (value - mean_energy) * (target - mean_template)
        for value, target in zip(energy, _ARCH_TEMPLATE, strict=True)
    )
    variance = sum((value - mean_energy) ** 2 for value in energy)
    template_variance = sum((target - mean_template) ** 2 for target in _ARCH_TEMPLATE)
    if variance <= 0.0 or template_variance <= 0.0:
        return 0.0
    correlation = covariance / math.sqrt(variance * template_variance)
    return max(0.0, correlation) * (max(energy) - min(energy))


def _voice_score(events: tuple[NoteEvent, ...]) -> float:
    """Band-pass on motion: drones and jumps score below stepwise song."""
    line = _melody_line(events)
    if len(line) < 2:
        return 0.0
    steps = [abs(b - a) for a, b in itertools.pairwise(line)]
    mean_step = sum(steps) / len(steps)
    if mean_step < 0.5:
        base = 0.5 * (mean_step / 0.5)
    elif mean_step < 2.0:
        base = 0.5 + 0.5 * (mean_step - 0.5) / 1.5
    elif mean_step < 4.0:
        base = 1.0 - 0.2 * (mean_step - 2.0) / 2.0
    elif mean_step < 6.0:
        base = 0.8 - 0.3 * (mean_step - 4.0) / 2.0
    else:
        base = max(0.0, 0.5 - 0.1 * (mean_step - 6.0))
    leaps = sum(1 for step in steps if step > 12)
    return max(0.0, base - leaps / len(steps))


def _group_onsets(
    events: tuple[NoteEvent, ...], tolerance: float
) -> list[list[NoteEvent]]:
    """Cluster events whose onsets fall within `tolerance` beats of the first."""
    ordered = sorted(events, key=lambda e: e.onset_beats)
    groups: list[list[NoteEvent]] = []
    for event in ordered:
        if groups and event.onset_beats - groups[-1][0].onset_beats <= tolerance:
            groups[-1].append(event)
        else:
            groups.append([event])
    return groups


def _exposure_score(events: tuple[NoteEvent, ...]) -> float:
    """Covered sotto-voce blend: covered above and below, small gap, no lead.

    Melody identity is the loudest sustained voice per onset cluster (not the
    max pitch), so a middle-register tune covered by softer notes above still
    reads as the tune. Close cover above (a third/sixth, not an octave
    doubling) counts; any note below counts. Velocity peaks at a small
    positive gap and timing peaks at no systematic lead.
    """
    if len(events) < 2:
        return 0.0
    clusters = _group_onsets(events, _EXPOSURE_WINDOW_BEATS)

    above_hits, below_hits, non_top = 0, 0, 0
    gaps: list[float] = []
    leads: list[float] = []
    scored = 0
    for cluster in clusters:
        if len(cluster) < 2:
            continue
        sustained = [e for e in cluster if e.sustain]
        if not sustained:
            continue
        top_velocity = max(e.velocity for e in sustained)
        candidates = [e for e in sustained if e.velocity == top_velocity]
        melody = min(candidates, key=lambda e: e.pitch)
        others = [e for e in cluster if e is not melody]
        if not others:
            continue
        scored += 1
        if any(0 < e.pitch - melody.pitch <= _EXPOSURE_CLOSE_ABOVE for e in others):
            above_hits += 1
        if any(e.pitch < melody.pitch for e in others):
            below_hits += 1
        if melody.pitch < max(e.pitch for e in cluster):
            non_top += 1
        mean_other = sum(e.velocity for e in others) / len(others)
        gaps.append(melody.velocity - mean_other)
        median_other = sorted(e.onset_beats for e in others)[len(others) // 2]
        leads.append(median_other - melody.onset_beats)
    if scored == 0:
        return 0.0
    cover_above = above_hits / scored
    cover_below = below_hits / scored
    non_top_share = non_top / scored
    mean_gap = sum(gaps) / len(gaps)
    if mean_gap <= 0.0:
        velocity_blend = 0.0
    elif mean_gap < _EXPOSURE_GAP_RAMP:
        velocity_blend = mean_gap / _EXPOSURE_GAP_RAMP
    elif mean_gap <= _EXPOSURE_GAP_FULL:
        velocity_blend = 1.0
    elif mean_gap < _EXPOSURE_GAP_NONE:
        velocity_blend = 1.0 - (mean_gap - _EXPOSURE_GAP_FULL) / (
            _EXPOSURE_GAP_NONE - _EXPOSURE_GAP_FULL
        )
    else:
        velocity_blend = 0.0
    mean_lead = sum(leads) / len(leads)
    timing_blend = max(0.0, 1.0 - abs(mean_lead) / _EXPOSURE_LEAD_TOL_BEATS)
    return (
        0.30 * cover_above
        + 0.20 * cover_below
        + 0.25 * velocity_blend
        + 0.15 * non_top_share
        + 0.10 * timing_blend
    )


def _playability_penalty(
    events: tuple[NoteEvent, ...],
    score_notes: tuple[ScoreNote, ...] | None = None,
) -> float:
    out_of_range = sum(
        1 for event in events if event.pitch < _PIANO_LO or event.pitch > _PIANO_HI
    )

    # Per-hand proxy: voice from the score when available, else register split.
    # Score notes are grouped by pitch so each event scans only same-pitch
    # candidates; first match in score order wins, as in a linear scan.
    by_pitch: dict[int, list[ScoreNote]] = {}
    if score_notes is not None:
        for score in score_notes:
            by_pitch.setdefault(score.pitch, []).append(score)

    def hand_for(event: NoteEvent) -> str:
        for score in by_pitch.get(event.pitch, ()):
            if abs(score.onset_beats - event.onset_beats) < 0.06:
                return score.voice
        return "RH" if event.pitch >= 60 else "LH"

    # Group onsets within tolerance so exact stacks count as one onset while
    # rolled notes stay separate.
    onset_groups = _group_onsets(events, _ONSET_TOL_BEATS)
    unplayable = 0
    for onset_group in onset_groups:
        for hand in ("RH", "LH"):
            hand_notes = [e for e in onset_group if hand_for(e) == hand]
            if len(hand_notes) > 5:
                unplayable += 1
            if hand_notes:
                span = max(e.pitch for e in hand_notes) - min(
                    e.pitch for e in hand_notes
                )
                if span > 12 and len(hand_notes) > 1:
                    unplayable += 1
        rh = [e for e in onset_group if hand_for(e) == "RH"]
        lh = [e for e in onset_group if hand_for(e) == "LH"]
        if rh and lh:
            rh_span = max(e.pitch for e in rh) - min(e.pitch for e in rh)
            if rh_span >= 12 and len(lh) >= 3:
                unplayable += 1
    return 0.05 * out_of_range + 0.10 * unplayable
