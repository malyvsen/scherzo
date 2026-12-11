"""Process-first composition engine.

A Chopin-like piece is grown from a seed theme by simulated compositional
decisions — recall, doodle, contrast, develop, return — instead of a fixed
form template. Distant choices correlate through a jointly sampled latent
vector (flat-side keys arrive with soft dynamics), and a greedy hill-climb
over params plus render seed keeps the best of its scored proposals.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import mido
import numpy as np

from scherzo.seed import SeedTheme

logger = logging.getLogger(__name__)

_PIANO_LO, _PIANO_HI = 21, 108

_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
_MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)
_TONIC_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
_FIFTHS = (10, 3, 8, 1, 5, 0, 7, 2, 6, 11, 4, 9)  # flat side first

_MAJOR_PROGRESSIONS = ((0, 4, 5, 3), (0, 5, 3, 4), (5, 3, 0, 4))
_MINOR_PROGRESSIONS = ((0, 5, 2, 6), (0, 3, 5, 4), (0, 6, 2, 4))
_FORM_LEVELS = (0, 8, 16)
_TEXTURES = ("alberti", "flowing", "chordal")

_ARCH_TEMPLATE = (0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.6, 0.3)
_ARC_DENSITY_WEIGHT = 0.375
_ARC_PITCH_WEIGHT = 0.375
_ARC_VELOCITY_WEIGHT = 0.25

_MOTIVIC_MIN_TYPES = 4
_MOTIVIC_FULL_TYPES = 8

_MELODY_MIN_PITCH = 54  # sustained seed-register voices

PARAM_MOVE_PROBABILITY = 0.8  # param-move vs realization-move per proposal


@dataclass(frozen=True)
class NoteEvent:
    pitch: int  # MIDI 21-108
    onset_beats: float
    duration_beats: float
    velocity: int  # 1-127
    sustain: bool = False
    una_corda: bool = False


Voice = Literal["RH", "LH"]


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


@dataclass(frozen=True)
class GlobalLatent:
    """Jointly sampled character: distant decisions correlate through these."""

    key_side: float  # negative = sharp side, positive = flat side
    tempo_drive: float
    storm: float  # contrast/outburst appetite
    tenderness: float  # lyricism; correlates with flat keys and soft dynamics


@dataclass(frozen=True)
class RealizedParams:
    tonic: int
    mode: str  # "major" | "minor"
    tempo_bpm: float
    contrast_bars: int
    return_bars: int
    develop_bars: int
    base_velocity: int
    texture: str  # "alberti" | "flowing" | "chordal"
    ornament_density: float
    progression_idx: int


@dataclass(frozen=True)
class Piece:
    events: tuple[NoteEvent, ...]
    tempo_bpm: float
    tonic: int
    mode: str
    form: tuple[tuple[str, int], ...]  # (section name, bars)
    latents: GlobalLatent
    score: float
    beats_per_bar: int  # theme meter: 3 for triple carols, else 4
    score_notes: tuple[ScoreNote, ...] = ()
    tempo_map: TempoMap | None = None
    pedal_points: tuple[PedalPoint, ...] = ()

    def effective_tempo_map(self) -> TempoMap:
        if self.tempo_map is not None:
            return self.tempo_map
        return TempoMap.constant(self.tempo_bpm)

    def performance(self) -> Performance:
        return Performance(
            score_notes=self.score_notes,
            events=self.events,
            tempo_map=self.effective_tempo_map(),
            pedal_points=self.pedal_points,
        )


def compose(
    seed_theme: SeedTheme,
    *,
    seed: int,
    bars: int | None = None,
    proposals: int = 4,
    rounds: int = 30,
) -> Piece:
    """Grow a piece from a seed theme; identical seeds give identical pieces.

    Composer then pianist under one seed: each candidate renders a voiced
    score from its ``render_seed`` stream, then the pianist shapes that fixed
    score (tempo map, offsets, pedal) from a fork drawn at the end of the same
    stream — successive draws, never a second user seed. True hill-climb over
    an internal genome of ``(params, render_seed)``: every proposal jitters
    the current best, and winners become the next base. The outer RNG drives
    move choice only; each candidate renders from its own
    ``np.random.default_rng(render_seed)`` stream. Param-moves (~4:1) keep the
    render seed to isolate the param change (common random numbers) while
    realization-moves keep params and draw a fresh render seed.
    """
    rng = np.random.default_rng(seed)
    latents = sample_latents(rng)
    best_params = realize(latents, rng, bars)
    best_render_seed = int(rng.integers(0, 2**63))
    best = render_piece(
        seed_theme, best_params, latents, np.random.default_rng(best_render_seed)
    )
    for _round in range(rounds):
        for _proposal in range(proposals):
            if _is_param_move(rng):
                candidate_params = jitter(best_params, rng)
                candidate_seed = best_render_seed
            else:
                candidate_params = best_params
                candidate_seed = int(rng.integers(0, 2**63))
            candidate = render_piece(
                seed_theme,
                candidate_params,
                latents,
                np.random.default_rng(candidate_seed),
            )
            if candidate.score > best.score:
                best = candidate
                best_params = candidate_params
                best_render_seed = candidate_seed
    logger.debug(
        "composed seed=%d %s %s %d bars score=%.3f",
        seed,
        tonic_name(best.tonic),
        best.mode,
        sum(length for _, length in best.form),
        best.score,
    )
    return best


def write_midi(piece: Piece, path: str | Path) -> None:
    """Export a piece to Type-1 MIDI; identical pieces give identical bytes."""
    out = Path(path)
    ticks = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=ticks)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    tempo_map = piece.effective_tempo_map()
    points = tempo_map.points if tempo_map.points else ((0.0, piece.tempo_bpm),)
    first_beat, first_bpm = points[0]
    meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(first_bpm), time=0))
    meta.append(
        mido.MetaMessage(
            "time_signature", numerator=piece.beats_per_bar, denominator=4, time=0
        )
    )
    meta.append(mido.MetaMessage("key_signature", key=tonic_name(piece.tonic), time=0))
    last_meta_tick = round(first_beat * ticks)
    for beat, bpm in points[1:]:
        tick = round(beat * ticks)
        meta.append(
            mido.MetaMessage(
                "set_tempo", tempo=mido.bpm2tempo(bpm), time=tick - last_meta_tick
            )
        )
        last_meta_tick = tick
    piano = mido.MidiTrack()
    mid.tracks.append(piano)
    piano.append(mido.Message("program_change", program=0, time=0))

    ordered = sorted(piece.events, key=lambda e: (e.onset_beats, e.pitch))
    stream: list[tuple[int, int, mido.Message]] = []
    sustain_on, una_on = False, False
    if piece.pedal_points:
        for point in sorted(piece.pedal_points, key=lambda p: p.onset_beats):
            stream.append(
                (
                    round(point.onset_beats * ticks),
                    1,
                    mido.Message("control_change", control=64, value=point.value),
                )
            )
        sustain_on = False
    for event in ordered:
        start = round(event.onset_beats * ticks)
        end = start + max(1, round(event.duration_beats * ticks))
        if not piece.pedal_points and event.sustain != sustain_on:
            stream.append(
                (
                    start,
                    1,
                    mido.Message(
                        "control_change", control=64, value=127 if event.sustain else 0
                    ),
                )
            )
            sustain_on = event.sustain
        if event.una_corda != una_on:
            stream.append(
                (
                    start,
                    1,
                    mido.Message(
                        "control_change",
                        control=67,
                        value=127 if event.una_corda else 0,
                    ),
                )
            )
            una_on = event.una_corda
        stream.append(
            (
                start,
                2,
                mido.Message("note_on", note=event.pitch, velocity=event.velocity),
            )
        )
        stream.append((end, 0, mido.Message("note_off", note=event.pitch, velocity=0)))
    if sustain_on:
        stream.append(
            (
                round(duration_beats(piece) * ticks),
                1,
                mido.Message("control_change", control=64, value=0),
            )
        )
    if una_on:
        stream.append(
            (
                round(duration_beats(piece) * ticks),
                1,
                mido.Message("control_change", control=67, value=0),
            )
        )
    last_tick = 0
    for tick, _, msg in sorted(stream, key=lambda item: (item[0], item[1])):
        msg.time = tick - last_tick
        last_tick = tick
        piano.append(msg)
    mid.save(out)


def duration_beats(piece: Piece) -> float:
    return max(
        (event.onset_beats + event.duration_beats for event in piece.events),
        default=0.0,
    )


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

    Pianist (tempo, dynamics, pedal) plus anti-MIDI (repetition, grid, flat)
    and per-hand playability. Extra info defaults to neutral for fixtures.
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
    spans: list[tuple[float, float, str]] = []
    cursor = 0.0
    for name, bars in form:
        spans.append((cursor, cursor + bars * beats_per_bar, name))
        cursor += bars * beats_per_bar
    hits, total = 0, 0
    for start, end, name in spans:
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
        if abs(e.onset_beats * 2.0 - round(e.onset_beats * 2.0)) < 1e-9
    )
    return quantized / len(events)


def _flat_velocity(events: tuple[NoteEvent, ...]) -> float:
    if not events:
        return 0.0
    velocities = [e.velocity for e in events]
    if max(velocities) == min(velocities):
        return 1.0
    import statistics

    stdev = statistics.pstdev(velocities)
    return 1.0 if stdev < 2.0 else 0.0


def sample_latents(rng: np.random.Generator) -> GlobalLatent:
    """Joint draw: flat-side keys arrive with soft dynamics, storm fights tenderness."""
    covariance = np.array(
        [
            [1.0, 0.0, 0.0, 0.4],
            [0.0, 1.0, 0.3, 0.0],
            [0.0, 0.3, 1.0, -0.5],
            [0.4, 0.0, -0.5, 1.0],
        ]
    )
    key_side, tempo_drive, storm, tenderness = rng.multivariate_normal(
        np.zeros(4), covariance
    )
    return GlobalLatent(
        key_side=float(key_side),
        tempo_drive=float(tempo_drive),
        storm=float(storm),
        tenderness=float(tenderness),
    )


def realize(
    latents: GlobalLatent, rng: np.random.Generator, bars: int | None
) -> RealizedParams:
    """Turn character into a concrete plan; section presence is appetite-driven."""
    tonic = _FIFTHS[min(11, max(0, int(len(_FIFTHS) // 2 + latents.key_side * 2.2)))]
    minor_probability = 1.0 / (1.0 + math.exp(-latents.storm))
    mode = "minor" if rng.random() < minor_probability else "major"
    tempo_bpm = float(
        min(168.0, max(60.0, 96.0 + 18.0 * latents.tempo_drive + 10.0 * latents.storm))
    )
    contrast_bars = 16 if latents.storm > 0.8 else (8 if latents.storm > -0.2 else 0)
    appetite = 1.0 / (1.0 + math.exp(-(latents.tenderness - 0.3 * latents.storm)))
    return_bars = 16 if appetite > 0.6 else (8 if appetite > 0.3 else 0)
    others = 8 + 4 + contrast_bars + return_bars
    if bars is None:
        develop_bars = int(rng.choice((8, 16)))
    else:
        develop_bars = max(4, bars - others)
    base_velocity = int(
        min(110, max(40, 78.0 - 12.0 * latents.tenderness + 8.0 * latents.storm))
    )
    texture_weights = np.array(
        [1.0, 1.0 + max(0.0, latents.tenderness), 1.0 + max(0.0, latents.storm)]
    )
    texture = str(
        rng.choice(
            ["alberti", "flowing", "chordal"], p=texture_weights / texture_weights.sum()
        )
    )
    ornament_density = float(min(0.6, max(0.0, 0.15 + 0.2 * latents.storm)))
    return RealizedParams(
        tonic=tonic,
        mode=mode,
        tempo_bpm=tempo_bpm,
        contrast_bars=contrast_bars,
        return_bars=return_bars,
        develop_bars=develop_bars,
        base_velocity=base_velocity,
        texture=texture,
        ornament_density=ornament_density,
        progression_idx=int(rng.integers(0, 3)),
    )


def _is_param_move(rng: np.random.Generator) -> bool:
    """Param-move vs realization-move choice for one proposal."""
    return bool(rng.random() < PARAM_MOVE_PROBABILITY)


def jitter(params: RealizedParams, rng: np.random.Generator) -> RealizedParams:
    """Small local revision: continuous tweaks plus at most one discrete step.

    Continuous fields (tempo, velocity, ornament) always move within the prior
    bounds. Discrete fields (texture, tonic, mode, form lengths, progression)
    move exclusively: a single roll picks at most one, so most proposals differ
    from their parent in one controlled way under a shared render seed.
    """
    moved = replace(
        params,
        tempo_bpm=params.tempo_bpm * float(rng.uniform(0.985, 1.015)),
        base_velocity=int(
            min(110, max(40, params.base_velocity + int(rng.integers(-5, 6))))
        ),
        ornament_density=float(
            min(
                0.6,
                max(0.0, params.ornament_density + float(rng.uniform(-0.05, 0.05))),
            )
        ),
    )

    roll = float(rng.random())
    if roll < 0.25:
        return replace(moved, texture=str(rng.choice(_TEXTURES)))
    if roll < 0.32:
        return replace(moved, tonic=_step_fifths(params.tonic, rng))
    if roll < 0.35:
        return replace(moved, mode="minor" if params.mode == "major" else "major")
    if roll < 0.40:
        return replace(moved, contrast_bars=_step_form_level(params.contrast_bars, rng))
    if roll < 0.45:
        return replace(moved, return_bars=_step_form_level(params.return_bars, rng))
    if roll < 0.50:
        return replace(moved, develop_bars=_step_develop_bars(params.develop_bars, rng))
    if roll < 0.55:
        choices = [
            i for i in range(len(_MAJOR_PROGRESSIONS)) if i != params.progression_idx
        ]
        return replace(moved, progression_idx=int(rng.choice(choices)))
    return moved


def _step_fifths(current: int, rng: np.random.Generator) -> int:
    """One fifth-step along the flat-side-first table, bouncing off the ends."""
    idx = _FIFTHS.index(current)
    if idx <= 0:
        return _FIFTHS[1]
    if idx >= len(_FIFTHS) - 1:
        return _FIFTHS[len(_FIFTHS) - 2]
    return _FIFTHS[idx + (1 if rng.random() < 0.5 else -1)]


def _step_develop_bars(current: int, rng: np.random.Generator) -> int:
    """One ±4 step within [4, 64], bouncing off the ends."""
    if current <= 4:
        return current + 4
    if current >= 64:
        return current - 4
    return current + (4 if rng.random() < 0.5 else -4)


def _step_form_level(current: int, rng: np.random.Generator) -> int:
    """Single step within the allowed {0, 8, 16} form levels."""
    if current <= _FORM_LEVELS[0]:
        return _FORM_LEVELS[1]
    if current >= _FORM_LEVELS[-1]:
        return _FORM_LEVELS[1]
    return _FORM_LEVELS[0] if rng.random() < 0.5 else _FORM_LEVELS[2]


def render_piece(
    seed_theme: SeedTheme,
    params: RealizedParams,
    latents: GlobalLatent,
    rng: np.random.Generator,
) -> Piece:
    """Realize every section in order; return appetite is a reprise, not a template.

    The full verse sounds only where the tune is stated — recall (opening) and
    return (reprise) — each sized from the theme's own end rounded up to whole
    bars of the theme's meter. Doodle/develop work from the two-bar head motive.
    Bar counts from ``realize`` are read in theme-meter bars.
    """
    scale = _MINOR_SCALE if params.mode == "minor" else _MAJOR_SCALE
    beats = seed_theme.beats_per_bar
    statement_bars = _statement_bars(seed_theme)
    recall_bars = 2 * statement_bars
    return_span = _return_span(params.return_bars, statement_bars)
    melody = _transpose_seed(seed_theme, params.tonic, scale)
    events: list[NoteEvent] = []
    form: list[tuple[str, int]] = []
    bar = 0
    bass_prev: int | None = None

    def last_bass(section: list[NoteEvent], length: int) -> int | None:
        if length <= 0:
            return bass_prev
        last_start = (length - 1) * beats
        candidates = [
            e.pitch
            for e in section
            if last_start <= e.onset_beats < last_start + 0.5 and e.pitch < 60
        ]
        if candidates:
            return min(candidates)
        lows = [e.pitch for e in section if e.pitch < 60]
        return min(lows) if lows else bass_prev

    def place(section: list[NoteEvent], name: str, length: int) -> None:
        nonlocal bar, bass_prev
        events.extend(
            replace(event, onset_beats=event.onset_beats + bar * beats)
            for event in section
        )
        form.append((name, length))
        bar += length
        bass_prev = last_bass(section, length) or bass_prev

    pool = _MINOR_PROGRESSIONS if params.mode == "minor" else _MAJOR_PROGRESSIONS
    progression = tuple(pool[params.progression_idx % len(pool)])
    place(
        _render_intro(params, progression, beats, rng, 2, bass_prev),
        "intro",
        2,
    )
    place(
        _render_recall(melody, params, scale, progression, rng, beats, bass_prev),
        "recall",
        recall_bars,
    )
    place(
        _render_doodle(melody, params, scale, progression, rng, beats, bass_prev),
        "doodle",
        4,
    )
    if params.contrast_bars:
        place(
            _render_bridge(params, progression, beats, rng, 1, bass_prev),
            "bridge",
            1,
        )
        place(
            _render_contrast(params, progression, rng, beats, bass_prev),
            "contrast",
            params.contrast_bars,
        )
        place(
            _render_bridge(params, progression, beats, rng, 1, bass_prev),
            "bridge",
            1,
        )
    place(
        _render_develop(melody, params, scale, progression, rng, beats, bass_prev),
        "develop",
        params.develop_bars,
    )
    if params.return_bars:
        place(
            _render_return(
                melody, params, scale, progression, rng, beats, return_span, bass_prev
            ),
            "return",
            return_span,
        )
    else:
        place(_render_coda(params, progression, beats, bass_prev), "coda", 2)
    form_tuple = tuple(form)
    score_notes = _score_notes_from_events(
        tuple(events), form_tuple, beats, progression
    )
    # Pianist fork: successive draw from the same single-seed stream, taken
    # after the score so the score stays fixed. Timing lives in the tempo
    # map plus small beat offsets so MIDI and audio agree; dynamics voice
    # the fixed score hierarchically; pedal follows harmony, not sections.
    from scherzo.perform import (
        apply_dynamics_and_articulation,
        apply_timing,
        build_pedal_points,
    )

    pianist_seed = int(rng.integers(0, 2**63))
    pianist_rng = np.random.default_rng(pianist_seed)
    timed_events, tempo_map = apply_timing(
        tuple(events), form_tuple, beats, params.tempo_bpm, pianist_rng
    )
    performed = apply_dynamics_and_articulation(
        timed_events, form_tuple, beats, params.base_velocity, pianist_rng
    )
    pedal_points = build_pedal_points(score_notes, form_tuple, beats, pianist_rng)
    score = score_breakdown(
        performed,
        seed_theme,
        score_notes,
        tempo_map,
        pedal_points,
        form_tuple,
        beats,
    )["total"]
    return Piece(
        events=performed,
        tempo_bpm=params.tempo_bpm,
        tonic=params.tonic,
        mode=params.mode,
        form=form_tuple,
        latents=latents,
        score=score,
        beats_per_bar=beats,
        score_notes=score_notes,
        tempo_map=tempo_map,
        pedal_points=pedal_points,
    )


def _split_render_streams(
    rng: np.random.Generator,
) -> tuple[np.random.Generator, np.random.Generator]:
    """Split one render stream into composer then pianist sub-streams."""
    composer_seed = int(rng.integers(0, 2**63))
    pianist_seed = int(rng.integers(0, 2**63))
    return (np.random.default_rng(composer_seed), np.random.default_rng(pianist_seed))


def _voice_for_pitch(pitch: int) -> Voice:
    return "RH" if pitch >= 60 else "LH"


def _phrase_for_onset(
    onset_beats: float, form: tuple[tuple[str, int], ...], beats_per_bar: int
) -> str:
    cursor = 0.0
    for name, bars in form:
        end = cursor + bars * beats_per_bar
        if onset_beats < end:
            return name
        cursor = end
    return form[-1][0] if form else ""


def _score_notes_from_events(
    events: tuple[NoteEvent, ...],
    form: tuple[tuple[str, int], ...],
    beats_per_bar: int,
    progression: tuple[int, ...],
) -> tuple[ScoreNote, ...]:
    """Voice the flat event list: hand by register, phrase by form, cadence-aware."""
    notes: list[ScoreNote] = []
    # Phrase spans for cadence detection (last bar of each phrase).
    spans: list[tuple[float, float, str]] = []
    cursor = 0.0
    for name, bars in form:
        spans.append((cursor, cursor + bars * beats_per_bar, name))
        cursor += bars * beats_per_bar
    for event in events:
        phrase = _phrase_for_onset(event.onset_beats, form, beats_per_bar)
        bar = int(event.onset_beats // beats_per_bar)
        is_last_bar = any(
            start <= event.onset_beats < end
            and int((end - 1e-9) // beats_per_bar) == bar
            for start, end, _ in spans
        )
        if is_last_bar:
            degree = _cadence_degree(phrase)
        else:
            degree = progression[(bar // 2) % len(progression)] if progression else 0
        notes.append(
            ScoreNote(
                pitch=event.pitch,
                onset_beats=event.onset_beats,
                duration_beats=event.duration_beats,
                velocity=event.velocity,
                voice=_voice_for_pitch(event.pitch),
                phrase=phrase,
                degree=degree,
                sustain=event.sustain,
                una_corda=event.una_corda,
            )
        )
    return tuple(notes)


def _statement_bars(seed_theme: SeedTheme) -> int:
    """Whole bars one verse statement needs: theme end rounded up to the meter."""
    end = max(
        (note.onset_beats + note.duration_beats for note in seed_theme.notes),
        default=0.0,
    )
    return _bars_needed(end, seed_theme.beats_per_bar)


def _melody_span(melody: list[NoteEvent], beats_per_bar: int) -> float:
    """Beats one transposed statement fills: verse end rounded up to whole bars."""
    end = max((note.onset_beats + note.duration_beats for note in melody), default=0.0)
    return _bars_needed(end, beats_per_bar) * beats_per_bar


def _bars_needed(end_beats: float, beats_per_bar: int) -> int:
    """Whole bars needed to hold `end_beats` beats without truncation."""
    return max(1, math.ceil(end_beats / beats_per_bar))


def _head_fragment(melody: list[NoteEvent], beats_per_bar: int) -> list[NoteEvent]:
    """The doodle/develop motive: only the first two bars, never the whole verse."""
    return [note for note in melody if note.onset_beats < 2 * beats_per_bar]


def _extract_motto(melody: list[NoteEvent], beats_per_bar: int) -> list[NoteEvent]:
    """Short 2-5-note motto (rhythmic + intervallic shape) from the head."""
    head = _head_fragment(melody, beats_per_bar)
    source = head if len(head) >= 2 else melody[:5]
    motto = source[:4]
    if len(motto) < 2:
        motto = (source + source)[:2]
    base = motto[0].onset_beats
    return [replace(note, onset_beats=note.onset_beats - base) for note in motto[:5]]


def _pitch_to_degree(pitch: int, tonic: int, scale: tuple[int, ...]) -> int:
    """Nearest scale degree of a pitch relative to the tonic."""
    best, best_distance = 0, None
    for degree in range(-14, 35):
        candidate = tonic + scale[degree % 7] + 12 * (degree // 7)
        distance = abs(pitch - candidate)
        if best_distance is None or distance < best_distance:
            best, best_distance = degree, distance
            if distance == 0:
                break
    return best


def _degree_to_pitch(degree: int, tonic: int, scale: tuple[int, ...]) -> int:
    return tonic + scale[degree % 7] + 12 * (degree // 7)


def _diatonic_transpose(
    pitch: int, steps: int, tonic: int, scale: tuple[int, ...]
) -> int:
    return _degree_to_pitch(_pitch_to_degree(pitch, tonic, scale) + steps, tonic, scale)


def _diatonic_neighbor(
    pitch: int, tonic: int, scale: tuple[int, ...], direction: int = 1
) -> int:
    step = 1 if direction >= 0 else -1
    return _diatonic_transpose(pitch, step, tonic, scale)


def _transpose_motto(
    motto: list[NoteEvent], steps: int, tonic: int, scale: tuple[int, ...]
) -> list[NoteEvent]:
    return [
        replace(note, pitch=_diatonic_transpose(note.pitch, steps, tonic, scale))
        for note in motto
    ]


def _invert_motto(
    motto: list[NoteEvent], tonic: int, scale: tuple[int, ...]
) -> list[NoteEvent]:
    """Diatonic inversion around the first note's degree."""
    if not motto:
        return []
    first_degree = _pitch_to_degree(motto[0].pitch, tonic, scale)
    inverted: list[NoteEvent] = []
    for note in motto:
        degree = _pitch_to_degree(note.pitch, tonic, scale)
        mirrored = 2 * first_degree - degree
        inverted.append(replace(note, pitch=_degree_to_pitch(mirrored, tonic, scale)))
    return inverted


def _retrograde_motto(motto: list[NoteEvent]) -> list[NoteEvent]:
    """Pitch retrograde: reversed pitch order over the original rhythm."""
    pitches = [note.pitch for note in reversed(motto)]
    return [
        replace(note, pitch=pitch) for note, pitch in zip(motto, pitches, strict=True)
    ]


def _fragment_motto(motto: list[NoteEvent], length: int) -> list[NoteEvent]:
    return list(motto[: max(1, length)])


def _recombine_motto(fragments: list[list[NoteEvent]]) -> list[NoteEvent]:
    """Concatenate fragments end to end (fragmentation/recombination)."""
    combined: list[NoteEvent] = []
    cursor = 0.0
    for fragment in fragments:
        for note in fragment:
            combined.append(replace(note, onset_beats=note.onset_beats + cursor))
        if fragment:
            span = max(note.onset_beats + note.duration_beats for note in fragment)
            cursor += span
    return combined


def _augment_motto(motto: list[NoteEvent], factor: float) -> list[NoteEvent]:
    return [
        replace(
            note,
            onset_beats=note.onset_beats * factor,
            duration_beats=max(0.1, note.duration_beats * factor),
        )
        for note in motto
    ]


def _diatonic_ornament(
    host: NoteEvent, tonic: int, scale: tuple[int, ...], rng: np.random.Generator
) -> list[NoteEvent]:
    """Neighbor/mordent/trill stealing 0.25 beats from the host; stays in-key."""
    if host.duration_beats < 0.35:
        return [host]
    steal = 0.25
    host_short = replace(host, duration_beats=host.duration_beats - steal)
    start = host.onset_beats + host.duration_beats - steal
    direction = 1 if rng.random() < 0.5 else -1
    neighbor = _diatonic_neighbor(host.pitch, tonic, scale, direction)
    choice = rng.random()
    if choice < 0.4:
        return [
            host_short,
            NoteEvent(
                pitch=neighbor,
                onset_beats=start,
                duration_beats=steal,
                velocity=max(20, host.velocity - 10),
                sustain=host.sustain,
                una_corda=host.una_corda,
            ),
        ]
    if choice < 0.7:
        half = steal / 2.0
        return [
            host_short,
            NoteEvent(
                pitch=neighbor,
                onset_beats=start,
                duration_beats=half,
                velocity=max(20, host.velocity - 10),
                sustain=host.sustain,
                una_corda=host.una_corda,
            ),
            NoteEvent(
                pitch=host.pitch,
                onset_beats=start + half,
                duration_beats=half,
                velocity=max(20, host.velocity - 12),
                sustain=host.sustain,
                una_corda=host.una_corda,
            ),
        ]
    third = steal / 3.0
    return [
        host_short,
        NoteEvent(
            pitch=neighbor,
            onset_beats=start,
            duration_beats=third,
            velocity=max(20, host.velocity - 10),
            sustain=host.sustain,
            una_corda=host.una_corda,
        ),
        NoteEvent(
            pitch=host.pitch,
            onset_beats=start + third,
            duration_beats=third,
            velocity=max(20, host.velocity - 12),
            sustain=host.sustain,
            una_corda=host.una_corda,
        ),
        NoteEvent(
            pitch=neighbor,
            onset_beats=start + 2 * third,
            duration_beats=third,
            velocity=max(20, host.velocity - 14),
            sustain=host.sustain,
            una_corda=host.una_corda,
        ),
    ]


def _return_statements(return_bars: int) -> int:
    """How many verse statements the reprise appetite earns."""
    return max(1, return_bars // 8)


def _return_span(return_bars: int, statement_bars: int) -> int:
    """Reprise bars actually rendered: wide enough to state the verse uncut."""
    return max(return_bars, _return_statements(return_bars) * statement_bars)


def tonic_name(tonic: int) -> str:
    """Pitch-class name of a tonic (0-11), flat-spelled like the key signatures we write."""
    return _TONIC_NAMES[tonic % 12]


def _seed_degree(pitch: int) -> int:
    """Absolute diatonic degree of a pitch heard in C major (C4 is degree 0)."""
    octave, pitch_class = divmod(pitch - 60, 12)
    degree = min(
        range(7),
        key=lambda d: min(
            (pitch_class - _MAJOR_SCALE[d]) % 12, (_MAJOR_SCALE[d] - pitch_class) % 12
        ),
    )
    return octave * 7 + int(degree)


def _transpose_seed(
    seed_theme: SeedTheme, tonic: int, scale: tuple[int, ...]
) -> list[NoteEvent]:
    """Recall: restate the seed contour on the piece's scale degrees."""
    base = 60 + ((tonic + 6) % 12) - 6
    transposed = []
    for note in seed_theme.notes:
        degree = _seed_degree(note.pitch)
        pitch = base + scale[degree % 7] + 12 * (degree // 7)
        transposed.append(
            NoteEvent(
                pitch=pitch,
                onset_beats=note.onset_beats,
                duration_beats=note.duration_beats,
                velocity=72,
            )
        )
    return transposed


def _chord_tones(
    tonic: int, scale: tuple[int, ...], degree: int
) -> tuple[int, int, int]:
    root = tonic + scale[degree % 7] + 12 * (degree // 7)
    third = tonic + scale[(degree + 2) % 7] + 12 * ((degree + 2) // 7)
    fifth = tonic + scale[(degree + 4) % 7] + 12 * ((degree + 4) // 7)
    return root, third, fifth


def _fit_progression_bar(
    melody: list[NoteEvent],
    start: float,
    length: float,
    tonic: int,
    scale: tuple[int, ...],
    progression: tuple[int, ...],
) -> int:
    """Pick the progression chord sharing the most pitch classes with the melody."""
    window = [
        note.pitch % 12 for note in melody if start <= note.onset_beats < start + length
    ]
    if not window:
        return progression[0]
    best, best_overlap = progression[0], -1
    for degree in progression:
        tones = _chord_tones(tonic, scale, degree)
        overlap = len(set(window) & {tone % 12 for tone in tones})
        if overlap > best_overlap:
            best, best_overlap = degree, overlap
    return best


def _chord_voicing(
    tonic: int,
    scale: tuple[int, ...],
    degree: int,
    prev_bass: int | None = None,
) -> list[int]:
    root, third, fifth = _chord_tones(tonic, scale, degree)
    if prev_bass is None:
        low_root = 35 + (root - 35) % 12
        return [low_root, low_root + (third - root), low_root + (fifth - root)]
    pcs = [root % 12, third % 12, fifth % 12]
    candidates: list[int] = []
    for pc in pcs:
        # Nearest pitch with this pitch-class to the previous bass.
        base = pc
        octave = round((prev_bass - base) / 12.0)
        candidates.append(base + 12 * octave)
    # Keep the bass in a singable low register, then pick the nearest.
    in_range = [c for c in candidates if 33 <= c <= 57]
    pool = in_range or candidates
    bass = min(pool, key=lambda c: abs(c - prev_bass))
    while bass < 33:
        bass += 12
    while bass > 57:
        bass -= 12
    upper: list[int] = []
    for pc in pcs:
        pitch = bass + 1
        while pitch % 12 != pc % 12:
            pitch += 1
        upper.append(pitch)
    # Bass plus the two chord tones above it (deduplicated, ordered).
    voices = [bass] + sorted({p for p in upper if p != bass})
    while len(voices) < 3:
        voices.append(voices[-1] + 12)
    return voices[:3]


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
    return _CADENCE_DEGREES.get(section, 4)


def _phrase_arch(position: float) -> float:
    return math.sin(math.pi * min(1.0, max(0.0, position)))


def _melody_velocity(
    base: int, position: float, rng: np.random.Generator, lift: int = 0
) -> int:
    return int(
        min(120, max(20, base + lift + 8 * _phrase_arch(position) + rng.uniform(-5, 5)))
    )


def _render_left_hand(
    scale: tuple[int, ...],
    tonic: int,
    progression: tuple[int, ...],
    texture: str,
    bars: int,
    base_velocity: int,
    rng: np.random.Generator,
    *,
    melody: list[NoteEvent] | None = None,
    beats_per_bar: int,
    section: str = "",
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    events: list[NoteEvent] = []
    prev = bass_prev
    for bar in range(bars):
        if bar == bars - 1 and section:
            degree = _cadence_degree(section)
        elif melody is not None:
            degree = _fit_progression_bar(
                melody,
                bar * beats_per_bar,
                2 * beats_per_bar,
                tonic,
                scale,
                progression,
            )
        else:
            degree = progression[(bar // 2) % len(progression)]
        low, third, fifth = _chord_voicing(tonic, scale, degree, prev)
        prev = low
        vel = int(min(110, max(20, base_velocity - 12 + rng.uniform(-4, 4))))
        if texture == "alberti":
            pattern = itertools.islice(
                itertools.cycle([low, third, fifth, third]), beats_per_bar * 2
            )
            for eighth, pitch in enumerate(pattern):
                events.append(
                    NoteEvent(
                        pitch=pitch,
                        onset_beats=bar * beats_per_bar + eighth * 0.5,
                        duration_beats=0.45,
                        velocity=vel,
                        sustain=True,
                    )
                )
        elif texture == "flowing":
            pattern = itertools.islice(
                itertools.cycle([low, third, fifth, low + 12]), beats_per_bar * 2
            )
            for eighth, pitch in enumerate(pattern):
                events.append(
                    NoteEvent(
                        pitch=pitch,
                        onset_beats=bar * beats_per_bar + eighth * 0.5,
                        duration_beats=0.6,
                        velocity=vel,
                        sustain=True,
                    )
                )
        else:
            strums = (
                ((0.0, 1.8), (2.0, 0.9), (3.0, 0.9))
                if beats_per_bar == 4
                else ((0.0, 0.9), (1.0, 0.9), (2.0, 0.9))
            )
            for onset, duration in strums:
                for pitch in (low, third, fifth):
                    events.append(
                        NoteEvent(
                            pitch=pitch,
                            onset_beats=bar * beats_per_bar + onset,
                            duration_beats=duration,
                            velocity=vel,
                            sustain=True,
                        )
                    )
    return events


def _render_recall(
    melody: list[NoteEvent],
    params: RealizedParams,
    scale: tuple[int, ...],
    progression: tuple[int, ...],
    rng: np.random.Generator,
    beats_per_bar: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Recall: the seed melody twice, second statement re-registered with new LH.

    Melody pitches stay literal so the verse is recognizable; the second
    statement varies registration/figuration/LH (chordal then flowing),
    not just an octave lift.
    """
    statement = _melody_span(melody, beats_per_bar)
    bars = int(statement // beats_per_bar)
    first_refrain = melody
    second_refrain = [
        replace(note, onset_beats=note.onset_beats + statement) for note in melody
    ]
    first_lh = _render_left_hand(
        scale,
        params.tonic,
        progression,
        "chordal",
        bars,
        params.base_velocity,
        rng,
        melody=first_refrain,
        beats_per_bar=beats_per_bar,
        section="recall",
        bass_prev=bass_prev,
    )
    # Thread bass into the second statement's changed figuration.
    last_start = (bars - 1) * beats_per_bar
    last_basses = [
        e.pitch
        for e in first_lh
        if last_start <= e.onset_beats < last_start + 0.5 and e.pitch < 60
    ]
    mid_bass = min(last_basses) if last_basses else bass_prev
    second_lh = _render_left_hand(
        scale,
        params.tonic,
        progression,
        "flowing",
        bars,
        params.base_velocity,
        rng,
        melody=second_refrain,
        beats_per_bar=beats_per_bar,
        section="recall",
        bass_prev=mid_bass,
    )
    second_lh = [replace(e, onset_beats=e.onset_beats + statement) for e in second_lh]
    events = first_lh + second_lh
    for repeat in range(2):
        for i, note in enumerate(melody):
            position = (repeat * statement + note.onset_beats) / (2 * statement)
            lift = 5 if repeat == 1 else 0
            pitch = note.pitch + (
                12 if repeat == 1 and params.base_velocity < 66 else 0
            )
            host = replace(
                note,
                pitch=pitch,
                onset_beats=repeat * statement + note.onset_beats,
                velocity=_melody_velocity(params.base_velocity, position, rng, lift),
                sustain=True,
                una_corda=params.base_velocity < 60,
            )
            tail = repeat == 1 and i == len(melody) - 1
            if not tail and rng.random() < params.ornament_density:
                events.extend(_diatonic_ornament(host, params.tonic, scale, rng))
            else:
                events.append(host)
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


def _render_doodle(
    melody: list[NoteEvent],
    params: RealizedParams,
    scale: tuple[int, ...],
    progression: tuple[int, ...],
    rng: np.random.Generator,
    beats_per_bar: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Doodle: motto developed with inversion/retrograde and diatonic neighbors."""
    motto = _extract_motto(melody, beats_per_bar)
    events = _render_left_hand(
        scale,
        params.tonic,
        progression,
        "chordal",
        4,
        params.base_velocity - 6,
        rng,
        beats_per_bar=beats_per_bar,
        section="doodle",
        bass_prev=bass_prev,
    )
    steps = (0, 1) if params.mode == "major" else (0, 2)
    for seq, step in enumerate(steps):
        if seq == 0:
            transformed = _transpose_motto(motto, step, params.tonic, scale)
            time_scale = 1.0
        elif params.mode == "major":
            transformed = _augment_motto(
                _transpose_motto(
                    _invert_motto(motto, params.tonic, scale),
                    step,
                    params.tonic,
                    scale,
                ),
                0.5,
            )
            time_scale = 1.0
        else:
            transformed = _augment_motto(
                _transpose_motto(_retrograde_motto(motto), step, params.tonic, scale),
                0.5,
            )
            time_scale = 1.0
        for note in transformed:
            onset = seq * 2 * beats_per_bar + note.onset_beats * time_scale
            varied = note.pitch
            if rng.random() < 0.2:
                varied = _diatonic_neighbor(varied, params.tonic, scale, 1)
            if rng.random() < 0.15:
                onset += 0.5
            events.append(
                NoteEvent(
                    pitch=varied,
                    onset_beats=onset,
                    duration_beats=note.duration_beats * 0.9,
                    velocity=_melody_velocity(
                        params.base_velocity, onset / (4 * beats_per_bar), rng
                    ),
                    sustain=False,
                    una_corda=params.base_velocity < 60,
                )
            )
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


def _render_contrast(
    params: RealizedParams,
    progression: tuple[int, ...],
    rng: np.random.Generator,
    beats_per_bar: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Contrast: stormy outburst conditioned against the seed — minor, low, dense."""
    tonic = (
        (params.tonic + 9) % 12 if params.mode == "major" else (params.tonic + 4) % 12
    )
    scale = _MINOR_SCALE
    events: list[NoteEvent] = []
    prev = bass_prev
    for bar in range(params.contrast_bars):
        if bar == params.contrast_bars - 1:
            degree = _cadence_degree("contrast")
        else:
            degree = progression[(bar // 2) % len(progression)]
        low, third, fifth = _chord_voicing(tonic, scale, degree, prev)
        prev = low
        for eighth in range(beats_per_bar * 2):
            pitch = low - 12 if eighth % 2 == 0 else low - 5
            events.append(
                NoteEvent(
                    pitch=pitch,
                    onset_beats=bar * beats_per_bar + eighth * 0.5,
                    duration_beats=0.4,
                    velocity=int(95 + rng.uniform(0, 15)),
                    sustain=True,
                )
            )
        if bar % 2 == 1:
            run_start = low + 24
            for sixteenth in range(8):
                events.append(
                    NoteEvent(
                        pitch=run_start + scale[sixteenth % 7] + 12 * (sixteenth // 7),
                        onset_beats=(bar + 1) * beats_per_bar - 2 + sixteenth * 0.25,
                        duration_beats=0.22,
                        velocity=int(100 + rng.uniform(0, 15)),
                        sustain=True,
                    )
                )
            for pitch in (low + 12, third + 12, fifth + 12):
                events.append(
                    NoteEvent(
                        pitch=pitch,
                        onset_beats=(bar + 1) * beats_per_bar - 0.01,
                        duration_beats=1.5,
                        velocity=115,
                        sustain=True,
                    )
                )
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


def _render_develop(
    melody: list[NoteEvent],
    params: RealizedParams,
    scale: tuple[int, ...],
    progression: tuple[int, ...],
    rng: np.random.Generator,
    beats_per_bar: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Develop: motto fragments sequenced with inversion, retrograde, and recombination."""
    # Tonicization: open on the pool chord, then pedal V (dominant area).
    develop_progression = (progression[0], 4, 4, 4)
    events = _render_left_hand(
        scale,
        params.tonic,
        develop_progression,
        "flowing",
        params.develop_bars,
        params.base_velocity,
        rng,
        beats_per_bar=beats_per_bar,
        section="develop",
        bass_prev=bass_prev,
    )
    motto = _extract_motto(melody, beats_per_bar)
    cursor = 0.0
    seq_step = 0
    slot = 0
    while cursor < params.develop_bars * beats_per_bar - beats_per_bar:
        if slot % 5 == 0:
            transformed = _transpose_motto(motto, seq_step, params.tonic, scale)
        elif slot % 5 == 1:
            transformed = _transpose_motto(
                _invert_motto(motto, params.tonic, scale),
                seq_step,
                params.tonic,
                scale,
            )
        elif slot % 5 == 2:
            transformed = _transpose_motto(
                _retrograde_motto(motto), seq_step, params.tonic, scale
            )
        elif slot % 5 == 3:
            head = _fragment_motto(motto, 2)
            tail = _transpose_motto(
                _fragment_motto(list(reversed(motto)), 2),
                1,
                params.tonic,
                scale,
            )
            transformed = _transpose_motto(
                _recombine_motto([head, tail]), seq_step, params.tonic, scale
            )
        else:
            transformed = _transpose_motto(
                _augment_motto(motto, 2.0 if slot % 2 == 0 else 0.5),
                seq_step,
                params.tonic,
                scale,
            )
        for note in transformed:
            onset = cursor + note.onset_beats
            if onset >= params.develop_bars * beats_per_bar:
                break
            host = NoteEvent(
                pitch=note.pitch,
                onset_beats=onset,
                duration_beats=note.duration_beats,
                velocity=_melody_velocity(params.base_velocity, onset / 64.0, rng, 3),
                sustain=True,
                una_corda=False,
            )
            if rng.random() < params.ornament_density + 0.15:
                events.extend(_diatonic_ornament(host, params.tonic, scale, rng))
            else:
                events.append(host)
        cursor += 2 * beats_per_bar
        seq_step += 1 if params.mode == "major" else 2
        slot += 1
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


def _render_return(
    melody: list[NoteEvent],
    params: RealizedParams,
    scale: tuple[int, ...],
    progression: tuple[int, ...],
    rng: np.random.Generator,
    beats_per_bar: int,
    span_bars: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Return as transformed reprise: head + developed middle + tail (cuts, no doubling)."""
    tender = params.base_velocity < 72
    statement = _melody_span(melody, beats_per_bar)
    span_beats = span_bars * beats_per_bar
    head = [n for n in melody if n.onset_beats < 2 * beats_per_bar]
    tail_span = 2 * beats_per_bar
    tail = [n for n in melody if n.onset_beats >= statement - tail_span - 1e-9]
    tail_offset = span_beats - tail_span
    middle_end = span_beats - tail_span
    middle_start = min(2 * beats_per_bar, middle_end)
    motto = _extract_motto(melody, beats_per_bar)
    middle: list[NoteEvent] = []
    cursor = float(middle_start)
    seq_step = 1
    slot = 0
    while cursor < middle_end - 1e-9:
        if slot % 3 == 0:
            transformed = _transpose_motto(motto, seq_step, params.tonic, scale)
        elif slot % 3 == 1:
            transformed = _transpose_motto(
                _invert_motto(motto, params.tonic, scale),
                seq_step,
                params.tonic,
                scale,
            )
        else:
            transformed = _transpose_motto(
                _retrograde_motto(motto), seq_step, params.tonic, scale
            )
        for note in transformed:
            onset = cursor + note.onset_beats
            if onset >= middle_end:
                break
            middle.append(
                replace(
                    note,
                    onset_beats=onset,
                    velocity=_melody_velocity(params.base_velocity + 6, 0.5, rng),
                    sustain=True,
                    una_corda=tender and params.base_velocity < 60,
                )
            )
        cursor += 2 * beats_per_bar
        seq_step += 1
        slot += 1
    refrain_melody = (
        head
        + middle
        + [
            replace(
                n, onset_beats=n.onset_beats - (statement - tail_span) + tail_offset
            )
            for n in tail
        ]
    )
    events = _render_left_hand(
        scale,
        params.tonic,
        progression,
        "flowing",
        span_bars,
        params.base_velocity + 4,
        rng,
        melody=refrain_melody,
        beats_per_bar=beats_per_bar,
        section="return",
        bass_prev=bass_prev,
    )
    for note in head:
        events.append(
            replace(
                note,
                onset_beats=note.onset_beats,
                velocity=_melody_velocity(params.base_velocity + 6, 0.5, rng),
                sustain=True,
                una_corda=tender and params.base_velocity < 60,
            )
        )
    for note in middle:
        events.append(note)
    for note in tail:
        events.append(
            replace(
                note,
                onset_beats=note.onset_beats - (statement - tail_span) + tail_offset,
                velocity=_melody_velocity(params.base_velocity + 6, 0.5, rng),
                sustain=True,
                una_corda=tender and params.base_velocity < 60,
            )
        )
    final_onset = span_bars * beats_per_bar - beats_per_bar
    last_start = final_onset
    last_basses = [
        e.pitch
        for e in events
        if last_start <= e.onset_beats < last_start + 0.5 and e.pitch < 60
    ]
    prev_bass = min(last_basses) if last_basses else None
    for pitch in _chord_voicing(params.tonic, scale, 0, prev_bass):
        events.append(
            NoteEvent(
                pitch=pitch + 12,
                onset_beats=final_onset,
                duration_beats=beats_per_bar,
                velocity=100,
                sustain=True,
            )
        )
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


def _render_coda(
    params: RealizedParams,
    progression: tuple[int, ...],
    beats_per_bar: int,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """No appetite for return: close quickly on the tonic (authentic cadence)."""
    scale = _MINOR_SCALE if params.mode == "minor" else _MAJOR_SCALE
    events: list[NoteEvent] = []
    prev = bass_prev
    for bar in range(2):
        voicing = _chord_voicing(params.tonic, scale, 0, prev)
        prev = voicing[0]
        for pitch in voicing:
            events.append(
                NoteEvent(
                    pitch=pitch + 12,
                    onset_beats=bar * beats_per_bar,
                    duration_beats=beats_per_bar,
                    velocity=90 - bar * 15,
                    sustain=True,
                )
            )
    return events


def _render_intro(
    params: RealizedParams,
    progression: tuple[int, ...],
    beats_per_bar: int,
    rng: np.random.Generator,
    bars: int = 2,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """1-2-bar intro: soft tonic pedal opening into the recall."""
    scale = _MINOR_SCALE if params.mode == "minor" else _MAJOR_SCALE
    return _render_left_hand(
        scale,
        params.tonic,
        progression,
        "alberti",
        bars,
        params.base_velocity - 10,
        rng,
        beats_per_bar=beats_per_bar,
        section="bridge",
        bass_prev=bass_prev,
    )


def _render_bridge(
    params: RealizedParams,
    progression: tuple[int, ...],
    beats_per_bar: int,
    rng: np.random.Generator,
    bars: int = 1,
    bass_prev: int | None = None,
) -> list[NoteEvent]:
    """Dominant preparation: 1-bar V pedal with an ascending run into the next section."""
    scale = _MINOR_SCALE if params.mode == "minor" else _MAJOR_SCALE
    events = _render_left_hand(
        scale,
        params.tonic,
        progression,
        "alberti",
        bars,
        params.base_velocity,
        rng,
        beats_per_bar=beats_per_bar,
        section="bridge",
        bass_prev=bass_prev,
    )
    low, _, _ = _chord_voicing(params.tonic, scale, 4, bass_prev)
    run_start = low + 24
    for sixteenth in range(beats_per_bar * 4 * bars):
        events.append(
            NoteEvent(
                pitch=run_start + scale[sixteenth % 7] + 12 * (sixteenth // 7),
                onset_beats=sixteenth * 0.25,
                duration_beats=0.22,
                velocity=int(88 + rng.uniform(0, 10)),
                sustain=True,
            )
        )
    return sorted(events, key=lambda e: (e.onset_beats, e.pitch))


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


def _playability_penalty(
    events: tuple[NoteEvent, ...],
    score_notes: tuple[ScoreNote, ...] | None = None,
) -> float:
    out_of_range = sum(
        1 for event in events if event.pitch < _PIANO_LO or event.pitch > _PIANO_HI
    )

    # Per-hand proxy: voice from the score when available, else register split.
    def hand_for(event: NoteEvent) -> str:
        if score_notes is not None:
            for score in score_notes:
                if (
                    score.pitch == event.pitch
                    and abs(score.onset_beats - event.onset_beats) < 0.06
                ):
                    return score.voice
        return "RH" if event.pitch >= 60 else "LH"

    by_onset: dict[float, list[NoteEvent]] = {}
    for event in events:
        by_onset.setdefault(round(event.onset_beats, 3), []).append(event)
    unplayable = 0
    for onset_group in by_onset.values():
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
