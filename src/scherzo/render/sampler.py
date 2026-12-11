"""Pip-only sampled piano: multisample playback with velocity and pedal modeling."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import samplerate  # type: ignore
import soundfile as sf

from scherzo.samples import (
    nearest_root,
    note_sample_name,
    require_noise_files,
    require_samples,
    root_midi,
)
from scherzo.score import NoteEvent, PedalPoint, TempoMap

logger = logging.getLogger(__name__)

_TAIL_SECONDS = 2.0
_DAMP_SECONDS = 0.25
# Short ring and quiet sympathetic wash keep sustained harmony clear.
_MAX_RING_SECONDS = 3.5
_WASH_GAIN = 0.04
_HARM_GAIN = 0.025
_RELEASE_GAIN = 0.12
_PEDAL_GAIN = 0.20


@runtime_checkable
class Renderer(Protocol):
    """Something that turns a performance event list into mono audio."""

    sample_rate: int

    def render_events(
        self,
        events: Sequence[NoteEvent],
        tempo_bpm: float,
        *,
        tempo_map: TempoMap | None = None,
        pedal_points: Sequence[PedalPoint] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray: ...


class NumpySampler(Renderer):
    """Salamander Grand V3 multisampler: nearest root, nearest layer, sinc pitch shift."""

    def __init__(
        self,
        note_paths: Mapping[tuple[str, int], Path],
        noise_paths: Mapping[str, Path],
        sample_rate: int = 44100,
    ) -> None:
        self.sample_rate = sample_rate
        self._note_files = {
            note_sample_name(root, layer): path
            for (root, layer), path in note_paths.items()
        }
        self._layers_by_root: dict[str, set[int]] = {}
        for root, layer in note_paths:
            self._layers_by_root.setdefault(root, set()).add(layer)
        self._noise_paths = dict(noise_paths)
        self._audio_cache: dict[str, np.ndarray] = {}

    @classmethod
    def load(
        cls, samples_dir: str | Path, pitches: Sequence[int] | None = None
    ) -> NumpySampler:
        """Validate the whole cache up front; audio itself decodes lazily."""
        resolved = require_samples(samples_dir, pitches)
        note_paths = {_split_note_filename(path.name): path for path in resolved}
        noise_paths = {path.name: path for path in require_noise_files(samples_dir)}
        sampler = cls(note_paths, noise_paths)
        logger.debug(
            "loaded sampler cache: %d notes, %d noises",
            len(note_paths),
            len(noise_paths),
        )
        return sampler

    @classmethod
    def from_audios(
        cls,
        notes: Mapping[tuple[str, int], np.ndarray],
        noises: Mapping[str, np.ndarray] | None = None,
        sample_rate: int = 44100,
    ) -> NumpySampler:
        """In-memory seam for offline tests: skips the on-disk cache entirely."""
        sampler = cls({}, {}, sample_rate)
        for root, layer in notes:
            sampler._layers_by_root.setdefault(root, set()).add(layer)
        sampler._audio_cache.update(
            {
                f"{root}v{layer}.ogg": np.asarray(audio, dtype=np.float32)
                for (root, layer), audio in notes.items()
            }
        )
        sampler._audio_cache.update(
            {
                name: np.asarray(audio, dtype=np.float32)
                for name, audio in (noises or {}).items()
            }
        )
        return sampler

    @staticmethod
    def layer_for_velocity(velocity: int) -> int:
        return min(16, max(1, round(velocity * 16 / 127)))

    def render_events(
        self,
        events: Sequence[NoteEvent],
        tempo_bpm: float,
        *,
        tempo_map: TempoMap | None = None,
        pedal_points: Sequence[PedalPoint] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        """Mix every note; sustain rings, damped notes fade, pedal adds wash and noise.

        A constant (or absent) tempo map follows the legacy beats-to-seconds
        path sample-identically; a varying map interpolates via the map so
        MIDI and audio agree.
        """
        use_map = tempo_map is not None and not tempo_map.is_constant()
        if not use_map:
            resolved_bpm = tempo_bpm
            if tempo_map is not None and tempo_map.points:
                resolved_bpm = tempo_map.points[0][1]
            beat = 60.0 / resolved_bpm
            return self._render_constant(
                events, beat, pedal_points=pedal_points, on_progress=on_progress
            )
        assert tempo_map is not None
        ordered = sorted(events, key=lambda e: (e.onset_beats, e.pitch))
        total_notes = len(ordered)
        end_beats = max(
            (event.onset_beats + event.duration_beats for event in ordered),
            default=0.0,
        )
        duration_seconds = tempo_map.seconds_at(end_beats) + _TAIL_SECONDS
        mix = np.zeros(int(duration_seconds * self.sample_rate) + 1, dtype=np.float64)
        sustained = np.zeros_like(mix)
        for done, event in enumerate(ordered, start=1):
            start = int(tempo_map.seconds_at(event.onset_beats) * self.sample_rate)
            hold = tempo_map.seconds_between(
                event.onset_beats, event.onset_beats + event.duration_beats
            )
            effective_beat = (
                hold / event.duration_beats
                if event.duration_beats > 0
                else 60.0 / tempo_bpm
            )
            voice = self._voice(event, effective_beat)
            end = min(len(mix), start + len(voice))
            mix[start:end] += voice[: end - start]
            if event.sustain:
                end = min(len(sustained), start + len(voice))
                sustained[start:end] += voice[: end - start]
            if on_progress is not None:
                on_progress(done, total_notes)
        self._mix_pedal_noises(mix, ordered, tempo_map, pedal_points)
        mix += _boxcar(sustained, int(0.05 * self.sample_rate)) * _WASH_GAIN
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0:
            mix /= peak
        return mix.astype(np.float32)

    def _render_constant(
        self,
        events: Sequence[NoteEvent],
        beat: float,
        *,
        pedal_points: Sequence[PedalPoint] | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> np.ndarray:
        ordered = sorted(events, key=lambda e: (e.onset_beats, e.pitch))
        total_notes = len(ordered)
        duration_seconds = (
            max(
                (event.onset_beats + event.duration_beats for event in ordered),
                default=0.0,
            )
            * beat
            + _TAIL_SECONDS
        )
        mix = np.zeros(int(duration_seconds * self.sample_rate) + 1, dtype=np.float64)
        sustained = np.zeros_like(mix)
        for done, event in enumerate(ordered, start=1):
            start = int(event.onset_beats * beat * self.sample_rate)
            voice = self._voice(event, beat)
            end = min(len(mix), start + len(voice))
            mix[start:end] += voice[: end - start]
            if event.sustain:
                end = min(len(sustained), start + len(voice))
                sustained[start:end] += voice[: end - start]
            if on_progress is not None:
                on_progress(done, total_notes)
        if pedal_points:
            for edge_start, edge_end in _pedal_intervals_from_points(pedal_points):
                self._mix_noise(
                    mix,
                    "pedalD1.ogg",
                    int(edge_start * beat * self.sample_rate),
                    _PEDAL_GAIN,
                )
                self._mix_noise(
                    mix,
                    "pedalU1.ogg",
                    int(edge_end * beat * self.sample_rate),
                    _PEDAL_GAIN,
                )
        else:
            for edge_start, edge_end in _merge_spans(
                (event.onset_beats, event.onset_beats + event.duration_beats + 0.5)
                for event in ordered
                if event.sustain
            ):
                self._mix_noise(
                    mix,
                    "pedalD1.ogg",
                    int(edge_start * beat * self.sample_rate),
                    _PEDAL_GAIN,
                )
                self._mix_noise(
                    mix,
                    "pedalU1.ogg",
                    int(edge_end * beat * self.sample_rate),
                    _PEDAL_GAIN,
                )
        mix += _boxcar(sustained, int(0.05 * self.sample_rate)) * _WASH_GAIN
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0:
            mix /= peak
        return mix.astype(np.float32)

    def _mix_pedal_noises(
        self,
        mix: np.ndarray,
        ordered: list[NoteEvent],
        tempo_map: TempoMap,
        pedal_points: Sequence[PedalPoint] | None,
    ) -> None:
        if pedal_points:
            spans = _pedal_intervals_from_points(pedal_points)
        else:
            spans = _merge_spans(
                (event.onset_beats, event.onset_beats + event.duration_beats + 0.5)
                for event in ordered
                if event.sustain
            )
        for edge_start, edge_end in spans:
            self._mix_noise(
                mix,
                "pedalD1.ogg",
                int(tempo_map.seconds_at(edge_start) * self.sample_rate),
                _PEDAL_GAIN,
            )
            self._mix_noise(
                mix,
                "pedalU1.ogg",
                int(tempo_map.seconds_at(edge_end) * self.sample_rate),
                _PEDAL_GAIN,
            )

    def _voice(self, event: NoteEvent, seconds_per_beat: float) -> np.ndarray:
        root = nearest_root(event.pitch)
        layer = self._nearest_loaded_layer(root, event.velocity)
        semi = event.pitch - root_midi(root)
        base = self._pitched(note_sample_name(root, layer), semi)
        assert base is not None
        center = (layer - 0.5) * 127.0 / 16.0
        gain = min(1.6, max(0.4, event.velocity / center))
        if event.una_corda:
            gain *= 0.7
        brightness = min(1.2, max(0.15, (event.velocity - 20.0) / 90.0))
        if event.una_corda:
            brightness *= 0.6
        dull = _boxcar(base, max(1, self.sample_rate // 1000))
        voice = ((1.0 - brightness) * dull + brightness * base) * gain
        if event.sustain:
            voice = voice[: int(_MAX_RING_SECONDS * self.sample_rate)]
            harm = self._pitched(f"harmL{root}.ogg", semi, required=False)
            if harm is not None:
                length = min(len(voice), len(harm))
                voice[:length] += harm[:length] * _HARM_GAIN * event.velocity / 127.0
            return voice
        cutoff = int(event.duration_beats * seconds_per_beat * self.sample_rate)
        fade = int(_DAMP_SECONDS * self.sample_rate)
        voice = voice[: cutoff + fade]
        if len(voice) > fade:
            ramp = np.exp(-3.0 * np.arange(fade, dtype=np.float64) / fade)
            voice[-fade:] *= ramp.astype(np.float32)
        release = self._pitched(f"rel{event.pitch - 20}.ogg", 0, required=False)
        if release is not None:
            at = max(0, cutoff - len(release) // 4)
            span = min(len(release), len(voice) - at)
            if span > 0:
                voice[at : at + span] += (
                    release[:span] * _RELEASE_GAIN * event.velocity / 127.0
                )
        return voice

    def _nearest_loaded_layer(self, root: str, velocity: int) -> int:
        want = self.layer_for_velocity(velocity)
        layers = self._layers_by_root.get(root)
        if not layers:
            raise ValueError(f"no sample loaded for root {root}")
        return min(sorted(layers), key=lambda layer: (abs(layer - want), layer))

    def _pitched(
        self, filename: str, semi: int, required: bool = True
    ) -> np.ndarray | None:
        key = f"{filename}:{semi}"
        if key not in self._audio_cache:
            audio = self._decode(filename, required=required)
            if audio is None:
                return None
            if semi == 0:
                self._audio_cache[key] = audio
            else:
                factor = 2.0 ** (semi / 12.0)
                self._audio_cache[key] = samplerate.resample(
                    audio, 1.0 / factor, converter_type="sinc_best"
                ).astype(np.float32)
        return self._audio_cache[key]

    def _decode(self, filename: str, required: bool = True) -> np.ndarray | None:
        if filename in self._audio_cache:
            return self._audio_cache[filename]
        path = self._noise_paths.get(filename)
        if path is None:
            path = self._note_files.get(filename)
        if path is None:
            if required:
                raise ValueError(f"no sample loaded for {filename}")
            return None
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1).astype(np.float32)
        if rate != self.sample_rate:
            mono = samplerate.resample(
                mono, self.sample_rate / rate, converter_type="sinc_best"
            ).astype(np.float32)
        self._audio_cache[filename] = mono
        return mono

    def _mix_noise(
        self, mix: np.ndarray, filename: str, start: int, gain: float
    ) -> None:
        noise = self._pitched(filename, 0, required=False)
        if noise is None:
            return
        end = min(len(mix), start + len(noise))
        if end > start:
            mix[start:end] += noise[: end - start] * gain


def _split_note_filename(filename: str) -> tuple[str, int]:
    root, rest = filename.split("v")
    return root, int(rest.removesuffix(".ogg"))


def _merge_spans(
    spans: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping sustain spans into pedal-down intervals."""
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _pedal_intervals_from_points(
    points: Sequence[PedalPoint],
) -> list[tuple[float, float]]:
    """Down (>64) to up (<=64) intervals; trailing down extends 0.5 beats."""
    ordered = sorted(points, key=lambda p: p.onset_beats)
    intervals: list[tuple[float, float]] = []
    down_at: float | None = None
    for point in ordered:
        if point.value > 64 and down_at is None:
            down_at = point.onset_beats
        elif point.value <= 64 and down_at is not None:
            intervals.append((down_at, point.onset_beats))
            down_at = None
    if down_at is not None and ordered:
        intervals.append((down_at, ordered[-1].onset_beats + 0.5))
    return intervals


def _boxcar(signal: np.ndarray, width: int) -> np.ndarray:
    if width <= 1 or signal.size == 0:
        return signal
    kernel = np.ones(width, dtype=np.float64) / width
    return np.convolve(signal, kernel, mode="same")


def write_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write WAV or MP3 (format inferred from suffix) via soundfile; peak-guarded."""
    out = Path(path)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    data = (audio / peak).astype(np.float32) if peak > 1.0 else audio.astype(np.float32)
    sf.write(out, data, sample_rate)
    return out
