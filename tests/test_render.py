from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scherzo.compose import NoteEvent
from scherzo.render import NumpySampler, write_audio

SR = 22050


def _tone(
    freq: float,
    seconds: float = 3.0,
    harmonics: tuple[float, ...] = (1.0, 0.4, 0.15),
    tau: float = 1.2,
) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    signal = sum(
        amp * np.sin(2 * np.pi * freq * (order + 1) * t)
        for order, amp in enumerate(harmonics)
    )
    signal *= np.exp(-t / tau)
    return (0.9 * signal / np.max(np.abs(signal))).astype(np.float32)


def _sampler() -> NumpySampler:
    return NumpySampler.from_audios(
        {
            ("C4", 8): 0.6 * _tone(261.63, harmonics=(1.0, 0.1, 0.02)),
            ("C4", 13): _tone(261.63, harmonics=(1.0, 0.5, 0.25, 0.1)),
        },
        sample_rate=SR,
    )


def _centroid(audio: np.ndarray) -> float:
    windowed = audio * np.hanning(len(audio))
    power = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(len(audio), 1 / SR)
    return float((power * freqs).sum() / power.sum())


def test_loud_renders_louder_and_brighter_than_soft() -> None:
    sampler = _sampler()
    audio = sampler.render_events(
        (
            NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=100),
            NoteEvent(pitch=60, onset_beats=2.0, duration_beats=1.0, velocity=40),
        ),
        60.0,
    )
    loud, soft = audio[:SR], audio[2 * SR : 3 * SR]
    assert np.sqrt((loud**2).mean()) > 1.5 * np.sqrt((soft**2).mean())
    assert _centroid(loud) > _centroid(soft)


def test_pedal_down_tail_outlasts_pedal_up() -> None:
    sampler = _sampler()
    ringing = sampler.render_events(
        (
            NoteEvent(
                pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=90, sustain=True
            ),
        ),
        60.0,
    )
    damped = sampler.render_events(
        (
            NoteEvent(
                pitch=60,
                onset_beats=0.0,
                duration_beats=1.0,
                velocity=90,
                sustain=False,
            ),
        ),
        60.0,
    )

    def tail_fraction(audio: np.ndarray) -> float:
        head = audio[:SR]
        tail = audio[int(1.5 * SR) : int(2.5 * SR)]
        return float((tail**2).sum() / (head**2).sum())

    assert tail_fraction(ringing) > 10 * tail_fraction(damped)


def test_output_non_silent_with_expected_duration() -> None:
    sampler = _sampler()
    audio = sampler.render_events(
        (
            NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80),
            NoteEvent(pitch=61, onset_beats=1.0, duration_beats=2.0, velocity=80),
        ),
        60.0,
    )
    assert float(np.max(np.abs(audio))) > 0.01
    assert abs(len(audio) / SR - 5.0) < 0.1


def test_nearest_root_pitch_shifts_within_a_semitone() -> None:
    sampler = NumpySampler.from_audios({("C4", 8): _tone(261.63)}, sample_rate=SR)
    audio = sampler.render_events(
        (NoteEvent(pitch=61, onset_beats=0.0, duration_beats=0.5, velocity=64),), 60.0
    )
    spectrum = np.abs(np.fft.rfft(audio[:SR]))
    peak = float(np.fft.rfftfreq(len(audio[:SR]), 1 / SR)[int(np.argmax(spectrum))])
    assert abs(peak - 277.18) < 3.0


def test_layer_selection_follows_velocity() -> None:
    assert NumpySampler.layer_for_velocity(127) == 16
    assert NumpySampler.layer_for_velocity(1) == 1
    assert NumpySampler.layer_for_velocity(64) == 8


def test_missing_samples_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=str(tmp_path)):
        NumpySampler.load(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="root C4"):
        NumpySampler.load(tmp_path, pitches=(60,))


def test_uncovered_pitch_fails_loudly() -> None:
    sampler = NumpySampler.from_audios({("C4", 8): _tone(261.63)}, sample_rate=SR)
    with pytest.raises(ValueError, match="F#6"):
        sampler.render_events(
            (NoteEvent(pitch=90, onset_beats=0.0, duration_beats=1.0, velocity=80),),
            60.0,
        )


def test_write_audio_wav_and_mp3(tmp_path: Path) -> None:
    sampler = _sampler()
    audio = sampler.render_events(
        (NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80),), 60.0
    )
    wav = write_audio(tmp_path / "out.wav", audio, SR)
    mp3 = write_audio(tmp_path / "out.mp3", audio, SR)
    back_wav, _ = sf.read(wav, dtype="float32")
    back_mp3, _ = sf.read(mp3, dtype="float32")
    assert abs(len(back_wav) / SR - len(audio) / SR) < 0.01
    assert abs(len(back_mp3) / SR - len(audio) / SR) < 0.1
    assert float(np.max(np.abs(back_wav))) > 0.01
    assert float(np.max(np.abs(back_mp3))) > 0.01


def test_render_progress_callback_reports_per_note() -> None:
    events = (
        NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=61, onset_beats=1.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=60, onset_beats=2.0, duration_beats=1.0, velocity=90),
    )
    seen: list[tuple[int, int]] = []
    audio_with = _sampler().render_events(
        events, 60.0, on_progress=lambda done, total: seen.append((done, total))
    )
    assert len(seen) == len(events)
    assert all(total == len(events) for _, total in seen)
    assert [done for done, _ in seen] == [1, 2, 3]
    audio_without = _sampler().render_events(events, 60.0)
    assert np.array_equal(audio_with, audio_without)


def test_constant_tempo_map_audio_identical() -> None:
    from scherzo.compose import TempoMap

    events = (
        NoteEvent(pitch=60, onset_beats=0.0, duration_beats=1.0, velocity=80),
        NoteEvent(pitch=61, onset_beats=1.0, duration_beats=2.0, velocity=80),
    )
    sampler = _sampler()
    plain = sampler.render_events(events, 60.0)
    mapped = sampler.render_events(
        events, 60.0, tempo_map=TempoMap.constant(60.0), pedal_points=()
    )
    assert np.array_equal(plain, mapped)
