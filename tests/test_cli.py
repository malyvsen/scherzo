import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from scherzo import cli
from scherzo.compose import Piece
from scherzo.render import NumpySampler
from scherzo.samples import NOTE_ROOTS, root_midi
from scherzo.seed import SeedTheme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"
SR = 22050


def _stub_sampler() -> NumpySampler:
    notes = {}
    for root in NOTE_ROOTS:
        freq = 440.0 * 2 ** ((root_midi(root) - 69) / 12)
        t = np.arange(3 * SR) / SR
        signal = np.sin(2 * np.pi * freq * t) * np.exp(-t / 1.2)
        notes[(root, 8)] = (0.9 * signal / np.max(np.abs(signal))).astype(np.float32)
    return NumpySampler.from_audios(notes, sample_rate=SR)


def test_generate_writes_wav_and_mp3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sampler = _stub_sampler()
    monkeypatch.setattr(
        cli.NumpySampler, "load", classmethod(lambda cls, *args, **kwargs: sampler)
    )
    cli.generate(seed_theme=FIXTURE, seed=5, out=tmp_path / "piece", bars=8)
    wav, mp3 = tmp_path / "piece.wav", tmp_path / "piece.mp3"
    assert wav.is_file() and mp3.is_file()
    audio, rate = sf.read(wav, dtype="float32")
    assert rate == SR
    assert float(np.max(np.abs(audio))) > 0.01
    back_mp3, _ = sf.read(mp3, dtype="float32")
    assert abs(len(back_mp3) / SR - len(audio) / SR) < 0.1
    echoed = capsys.readouterr().out
    assert "seed: 5" in echoed
    assert str(wav) in echoed and str(mp3) in echoed


def test_generate_missing_seed_theme_names_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mid"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        cli.generate(seed_theme=missing, seed=5, out=tmp_path / "piece", bars=8)


def test_generate_shows_render_progress_on_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sampler = _stub_sampler()
    monkeypatch.setattr(
        cli.NumpySampler, "load", classmethod(lambda cls, *args, **kwargs: sampler)
    )
    real_bar = cli.ProgressBar
    monkeypatch.setattr(
        cli, "ProgressBar", lambda *args, **kwargs: real_bar(enabled=True)
    )
    cli.generate(seed_theme=FIXTURE, seed=5, out=tmp_path / "piece", bars=8)
    captured = capsys.readouterr()
    assert "seed: 5" in captured.out
    assert "key: " in captured.out
    assert str(tmp_path / "piece.wav") in captured.out
    assert str(tmp_path / "piece.mp3") in captured.out
    assert "composing" in captured.err
    assert "writing" in captured.err
    match = re.search(r"rendering (\d+) notes", captured.err)
    assert match is not None
    assert f"{match.group(1)}/{match.group(1)}" in captured.err
    assert "100%" in captured.err


def test_generate_budget_flags_pass_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sampler = _stub_sampler()
    monkeypatch.setattr(
        cli.NumpySampler, "load", classmethod(lambda cls, *args, **kwargs: sampler)
    )
    captured: dict[str, object] = {}
    real_compose = cli.compose

    def fake_compose(
        theme: SeedTheme,
        *,
        seed: int,
        bars: int | None = None,
        proposals: int = 4,
        rounds: int = 30,
    ) -> Piece:
        captured.update(
            {"seed": seed, "bars": bars, "proposals": proposals, "rounds": rounds}
        )
        return real_compose(
            theme, seed=seed, bars=bars, proposals=proposals, rounds=rounds
        )

    monkeypatch.setattr(cli, "compose", fake_compose)
    cli.generate(
        seed_theme=FIXTURE,
        seed=5,
        out=tmp_path / "piece",
        bars=8,
        proposals=2,
        rounds=1,
    )
    assert captured["proposals"] == 2
    assert captured["rounds"] == 1
    assert captured["bars"] == 8
    assert (tmp_path / "piece.wav").is_file()
