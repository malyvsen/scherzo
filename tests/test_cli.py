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


def test_generate_renders_wav_and_mp3_with_progress_and_budget(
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
    assert captured == {"seed": 5, "bars": 8, "proposals": 2, "rounds": 1}
    wav, mp3 = tmp_path / "piece.wav", tmp_path / "piece.mp3"
    assert wav.is_file() and mp3.is_file()
    audio, rate = sf.read(wav, dtype="float32")
    assert rate == SR
    assert float(np.max(np.abs(audio))) > 0.01
    back_mp3, _ = sf.read(mp3, dtype="float32")
    assert abs(len(back_mp3) / SR - len(audio) / SR) < 0.1
    captured_io = capsys.readouterr()
    assert "seed: 5" in captured_io.out
    assert "key: " in captured_io.out
    assert str(wav) in captured_io.out and str(mp3) in captured_io.out
    assert "composing" in captured_io.err
    assert "writing" in captured_io.err
    match = re.search(r"rendering (\d+) notes", captured_io.err)
    assert match is not None
    assert f"{match.group(1)}/{match.group(1)}" in captured_io.err
    assert "100%" in captured_io.err


def test_generate_missing_seed_theme_names_path(tmp_path: Path) -> None:
    missing = tmp_path / "nope.mid"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        cli.generate(seed_theme=missing, seed=5, out=tmp_path / "piece", bars=8)
