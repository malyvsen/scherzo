"""Full-verse carol seeds: provenance, shape, and regeneration guarantees."""

import importlib.util
import itertools
import math
import re
from pathlib import Path

import mido
import pytest

from scherzo.compose import compose
from scherzo.seed import load_seed_theme

SEED_DIR = Path(__file__).parent.parent / "data" / "seed"
SCRIPT = Path(__file__).parent.parent / "scripts" / "make_carol_seeds.py"
TABLE_RE = re.compile(
    r"^\|\s*`(?P<file>[^`]+)`\s*\|[^|]*\|\s*(?P<meter>[34])/4\s*"
    r"\|\s*(?P<beats>\d+)\s*\|\s*(?P<bars>\d+)\s*\|"
)


def _table() -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = {}
    for line in (SEED_DIR / "README.md").read_text(encoding="utf-8").splitlines():
        match = TABLE_RE.match(line)
        if match:
            rows[match.group("file")] = {
                "meter": int(match.group("meter")),
                "beats": int(match.group("beats")),
                "bars": int(match.group("bars")),
            }
    return rows


def _raw_intervals(path: Path) -> list[tuple[float, float]]:
    mid = mido.MidiFile(path)
    intervals: list[tuple[float, float]] = []
    for track in mid.tracks:
        tick = 0
        pending: dict[int, int] = {}
        for msg in track:
            tick += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                pending[msg.note] = tick
            elif msg.type in ("note_off", "note_on") and msg.note in pending:
                start = pending.pop(msg.note)
                intervals.append(
                    (start / mid.ticks_per_beat, tick / mid.ticks_per_beat)
                )
    return sorted(intervals)


def _load_generator(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("make_carol_seeds", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write_all(tmp_path)


def test_readme_lists_all_six_seeds() -> None:
    table = _table()
    assert sorted(table) == sorted(p.name for p in SEED_DIR.glob("*.mid"))
    assert len(table) == 6


def test_readme_states_no_lyrics_no_arrangement_rule() -> None:
    text = (SEED_DIR / "README.md").read_text(encoding="utf-8")
    assert "no\nlyrics" in text or "no lyrics" in text
    assert "no third-party arrangement" in text


@pytest.mark.parametrize("filename", sorted(p.name for p in SEED_DIR.glob("*.mid")))
def test_seed_shape_matches_readme(filename: str) -> None:
    declared = _table()[filename]
    theme = load_seed_theme(SEED_DIR / filename)
    end = max(n.onset_beats + n.duration_beats for n in theme.notes)
    assert theme.beats_per_bar == declared["meter"]
    assert end == pytest.approx(float(declared["beats"]))
    assert math.ceil(end / theme.beats_per_bar) == declared["bars"]
    assert theme.notes[-1].pitch % 12 == 0  # tonic
    assert theme.notes[-1].duration_beats >= 2.0  # held final


@pytest.mark.parametrize("filename", sorted(p.name for p in SEED_DIR.glob("*.mid")))
def test_seed_file_is_strictly_monophonic(filename: str) -> None:
    intervals = _raw_intervals(SEED_DIR / filename)
    assert intervals
    for (start, end), (next_start, _) in itertools.pairwise(intervals):
        assert next_start >= end


@pytest.mark.parametrize("filename", sorted(p.name for p in SEED_DIR.glob("*.mid")))
def test_seed_composes_to_finite_score(filename: str) -> None:
    piece = compose(
        load_seed_theme(SEED_DIR / filename),
        seed=7,
        bars=8,
        proposals=2,
        rounds=1,
    )
    assert piece.events
    assert math.isfinite(piece.score)


def test_generator_reproduces_committed_seeds(tmp_path: Path) -> None:
    _load_generator(tmp_path)
    for path in sorted(SEED_DIR.glob("*.mid")):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()
