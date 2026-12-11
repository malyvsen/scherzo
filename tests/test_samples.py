from pathlib import Path

import pytest

from scherzo.fetch import plan
from scherzo.samples import (
    SUBSET_ROOTS,
    SUBSET_VELOCITIES,
    full_inventory,
    nearest_root,
    noise_inventory,
    note_sample_name,
    require_samples,
    root_midi,
    subset_inventory,
)
from scherzo.seed import load_seed_theme

FIXTURE_PITCHES = tuple(range(60, 70))


def test_missing_samples_dir_names_path(tmp_path: Path) -> None:
    missing = tmp_path / "samples"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        require_samples(missing)


def test_missing_sample_names_exact_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="root C4"):
        require_samples(tmp_path, pitches=(60,))


def test_require_samples_ok_when_present(tmp_path: Path) -> None:
    for root in SUBSET_ROOTS:
        for layer in SUBSET_VELOCITIES:
            (tmp_path / note_sample_name(root, layer)).touch()
    resolved = require_samples(tmp_path, pitches=FIXTURE_PITCHES)
    assert all(path.is_file() for path in resolved)


def test_nearest_root_never_shifts_more_than_a_semitone() -> None:
    assert all(abs(root_midi(nearest_root(p)) - p) <= 1 for p in range(21, 109))


def test_subset_covers_fixture_range() -> None:
    assert {nearest_root(p) for p in FIXTURE_PITCHES} <= set(SUBSET_ROOTS)
    fixture = load_seed_theme(Path(__file__).parent / "fixtures" / "lullaby.mid")
    assert {nearest_root(note.pitch) for note in fixture.notes} <= set(SUBSET_ROOTS)


def test_subset_cache_satisfies_real_piece(tmp_path: Path) -> None:
    from scherzo.compose import compose

    theme = load_seed_theme(Path(__file__).parent / "fixtures" / "lullaby.mid")
    piece = compose(theme, seed=5, bars=32)
    for name in subset_inventory():
        (tmp_path / name).touch()
    resolved = require_samples(
        tmp_path, pitches=tuple(event.pitch for event in piece.events)
    )
    assert resolved and all(path.is_file() for path in resolved)


def test_fetch_plan_subset_is_small_and_full_is_complete() -> None:
    subset = plan(full=False)
    full = plan(full=True)
    assert len(subset) < len(full)
    noise_names = {
        f"{name}.ogg" for names in noise_inventory().values() for name in names
    }
    assert {name for _, name in full} == set(full_inventory()) | noise_names
    assert {name for _, name in subset} >= set(subset_inventory()) | noise_names


def test_fetch_plan_url_encodes_sharps() -> None:
    urls = [url for url, _ in plan(full=True)]
    assert any("D%231v8.ogg" in url for url in urls)
    assert not any("#" in url for url in urls)


def test_fetch_plan_urls_hit_cdn_audio_paths() -> None:
    urls = [url for url, _ in plan(full=True)]
    assert urls and all(
        url.startswith("https://cdn.jsdelivr.net/npm/@audio-samples/")
        and "/audio/" in url
        for url in urls
    )
