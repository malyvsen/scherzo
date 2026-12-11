from pathlib import Path

import pytest

from scherzo.compose import Piece, compose
from scherzo.seed import SeedTheme, load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"


# Shared read-only pieces: the full compose costs ~1s, so build each once per
# session and never mutate the returned objects.
@pytest.fixture(scope="session")
def lullaby_theme() -> SeedTheme:
    return load_seed_theme(FIXTURE)


@pytest.fixture(scope="session")
def lullaby_piece_11(lullaby_theme: SeedTheme) -> Piece:
    return compose(lullaby_theme, seed=11)


@pytest.fixture(scope="session")
def lullaby_piece_42(lullaby_theme: SeedTheme) -> Piece:
    return compose(lullaby_theme, seed=42)
