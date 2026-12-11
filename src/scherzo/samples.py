"""Piano sample inventory: which Salamander Grand V3 files cover which pitches."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

# Salamander Grand V3 is sampled in minor thirds from the lowest A.
NOTE_ROOTS: tuple[str, ...] = (
    "A0",
    "C1",
    "D#1",
    "F#1",
    "A1",
    "C2",
    "D#2",
    "F#2",
    "A2",
    "C3",
    "D#3",
    "F#3",
    "A3",
    "C4",
    "D#4",
    "F#4",
    "A4",
    "C5",
    "D#5",
    "F#5",
    "A5",
    "C6",
    "D#6",
    "F#6",
    "A6",
    "C7",
    "D#7",
    "F#7",
    "A7",
    "C8",
)
VELOCITY_LAYERS: tuple[int, ...] = tuple(range(1, 17))

# Default fetch: full piano range at soft/mid/loud layers,
# plus all noise layers (fetched unconditionally).
SUBSET_VELOCITIES: tuple[int, ...] = (4, 9, 14)

_NOISE_PACKAGES: dict[str, tuple[str, ...]] = {
    "@audio-samples/piano-pedals@1.0.3": ("pedalD1", "pedalD2", "pedalU1", "pedalU2"),
    "@audio-samples/piano-release@1.0.3": tuple(f"rel{n}" for n in range(1, 89)),
}

_HARMONIC_ROOTS: tuple[str, ...] = (
    "A0",
    "C1",
    "D#1",
    "F#1",
    "A1",
    "C2",
    "D#2",
    "F#2",
    "A2",
    "C3",
    "D#3",
    "F#3",
    "A3",
    "C4",
    "D#4",
    "F#4",
    "A4",
    "C5",
    "D#5",
    "F#5",
    "A5",
    "C6",
    "D#6",
)

_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def root_midi(root: str) -> int:
    """Note name like ``D#4`` to MIDI number."""
    letter, rest = root[0], root[1:]
    offset = _SEMITONE[letter] + ("#" in rest)
    octave = int(rest.replace("#", ""))
    return (octave + 1) * 12 + offset


def nearest_root(pitch: int) -> str:
    """Sampled root closest to a MIDI pitch (pitch-shift never exceeds a semitone)."""
    return min(
        NOTE_ROOTS, key=lambda root: (abs(root_midi(root) - pitch), root_midi(root))
    )


def note_sample_name(root: str, layer: int) -> str:
    return f"{root}v{layer}.ogg"


def full_inventory() -> list[str]:
    """Every note-sample file of the complete Salamander set."""
    return [
        note_sample_name(root, layer)
        for layer in VELOCITY_LAYERS
        for root in NOTE_ROOTS
    ]


def subset_inventory() -> list[str]:
    """Default-fetch note samples: full range at soft/mid/loud layers."""
    return [
        note_sample_name(root, layer)
        for layer in SUBSET_VELOCITIES
        for root in NOTE_ROOTS
    ]


def noise_inventory() -> dict[str, tuple[str, ...]]:
    """Noise-layer files per npm package (fetched by both default and full pulls)."""
    return {
        **_NOISE_PACKAGES,
        "@audio-samples/piano-harmonics@1.0.3": (
            tuple(f"harmL{root}" for root in _HARMONIC_ROOTS)
            + tuple(f"harmS{root}" for root in _HARMONIC_ROOTS)
            + tuple(f"harmV3{root}" for root in _HARMONIC_ROOTS)
        ),
    }


def noise_filenames() -> list[str]:
    """Every noise-layer cache filename."""
    return [f"{name}.ogg" for names in noise_inventory().values() for name in names]


def require_noise_files(directory: str | Path) -> list[Path]:
    """Resolve pedal/release/sympathetic noise files, failing loudly on the first gap."""
    samples_dir = _require_dir(directory)
    resolved = [samples_dir / name for name in noise_filenames()]
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(
                f"piano sample missing: expected {path} "
                "(run `scherzo fetch-samples` to download it)"
            )
    return resolved


def require_samples(
    directory: str | Path, pitches: Sequence[int] | None = None
) -> list[Path]:
    """Resolve the cache files needed to render.

    With pitches, one present layer file per needed root suffices (the sampler
    degrades across layers); without pitches, every file must be present.
    """
    samples_dir = _require_dir(directory)
    if pitches is None:
        resolved = [samples_dir / name for name in full_inventory()]
        for path in resolved:
            if not path.is_file():
                raise FileNotFoundError(
                    f"piano sample missing: expected {path} "
                    "(run `scherzo fetch-samples` to download it)"
                )
        return resolved
    present: list[Path] = []
    for root in sorted({nearest_root(pitch) for pitch in pitches}, key=root_midi):
        hits = [
            path
            for layer in VELOCITY_LAYERS
            if (path := samples_dir / note_sample_name(root, layer)).is_file()
        ]
        if not hits:
            raise FileNotFoundError(
                f"piano sample missing: expected a sample for root {root} "
                f"in {samples_dir} "
                "(run `scherzo fetch-samples` to download it)"
            )
        present.extend(hits)
    return present


def _require_dir(directory: str | Path) -> Path:
    samples_dir = Path(directory)
    if not samples_dir.is_dir():
        raise FileNotFoundError(
            f"piano samples not found: expected a directory at {samples_dir} "
            "(run `scherzo fetch-samples` to download them)"
        )
    return samples_dir
