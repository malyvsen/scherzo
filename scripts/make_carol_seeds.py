"""Regenerate the six full-verse Polish carol seeds in ``data/seed/``.

Each carol below is a readable list of ``(pitch, beats)`` pairs in C major:
note names are scientific pitch notation (``C4`` is middle C), beats are
quarter-note lengths, and ``(None, beats)`` is a sung breath between phrases.
The full verse states each repeated section as sung (volta repeats unfolded)
and ends on a held tonic. Rhythms follow the songbook sources named in
``data/seed/README.md``; the lists themselves are our own monophonic
transcriptions with no lyrics and no third-party arrangement.

Run ``python scripts/make_carol_seeds.py`` from the repo root to rewrite the
committed ``.mid`` files. Output is byte-deterministic: fixed ticks per beat,
one meta track carrying the time signature plus one note track, and
absolute-tick ordering with note-offs before note-ons at shared ticks.

Meters: triple carols (3/4) keep their barring. The two duple carols are 2/4
in the sources and are barred here as 4/4 (two source bars per bar), because
the engine meters verses in 3 or 4 beats per bar; rhythms are untouched.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import TypedDict

import mido

TICKS_PER_BEAT = 480

_SEMITONES = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_PITCH_RE = re.compile(r"^([A-G])([#b]?)(-?\d+)$")

# (pitch name | None for a breath, quarter-note beats)
CarolNotes = list[tuple[str | None, float]]

LULAJZE_JEZUNIU: CarolNotes = [
    # Stanza (source bars 1-8).
    ("E4", 1.0),
    ("E4", 1.0),
    ("E4", 1.0),
    ("F4", 1.0),
    ("F4", 1.5),
    ("E4", 0.5),
    ("D4", 1.0),
    ("D4", 1.0),
    ("D4", 1.0),
    ("F4", 1.0),
    ("E4", 1.0),
    (None, 1.0),
    ("C4", 1.0),
    ("C4", 1.0),
    ("C4", 1.0),
    ("D4", 1.0),
    ("D4", 1.5),
    ("C4", 0.5),
    ("B3", 1.0),
    ("A3", 1.0),
    ("B3", 1.0),
    ("D4", 1.0),
    ("C4", 1.0),
    (None, 1.0),
    # Refrain, first pass (source bars 9-16).
    ("G4", 1.0),
    ("G4", 1.0),
    ("G4", 1.0),
    ("A4", 1.0),
    ("A4", 1.5),
    ("G4", 0.5),
    ("F4", 1.0),
    ("F4", 1.0),
    ("A4", 1.0),
    ("A4", 1.0),
    ("G4", 1.0),
    (None, 1.0),
    ("E4", 1.0),
    ("E4", 1.0),
    ("E4", 1.0),
    ("F4", 1.0),
    ("F4", 1.5),
    ("E4", 0.5),
    ("D4", 1.0),
    ("G4", 1.5),
    ("F4", 0.5),
    ("F4", 1.0),
    ("E4", 1.0),
    (None, 1.0),
    # Refrain, second pass with the held final. The songbook variant closes on
    # the mediant here; the seed resolves it to the tonic per the seeds'
    # held-final convention (every seed ends on a held tonic).
    ("G4", 1.0),
    ("G4", 1.0),
    ("G4", 1.0),
    ("A4", 1.0),
    ("A4", 1.5),
    ("G4", 0.5),
    ("F4", 1.0),
    ("F4", 1.0),
    ("A4", 1.0),
    ("A4", 1.0),
    ("G4", 1.0),
    (None, 1.0),
    ("E4", 1.0),
    ("E4", 1.0),
    ("E4", 1.0),
    ("F4", 1.0),
    ("F4", 1.5),
    ("E4", 0.5),
    ("D4", 1.0),
    ("G4", 1.5),
    ("F4", 0.5),
    ("F4", 1.0),
    ("C4", 2.0),
]

DZISIAJ_W_BETLEJEM: CarolNotes = [
    # First half, sung twice (source bars 1-4).
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 1.0),
    ("D4", 1.0),
    (None, 1.0),
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 1.0),
    ("D4", 1.0),
    (None, 1.0),
    # Second half, first pass (source bars 5-13).
    ("G4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("G4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("F4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("G4", 0.5),
    ("A4", 1.0),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 1.0),
    ("D4", 1.0),
    ("C4", 2.0),
    (None, 1.0),
    # Second half, second pass with the held final.
    ("G4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("G4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 1.0),
    ("C4", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("F4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("G4", 0.5),
    ("A4", 1.0),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 1.0),
    ("D4", 1.0),
    ("C4", 3.0),
]

PRZYBIEZELI_DO_BETLEJEM: CarolNotes = [
    # "Przybieżeli do Betlejem pasterze, grając skocznie Dzieciąteczku na lirze."
    ("C4", 0.5),
    ("B3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("A4", 1.0),
    ("G4", 2.0),
    ("C4", 0.5),
    ("B3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("A4", 1.0),
    ("G4", 2.0),
    # "Chwała na wysokości, chwała na wysokości, a pokój na ziemi."
    ("C5", 1.0),
    ("G4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("F4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("F4", 1.0),
    ("G4", 2.0),
    ("E4", 1.0),
    ("D4", 1.0),
    ("C4", 2.0),
    ("C5", 1.0),
    ("G4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("F4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("F4", 1.0),
    ("G4", 2.0),
    ("E4", 1.0),
    ("D4", 1.0),
    ("C4", 2.0),
]

BOG_SIE_RODZI: CarolNotes = [
    # "Bóg się rodzi, moc truchleje, Pan niebiosów obnażony!"
    ("C4", 0.5),
    ("C5", 0.5),
    ("C5", 1.0),
    ("B4", 0.5),
    ("A4", 0.5),
    ("A4", 0.5),
    ("A4", 0.5),
    ("A4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("G4", 0.5),
    ("C5", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("E4", 1.0),
    ("D4", 1.0),
    (None, 1.0),
    # "Ogień krzepnie, blask ciemnieje, ma granice Nieskończony."
    ("C4", 0.5),
    ("C5", 0.5),
    ("C5", 1.0),
    ("B4", 0.5),
    ("A4", 0.5),
    ("A4", 0.5),
    ("A4", 0.5),
    ("A4", 1.0),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("G4", 0.5),
    ("C5", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("E4", 1.0),
    ("D4", 1.0),
    (None, 1.0),
    # Refrain: "Wzgardzony, okryty chwałą, śmiertelny Król nad wiekami!
    # A Słowo Ciałem się stało i mieszkało między nami."
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("G4", 0.5),
    ("E4", 1.0),
    ("G4", 1.0),
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("G4", 0.5),
    ("E4", 1.0),
    ("G4", 1.0),
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("G4", 0.5),
    ("E4", 1.0),
    ("G4", 1.0),
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("B3", 0.5),
    ("D4", 1.0),
    ("C4", 2.0),
]

WSROD_NOCNEJ_CISZY: CarolNotes = [
    # "Wśród nocnej ciszy głos się rozchodzi."
    ("C4", 1.0),
    ("D4", 0.5),
    ("B3", 0.5),
    ("C4", 1.0),
    ("G3", 1.0),
    ("E4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    (None, 1.0),
    ("C4", 1.0),
    ("D4", 0.5),
    ("B3", 0.5),
    ("C4", 1.0),
    ("G3", 1.0),
    ("E4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    (None, 1.0),
    # "Wstańcie pasterze, Bóg się wam rodzi." (livelier second half, sung twice)
    ("C4", 0.5),
    ("E4", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.75),
    ("D4", 0.25),
    ("B3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.75),
    ("D4", 0.25),
    ("B3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("D4", 0.5),
    ("C4", 1.0),
    (None, 1.0),
    ("C4", 0.5),
    ("E4", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.75),
    ("D4", 0.25),
    ("B3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("C4", 0.5),
    ("E4", 0.5),
    ("F4", 0.75),
    ("D4", 0.25),
    ("B3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("D4", 0.5),
    ("C4", 2.0),
]

W_ZLOBIE_LEZY: CarolNotes = [
    # "W żłobie leży, któż pobieży kolędować Małemu?"
    ("G3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("D4", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 2.0),
    # First half repeated.
    ("G3", 0.5),
    ("G3", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("D4", 0.5),
    ("C4", 0.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 2.0),
    # Second half of the stanza (sung twice).
    ("G4", 1.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 2.0),
    # Second pass of the second half, with the held final.
    ("G4", 1.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("A4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("F4", 1.0),
    ("F4", 1.5),
    ("D4", 0.5),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 0.5),
    ("F4", 0.5),
    ("E4", 0.5),
    ("D4", 0.5),
    ("E4", 1.0),
    ("E4", 0.5),
    ("F4", 0.5),
    ("G4", 1.0),
    ("F4", 1.0),
    ("E4", 0.5),
    ("D4", 0.5),
    ("C4", 2.0),
]


class Carol(TypedDict):
    beats_per_bar: int
    source_key: str
    notes: CarolNotes


CAROLS: dict[str, Carol] = {
    # filename stem -> meter, source key (for the comment trail), and notes.
    "lulajze-jezuniu": {
        "beats_per_bar": 3,
        "source_key": "F major",
        "notes": LULAJZE_JEZUNIU,
    },
    "dzisiaj-w-betlejem": {
        "beats_per_bar": 3,
        "source_key": "G major",
        "notes": DZISIAJ_W_BETLEJEM,
    },
    "przybiezeli-do-betlejem": {
        "beats_per_bar": 4,
        "source_key": "Eb major 2/4, barred as 4/4",
        "notes": PRZYBIEZELI_DO_BETLEJEM,
    },
    "bog-sie-rodzi": {
        "beats_per_bar": 3,
        "source_key": "Eb major",
        "notes": BOG_SIE_RODZI,
    },
    "wsrod-nocnej-ciszy": {
        "beats_per_bar": 4,
        "source_key": "Bb major 2/4, barred as 4/4",
        "notes": WSROD_NOCNEJ_CISZY,
    },
    "w-zlobie-lezy": {
        "beats_per_bar": 3,
        "source_key": "G major",
        "notes": W_ZLOBIE_LEZY,
    },
}


def pitch_to_midi(name: str) -> int:
    """Scientific pitch notation (``C4`` = middle C = 60) to a MIDI number."""
    match = _PITCH_RE.match(name)
    if match is None:
        raise ValueError(f"bad pitch name: {name!r}")
    letter, accidental, octave = match.groups()
    pitch = _SEMITONES[letter] + 12 * (int(octave) + 1)
    if accidental == "#":
        pitch += 1
    elif accidental == "b":
        pitch -= 1
    if not 0 <= pitch <= 127:
        raise ValueError(f"pitch out of range: {name!r}")
    return pitch


def write_carol(path: Path, beats_per_bar: int, notes: CarolNotes) -> None:
    """Write one seed MIDI; identical inputs give identical bytes."""
    mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
    meta = mido.MidiTrack()
    mid.tracks.append(meta)
    meta.append(
        mido.MetaMessage(
            "time_signature", numerator=beats_per_bar, denominator=4, time=0
        )
    )
    events: list[tuple[int, int, mido.Message]] = []
    tick = 0
    for name, beats in notes:
        duration = round(beats * TICKS_PER_BEAT)
        if duration <= 0:
            raise ValueError(f"non-positive duration: {(name, beats)!r}")
        if name is not None:
            pitch = pitch_to_midi(name)
            events.append((tick, 1, mido.Message("note_on", note=pitch, velocity=80)))
            events.append((tick + duration, 0, mido.Message("note_off", note=pitch)))
        tick += duration
    track = mido.MidiTrack()
    mid.tracks.append(track)
    last_tick = 0
    for at, _, msg in sorted(events, key=lambda event: (event[0], event[1])):
        msg.time = at - last_tick
        last_tick = at
        track.append(msg)
    mid.save(path)


def write_all(out_dir: Path) -> None:
    """Write every carol seed into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, carol in CAROLS.items():
        write_carol(out_dir / f"{stem}.mid", carol["beats_per_bar"], carol["notes"])


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    write_all(root / "data" / "seed")
    for stem in CAROLS:
        print(f"wrote data/seed/{stem}.mid")


if __name__ == "__main__":
    sys.exit(main())
