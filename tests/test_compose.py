import hashlib
import time
from dataclasses import replace
from pathlib import Path

import mido
import numpy as np
import pytest

import scherzo.compose as compose_mod
from scherzo.compose import (
    GlobalLatent,
    NoteEvent,
    Piece,
    RealizedParams,
    ScoreNote,
    _render_contrast,
    _render_develop,
    _render_doodle,
    compose,
    duration_beats,
    jitter,
    realize,
    render_piece,
    sample_latents,
    score_breakdown,
    write_midi,
)
from scherzo.seed import SeedNote, SeedTheme, load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"

# Golden MIDI bytes for the 4/4 lullaby fixture: recall/doodle/develop/return and
# coda paths must stay byte-identical.
_GOLDEN_COMPOSE_11 = "8d11377d09f16b80462840d493a523699f1ad8e567d81ce6d357f3b2e719b9e0"
_GOLDEN_RETURN_16 = "eb7fae8c52f39f3cf6a9eba2dfde7ec5bfdfd823aeb1fc30feecd5d8a41f761e"
_GOLDEN_CODA = "65aba099761068732bfa312a7c634548fd64a477409af9f53e1fc563de012b4c"

DISCRETE_FIELDS = (
    "tonic",
    "mode",
    "contrast_bars",
    "return_bars",
    "develop_bars",
    "texture",
    "progression_idx",
)


def _degenerate_line(
    pitches: list[int], velocities: list[int] | None = None
) -> tuple[NoteEvent, ...]:
    return tuple(
        NoteEvent(
            pitch=pitch,
            onset_beats=float(i),
            duration_beats=0.9,
            velocity=velocities[i] if velocities is not None else 80,
        )
        for i, pitch in enumerate(pitches)
    )


def _drone() -> tuple[NoteEvent, ...]:
    return _degenerate_line([60] * 64)


def _single_bigram_line() -> tuple[NoteEvent, ...]:
    pitches = [60]
    for _ in range(63):
        pitches.append(pitches[-1] + (0 if len(pitches) % 2 == 1 else 2))
    return _degenerate_line(pitches)


def _loop_with_velocity_spike() -> tuple[NoteEvent, ...]:
    velocities = [80] * 64
    velocities[28:36] = [120] * 8
    return _degenerate_line([60, 60, 62, 62] * 16, velocities)


def _velocity_only_arch() -> tuple[NoteEvent, ...]:
    return _degenerate_line(
        [60] * 64, [60 + int(50 * (1 - abs(i - 32) / 32)) for i in range(64)]
    )


def _event_overlap(a: Piece, b: Piece) -> float:
    first = {(round(e.onset_beats, 6), e.pitch) for e in a.events}
    second = {(round(e.onset_beats, 6), e.pitch) for e in b.events}
    return len(first & second) / max(len(first), len(second))


def _quarter_theme(
    pitches: list[int], beats_per_bar: int, final_beats: float = 2.0
) -> SeedTheme:
    """C-major verse of quarter notes with a held final (transposition-identity)."""
    notes = tuple(
        SeedNote(
            pitch=pitch,
            onset_beats=float(i),
            duration_beats=final_beats if i == len(pitches) - 1 else 1.0,
        )
        for i, pitch in enumerate(pitches)
    )
    return SeedTheme(
        notes=notes,
        rhythm=tuple(float(i) for i in range(len(pitches))),
        beats_per_bar=beats_per_bar,
    )


def _major_walk(length: int) -> list[int]:
    scale = (60, 62, 64, 65, 67, 69, 71, 72)
    return [scale[i % len(scale)] for i in range(length)]


def _statement_copies(
    events: tuple[NoteEvent, ...] | tuple[ScoreNote, ...],
    theme: SeedTheme,
    section_start: float,
    statement_beats: float,
    statements: int,
) -> None:
    """Every verse statement in the section is complete and disjoint from the next."""
    # Tonic 0 in C major transposes onto itself, so theme triples match literally.
    # Left-hand voices sit below pitch 60 and never collide with the walk.
    theme_triples = {
        (note.pitch, note.onset_beats, note.duration_beats) for note in theme.notes
    }
    theme_end = max(n.onset_beats + n.duration_beats for n in theme.notes)
    for repeat in range(statements):
        offset = section_start + repeat * statement_beats
        matched = [
            event
            for event in events
            if section_start
            <= event.onset_beats
            < section_start + statements * statement_beats
            and (event.pitch, event.onset_beats - offset, event.duration_beats)
            in theme_triples
        ]
        assert len(matched) == len(theme.notes)
        assert max(e.onset_beats + e.duration_beats for e in matched) <= (
            offset + theme_end
        )
    first_end = max(
        event.onset_beats + event.duration_beats
        for event in events
        if event.onset_beats < section_start + statement_beats
        and event.pitch >= 60
        and event.duration_beats >= 1.0
    )
    assert first_end <= section_start + statement_beats


def _render_long_verse(
    theme: SeedTheme, return_bars: int, develop_bars: int = 4
) -> Piece:
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=return_bars,
        develop_bars=develop_bars,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.0,
        progression_idx=0,
    )
    rng = np.random.default_rng(0)
    return render_piece(theme, params, sample_latents(rng), np.random.default_rng(1))


def test_same_seed_is_byte_identical(tmp_path: Path) -> None:
    theme = load_seed_theme(FIXTURE)
    first, second = compose(theme, seed=11), compose(theme, seed=11)
    assert first.events == second.events
    write_midi(first, tmp_path / "a.mid")
    write_midi(second, tmp_path / "b.mid")
    assert (tmp_path / "a.mid").read_bytes() == (tmp_path / "b.mid").read_bytes()


def test_different_seeds_diverge() -> None:
    theme = load_seed_theme(FIXTURE)
    assert compose(theme, seed=11).events != compose(theme, seed=12).events


def test_piece_is_playable_and_roundtrips(tmp_path: Path) -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    assert all(21 <= event.pitch <= 108 for event in piece.events)
    assert piece.score > float("-inf")
    assert duration_beats(piece) > 0
    path = tmp_path / "piece.mid"
    write_midi(piece, path)
    heard = sum(
        1
        for track in mido.MidiFile(path).tracks
        for msg in track
        if msg.type == "note_on" and msg.velocity > 0
    )
    assert heard == len(piece.events)


def test_section_presence_follows_appetite() -> None:
    rng = np.random.default_rng(0)
    stormy = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=2.0, tenderness=0.0),
        rng,
        None,
    )
    calm = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=-2.0, tenderness=0.0),
        rng,
        None,
    )
    assert stormy.contrast_bars > 0
    assert calm.contrast_bars == 0
    tender = realize(
        GlobalLatent(key_side=1.0, tempo_drive=0.0, storm=-1.0, tenderness=2.0),
        rng,
        None,
    )
    cold = realize(
        GlobalLatent(key_side=0.0, tempo_drive=0.0, storm=1.0, tenderness=-2.0),
        rng,
        None,
    )
    assert tender.return_bars > 0
    assert cold.return_bars == 0


def test_latent_sampling_correlates_distant_choices() -> None:
    rng = np.random.default_rng(7)
    latents = [sample_latents(rng) for _ in range(2000)]
    keys = np.array([latent.key_side for latent in latents])
    storms = np.array([latent.storm for latent in latents])
    tenderness = np.array([latent.tenderness for latent in latents])
    assert float(np.corrcoef(keys, tenderness)[0, 1]) > 0.2
    assert float(np.corrcoef(storms, tenderness)[0, 1]) < -0.2


def test_scored_piece_beats_unrelated_line() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=42)
    unrelated = _degenerate_line([60 + (i % 12) for i in range(64)])
    assert (
        score_breakdown(piece.events, theme)["total"]
        > score_breakdown(unrelated, theme)["total"]
    )


def test_short_seeded_run_finishes_in_seconds() -> None:
    theme = load_seed_theme(FIXTURE)
    started = time.perf_counter()
    piece = compose(theme, seed=0, bars=8, proposals=2, rounds=1)
    assert time.perf_counter() - started < 20.0
    assert len(piece.events) > len(theme.notes)


def test_revise_loop_chains_from_incumbent(monkeypatch: pytest.MonkeyPatch) -> None:
    theme = load_seed_theme(FIXTURE)
    base = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=0,
        develop_bars=8,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.15,
        progression_idx=0,
    )
    first = replace(base, tempo_bpm=101.0)
    second = replace(base, tempo_bpm=102.0)
    scores = {base: 0.0, first: 1.0, second: 2.0}

    monkeypatch.setattr(compose_mod, "realize", lambda latents, rng, bars: base)

    def fake_jitter(params: RealizedParams, rng: np.random.Generator) -> RealizedParams:
        if params == base:
            return first
        if params == first:
            return second
        return params

    def fake_render(
        seed_theme, params: RealizedParams, latents: GlobalLatent, rng
    ) -> Piece:
        return Piece(
            events=(),
            tempo_bpm=params.tempo_bpm,
            tonic=params.tonic,
            mode=params.mode,
            form=(),
            latents=latents,
            score=scores[params],
            beats_per_bar=4,
        )

    monkeypatch.setattr(compose_mod, "jitter", fake_jitter)
    monkeypatch.setattr(compose_mod, "render_piece", fake_render)
    # Force param-moves so the chain is deterministic.
    monkeypatch.setattr(compose_mod, "_is_param_move", lambda rng: True)
    piece = compose(theme, seed=0, proposals=1, rounds=2)
    assert piece.score == 2.0
    assert piece.tempo_bpm == 102.0


def test_same_genome_rerenders_identically() -> None:
    theme = load_seed_theme(FIXTURE)
    rng = np.random.default_rng(0)
    latents = sample_latents(rng)
    params = realize(latents, rng, 8)
    first = render_piece(theme, params, latents, np.random.default_rng(123))
    second = render_piece(theme, params, latents, np.random.default_rng(123))
    assert first.events == second.events
    # Param-move keeps the render seed: jittered params render deterministically too.
    jittered = jitter(params, np.random.default_rng(1))
    third = render_piece(theme, jittered, latents, np.random.default_rng(123))
    fourth = render_piece(theme, jittered, latents, np.random.default_rng(123))
    assert third.events == fourth.events


def test_jitter_moves_are_local() -> None:
    rng = np.random.default_rng(0)
    latents = sample_latents(rng)
    params = realize(latents, rng, 8)
    seen: set[str] = set()
    for trial in range(500):
        moved = jitter(params, np.random.default_rng(trial))
        discrete = sum(
            getattr(moved, field) != getattr(params, field) for field in DISCRETE_FIELDS
        )
        assert discrete <= 1
        assert 0.984 <= moved.tempo_bpm / params.tempo_bpm <= 1.016
        assert abs(moved.base_velocity - params.base_velocity) <= 5
        assert 40 <= moved.base_velocity <= 110
        assert abs(moved.ornament_density - params.ornament_density) <= 0.051
        assert 0.0 <= moved.ornament_density <= 0.6
        assert moved.contrast_bars in (0, 8, 16)
        assert moved.return_bars in (0, 8, 16)
        assert 4 <= moved.develop_bars <= 64
        assert moved.progression_idx in (0, 1, 2)
        for field in DISCRETE_FIELDS:
            if getattr(moved, field) != getattr(params, field):
                seen.add(field)
    assert {"tonic", "mode", "texture", "progression_idx"} <= seen
    assert seen & {"contrast_bars", "return_bars", "develop_bars"}


def test_param_move_preserves_piece_neighbourhood() -> None:
    theme = load_seed_theme(FIXTURE)
    rng = np.random.default_rng(0)
    latents = sample_latents(rng)
    params = realize(latents, rng, 8)
    shift = -0.01 if params.ornament_density > 0.55 else 0.01
    neighbour_params = replace(params, ornament_density=params.ornament_density + shift)

    base = render_piece(theme, params, latents, np.random.default_rng(123))
    neighbour = render_piece(
        theme, neighbour_params, latents, np.random.default_rng(123)
    )
    independent = render_piece(theme, params, latents, np.random.default_rng(456))
    assert _event_overlap(base, neighbour) > 0.9
    assert _event_overlap(base, neighbour) > _event_overlap(base, independent)


def test_degenerate_fixtures_score_below_composed() -> None:
    theme = load_seed_theme(FIXTURE)
    composed_total = score_breakdown(compose(theme, seed=42).events, theme)["total"]
    for name, fixture in (
        ("drone", _drone()),
        ("single-bigram", _single_bigram_line()),
        ("loop", _loop_with_velocity_spike()),
        ("velocity-arch", _velocity_only_arch()),
    ):
        assert score_breakdown(fixture, theme)["total"] < composed_total, name
    assert score_breakdown(_drone(), theme)["voice"] <= 0.5
    assert score_breakdown(_loop_with_velocity_spike(), theme)["arc"] <= 0.3


def test_voice_bandpass_rewards_steps_over_drones() -> None:
    theme = load_seed_theme(FIXTURE)
    stepwise = tuple(
        NoteEvent(
            pitch=60 + (i % 4),
            onset_beats=float(i),
            duration_beats=0.9,
            velocity=80,
            sustain=True,
        )
        for i in range(64)
    )
    assert score_breakdown(_drone(), theme)["voice"] <= 0.5
    assert 0.8 <= score_breakdown(stepwise, theme)["voice"] <= 1.0


def test_recall_states_full_verse_without_overlap_or_truncation() -> None:
    theme = _quarter_theme(_major_walk(25), 4)  # ends at 26 beats -> 7-bar statement
    piece = _render_long_verse(theme, return_bars=8)
    assert piece.form[0] == ("intro", 2)
    assert piece.form[1] == ("recall", 14)
    recall_start = 2 * 4.0
    _statement_copies(piece.score_notes, theme, recall_start, 28.0, 2)


def _head_tail_in_return(
    piece: Piece, theme: SeedTheme, return_start: float, span_bars: int
) -> None:
    import math

    beats = piece.beats_per_bar
    span_beats = span_bars * beats
    theme_end = max(n.onset_beats + n.duration_beats for n in theme.notes)
    statement = math.ceil(theme_end / beats) * beats
    head = [n for n in theme.notes if n.onset_beats < 2 * beats]
    tail = [n for n in theme.notes if n.onset_beats >= statement - 2 * beats - 1e-9]
    assert head and tail
    head_triples = {(n.pitch, n.onset_beats, n.duration_beats) for n in head}
    tail_triples = {
        (n.pitch, n.onset_beats - (statement - 2 * beats), n.duration_beats)
        for n in tail
    }
    # Head literal at return start.
    assert all(
        any(
            e.pitch == pitch
            and abs(e.onset_beats - (return_start + onset)) < 1e-9
            and e.duration_beats == duration
            for e in piece.score_notes
        )
        for pitch, onset, duration in head_triples
    )
    # Tail literal at return end.
    tail_base = return_start + span_beats - 2 * beats
    assert all(
        any(
            e.pitch == pitch
            and abs(e.onset_beats - (tail_base + onset)) < 1e-9
            and e.duration_beats == duration
            for e in piece.score_notes
        )
        for pitch, onset, duration in tail_triples
    )
    # Full verse is NOT stated literally (transformed reprise).
    theme_triples = {(n.pitch, n.onset_beats, n.duration_beats) for n in theme.notes}
    matched = [
        e
        for e in piece.score_notes
        if return_start <= e.onset_beats < return_start + span_beats
        and (e.pitch, e.onset_beats - return_start, e.duration_beats) in theme_triples
    ]
    assert len(matched) < len(theme.notes)


def test_return_states_full_verse_without_overlap_or_truncation() -> None:
    theme = _quarter_theme(_major_walk(25), 4)  # 26-beat verse, 7-bar statement
    piece = _render_long_verse(theme, return_bars=8)
    assert piece.form[-1] == ("return", 8)
    # intro 2 + recall 14 + doodle 4 + develop 4 = 24 bars before return.
    return_start = float((2 + 14 + 4 + 4) * 4)
    _head_tail_in_return(piece, theme, return_start, 8)


def test_return_grows_to_fit_a_very_long_verse() -> None:
    theme = _quarter_theme(_major_walk(41), 4)  # ends at 42 beats -> 11 bars
    piece = _render_long_verse(theme, return_bars=8)
    assert piece.form[-1] == ("return", 11)
    # intro 2 + recall 22 + doodle 4 + develop 4 = 32 bars before return.
    return_start = float((2 + 22 + 4 + 4) * 4)
    _head_tail_in_return(piece, theme, return_start, 11)


def test_doodle_and_develop_quote_only_the_head_motive() -> None:
    head = _major_walk(8)
    first = _quarter_theme(head + [72, 74, 76, 77, 79, 81, 83, 84], 4)
    second = _quarter_theme(head + [48, 48, 48, 48, 48, 48, 48, 48], 4)
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=0,
        develop_bars=8,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.15,
        progression_idx=0,
    )
    scale = (0, 2, 4, 5, 7, 9, 11)

    def to_melody(theme: SeedTheme) -> list[NoteEvent]:
        return [
            NoteEvent(
                pitch=note.pitch,
                onset_beats=note.onset_beats,
                duration_beats=note.duration_beats,
                velocity=72,
            )
            for note in theme.notes
        ]

    for render_fn in (_render_doodle, _render_develop):
        assert render_fn(
            to_melody(first), params, scale, (0, 4, 5, 3), np.random.default_rng(7), 4
        ) == render_fn(
            to_melody(second), params, scale, (0, 4, 5, 3), np.random.default_rng(7), 4
        )


def test_contrast_quotes_nothing_literally() -> None:
    theme = _quarter_theme([60, 72, 60, 72, 65, 77, 65, 77], 4)
    params = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=8,
        return_bars=0,
        develop_bars=8,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.0,
        progression_idx=0,
    )
    events = _render_contrast(params, (0, 4, 5, 3), np.random.default_rng(3), 4)
    line = [event.pitch for event in events]
    theme_windows = {
        tuple(note.pitch for note in theme.notes[i : i + 4])
        for i in range(len(theme.notes) - 3)
    }
    for i in range(len(line) - 3):
        assert tuple(line[i : i + 4]) not in theme_windows


def test_triple_meter_renders_three_beat_bars_with_signature(
    tmp_path: Path,
) -> None:
    theme = _quarter_theme(_major_walk(13), 3)  # ends at 14 beats -> 5-bar statement
    piece = _render_long_verse(theme, return_bars=8)
    assert piece.beats_per_bar == 3
    assert piece.form[0] == ("intro", 2)
    assert piece.form[1] == ("recall", 10)
    start = 0
    for _, bars in piece.form:
        assert (start * 3) % 3 == 0
        start += bars
    path = tmp_path / "triple.mid"
    write_midi(piece, path)
    numerators = {
        msg.numerator
        for track in mido.MidiFile(path).tracks
        for msg in track
        if msg.type == "time_signature"
    }
    assert numerators == {3}
    left_hand = [
        event
        for event in piece.score_notes
        if event.pitch < 54 and event.sustain and event.onset_beats < 10 * 3
    ]
    assert left_hand
    grid = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5}
    assert all(round(event.onset_beats % 3, 6) in grid for event in left_hand)


def test_lullaby_compose_bytes_stable(tmp_path: Path) -> None:
    piece = compose(load_seed_theme(FIXTURE), seed=11)
    path = tmp_path / "piece.mid"
    write_midi(piece, path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == _GOLDEN_COMPOSE_11


def test_lullaby_render_paths_bytes_stable(tmp_path: Path) -> None:
    theme = load_seed_theme(FIXTURE)
    rng = np.random.default_rng(0)
    latents = sample_latents(rng)
    full = RealizedParams(
        tonic=0,
        mode="major",
        tempo_bpm=100.0,
        contrast_bars=16,
        return_bars=16,
        develop_bars=8,
        base_velocity=80,
        texture="alberti",
        ornament_density=0.15,
        progression_idx=0,
    )
    full_path = tmp_path / "full.mid"
    write_midi(
        render_piece(theme, full, latents, np.random.default_rng(123)), full_path
    )
    assert hashlib.sha256(full_path.read_bytes()).hexdigest() == _GOLDEN_RETURN_16
    bare = RealizedParams(
        tonic=0,
        mode="minor",
        tempo_bpm=100.0,
        contrast_bars=0,
        return_bars=0,
        develop_bars=8,
        base_velocity=80,
        texture="flowing",
        ornament_density=0.15,
        progression_idx=0,
    )
    bare_path = tmp_path / "bare.mid"
    write_midi(
        render_piece(theme, bare, latents, np.random.default_rng(123)), bare_path
    )
    assert hashlib.sha256(bare_path.read_bytes()).hexdigest() == _GOLDEN_CODA


def test_smooth_playability_penalty() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=42)
    base_total = score_breakdown(piece.events, theme)["total"]
    one_bad = tuple(
        replace(event, pitch=200) if i == 0 else event
        for i, event in enumerate(piece.events)
    )
    all_bad = tuple(replace(event, pitch=200) for event in piece.events)
    one_total = score_breakdown(one_bad, theme)["total"]
    all_total = score_breakdown(all_bad, theme)["total"]
    assert one_total > float("-inf") and all_total > float("-inf")
    assert one_total < base_total
    assert all_total < one_total


def test_constant_tempo_map_is_midi_byte_identical(tmp_path: Path) -> None:
    from scherzo.compose import TempoMap

    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    assert piece.tempo_map is not None
    assert not piece.tempo_map.is_constant()
    assert piece.score_notes
    assert len(piece.score_notes) == len(piece.events)
    assert {note.voice for note in piece.score_notes} == {"RH", "LH"}
    constant = replace(
        piece, tempo_map=TempoMap.constant(piece.tempo_bpm), pedal_points=()
    )
    plain = replace(piece, tempo_map=None, score_notes=(), pedal_points=())
    first, second = tmp_path / "map.mid", tmp_path / "plain.mid"
    write_midi(constant, first)
    write_midi(plain, second)
    assert first.read_bytes() == second.read_bytes()
    tempos = [
        msg.tempo
        for track in mido.MidiFile(first).tracks
        for msg in track
        if msg.type == "set_tempo"
    ]
    assert len(tempos) == 1


def test_score_notes_carry_phrase_and_degree() -> None:
    theme = load_seed_theme(FIXTURE)
    piece = compose(theme, seed=11)
    names = {name for name, _ in piece.form}
    assert {note.phrase for note in piece.score_notes} <= names
    assert all(note.degree in (0, 3, 4, 5, 2, 6) for note in piece.score_notes)
    assert sorted(note.pitch for note in piece.score_notes) == sorted(
        event.pitch for event in piece.events
    )
    for score_note in piece.score_notes:
        assert score_note.voice == ("RH" if score_note.pitch >= 60 else "LH")


def test_split_streams_are_deterministic_single_seed() -> None:
    from scherzo.compose import _split_render_streams

    first_a, second_a = _split_render_streams(np.random.default_rng(99))
    first_b, second_b = _split_render_streams(np.random.default_rng(99))
    assert first_a.integers(0, 2**63) == first_b.integers(0, 2**63)
    assert second_a.integers(0, 2**63) == second_b.integers(0, 2**63)
