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
    compose,
    duration_beats,
    jitter,
    realize,
    render_piece,
    sample_latents,
    score_breakdown,
    write_midi,
)
from scherzo.seed import load_seed_theme

FIXTURE = Path(__file__).parent / "fixtures" / "lullaby.mid"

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
