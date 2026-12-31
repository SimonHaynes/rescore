import numpy as np
import pytest

from rescore.transcriber import score_clock, score_meter


def _note(start, pitch, *, duration=0.4, odds=1.0):
    return {
        "start": float(start),
        "end": float(start + duration),
        "pitch": int(pitch),
        "odds": float(odds),
    }


def test_feature_matrix_has_21_finite_hypotheses_for_one_event_without_bass():
    notes = [_note(0.13, 64)]
    events = score_meter.aggregate(notes, np.arange(0.0, 2.0, 0.25))
    matrix = score_meter.features(events)

    assert matrix.shape[0] == 21
    assert np.isfinite(events).all()
    assert np.isfinite(matrix).all()
    assert events[0, 1:4].tolist() == [1.0, 0.0, 0.0]


def test_half_quarter_shift_permutes_each_length_phase_block_with_jitter():
    times = np.array([0.03, 0.52, 0.98, 1.49, 2.02, 2.53, 3.01, 3.48])
    events = np.column_stack(
        (
            times,
            [2, 1, 3, 2, 1, 2, 3, 1],
            [0, 0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1, 0],
            np.full(len(times), 0.4),
            np.full(len(times), 0.7),
        )
    )
    original = score_meter.features(events)
    shifted = events.copy()
    shifted[:, 0] += 0.5
    translated = score_meter.features(shifted)

    offset = 0
    for length in score_meter.LENGTHS:
        block = original[offset : offset + length]
        moved = translated[offset : offset + length]
        np.testing.assert_allclose(moved, np.roll(block, 1, axis=0), atol=1e-6)
        offset += length


def test_aggregate_counts_unique_notes_bass_and_repeats_by_attack_cluster():
    notes = [
        _note(0.0, 60),
        _note(0.01, 60),
        _note(0.02, 64),
        _note(0.03, 48),
        _note(1.0, 60),
    ]
    events = score_meter.aggregate(notes, np.arange(0.0, 4.0, 0.5))

    assert events.shape == (2, 6)
    assert events[:, 1].tolist() == [3.0, 1.0]
    assert events[:, 2].tolist() == [1.0, 0.0]
    assert events[:, 3].tolist() == [0.0, 1.0]


def test_downbeat_scores_handle_empty_input_and_pick_eighth_offset_in_4_4():
    empty = score_meter.downbeat_scores([], np.arange(0.0, 8.0, 1.0))
    assert empty.shape == (21,)
    assert np.array_equal(empty, np.zeros(21))

    beats = np.arange(0.0, 40.0, 1.0)
    cue = np.array([4 * i + 0.5 + (0.015 if i % 2 else -0.015) for i in range(8)])
    scores = score_meter.downbeat_scores(cue, beats)
    four_four = np.flatnonzero(score_meter.LENGTH == 8)
    best = four_four[np.argmax(scores[four_four])]

    assert score_meter.OFFSET[best] == pytest.approx(0.5)
    assert scores[best] > scores[four_four[0]]


def test_infer_respects_requested_signature_with_zero_prior(monkeypatch):
    notes = [_note(i * 0.5, 60 + i % 5) for i in range(20)]
    grid = {"meter": 4, "raw_downbeats": []}
    model = {"log_prior": np.zeros(21)}
    monkeypatch.setattr(
        score_meter,
        "rhythm_scores",
        lambda events, model: np.arange(21, dtype=float),
    )

    signature, offset = score_meter.infer(
        notes,
        grid,
        np.arange(0.0, 16.0, 0.5),
        1.0,
        model,
        meter=(3, 4),
    )

    assert signature == (3, 4)
    assert score_meter.LENGTH[np.argmin(np.abs(score_meter.OFFSET - offset))] == 6


def test_infer_does_not_change_meter_for_a_very_short_excerpt(monkeypatch):
    notes = [_note(i * 0.4, 60 + i) for i in range(5)]
    grid = {"meter": 3, "raw_downbeats": []}
    monkeypatch.setattr(
        score_meter,
        "rhythm_scores",
        lambda *args, **kwargs: pytest.fail("short excerpt should skip rhythm model"),
    )

    signature, offset = score_meter.infer(
        notes,
        grid,
        np.arange(0.0, 6.0, 0.4),
        1.0,
        {"log_prior": np.zeros(21)},
    )

    assert signature == (3, 4)
    assert offset == 0.0


def test_layout_preserves_explicit_meter_downbeat_and_fixed_tempo(monkeypatch):
    notes = [_note(i * 1.0, 60 + i % 4, duration=0.6) for i in range(8)]
    grid = {
        "beats": np.arange(0.0, 20.0, 1.0),
        "meter": 4,
        "raw_downbeats": np.arange(0.0, 20.0, 4.0),
    }
    monkeypatch.setattr(
        score_meter,
        "infer",
        lambda *args, **kwargs: pytest.fail("manual fixed layout should skip inference"),
    )

    edges, layout = score_clock.layout(
        notes,
        grid,
        scale=1.0,
        meter=(3, 4),
        downbeat=1.5,
        fixed=True,
        meter_model={"log_prior": np.zeros(21)},
    )

    assert layout["beats"] == 3
    assert layout["beat_type"] == 4
    assert layout["quarter_notes_per_pulse"] == 1.0
    assert layout["origin"] == pytest.approx(-1.5)
    assert edges[0] == pytest.approx(-1.5)

