"""Deterministic unit tests for note-level score context."""

import numpy as np
import pytest

from rescore.transcriber import score_context, score_parts


def events(starts, ends=None, pitches=None, odds=None):
    starts = np.asarray(starts, dtype=float)
    n = len(starts)
    ends = starts + 0.2 if ends is None else np.asarray(ends, dtype=float)
    pitches = np.arange(n) + 60 if pitches is None else np.asarray(pitches, dtype=float)
    odds = np.full(n, 0.5) if odds is None else np.asarray(odds, dtype=float)
    return np.column_stack((starts, ends, pitches, odds))


def test_isolated_event_has_no_graph_neighbours():
    lookup, weights, hints = score_context.relations(events([1.0], pitches=[64]))

    assert lookup.shape == (1, 8)
    assert np.array_equal(lookup, np.zeros((1, 8), dtype=int))
    assert np.array_equal(weights, np.zeros((1, 8), dtype=np.float32))
    assert hints.shape == (1, 18)
    assert np.isfinite(hints).all()


def test_broken_path_does_not_invent_past_or_future_neighbours():
    # 0 -> 1, then a deliberate break; 2 has no predecessor and 3 no successor.
    lookup, weights, _ = score_context.relations(
        events([0.0, 0.2, 2.0, 2.2]), successor=np.array([1, -1, 3, -1])
    )

    assert lookup[0, 1] == 1
    # The placeholder lookup may fall back to row zero after a break, but its
    # weight must be zero so it cannot contribute as real context.
    assert weights[0, 1] > 0
    assert weights[0, 3] == weights[0, 5] == 0
    assert np.all(weights[1, 1::2] == 0)
    assert np.all(weights[2, 0::2] == 0)
    assert np.all(weights[3, 1::2] == 0)
    assert np.all(weights[1, 1::2] == 0)
    assert np.all(weights[2, 0::2] == 0)


def test_known_path_has_symmetric_near_and_far_context():
    lookup, weights, _ = score_context.relations(
        events([0.0, 0.2, 0.4, 0.6], pitches=[60, 61, 62, 63]),
        successor=np.array([1, 2, 3, -1]),
    )

    # Near and far path columns are prior/future pairs at each hop distance.
    assert tuple(lookup[1, [0, 1]]) == (0, 2)
    assert tuple(lookup[2, [0, 1]]) == (1, 3)
    assert tuple(lookup[2, [2, 3]]) == (0, 0)  # far end is absent on one side
    assert tuple(lookup[1, [2, 3]]) == (0, 3)
    assert tuple(lookup[1, [4, 5]]) == (0, 0)
    assert weights[1, 0] > 0
    assert weights[1, 2] == 0  # there is no second predecessor
    assert weights[1, 1] > weights[1, 3] > 0
    assert weights[0, 0] == 0
    assert weights[3, 1] == 0


def test_chord_neighbours_are_adjacent_by_pitch_without_chaining():
    # All attacks share one chord cluster. Only adjacent pitch ranks connect.
    lookup, weights, _ = score_context.relations(
        events([0.0, 0.01, 0.02, 0.03], pitches=[60, 64, 67, 72]),
        successor=np.full(4, -1),
    )

    assert lookup[0, 7] == 1
    assert lookup[1, 6] == 0
    assert lookup[1, 7] == 2
    assert lookup[2, 6] == 1
    assert lookup[2, 7] == 3
    assert lookup[3, 6] == 2
    assert weights[0, 7] == pytest.approx(0.8)
    assert weights[3, 6] == pytest.approx(0.8)
    # The outer notes do not connect directly across the middle of the chord.
    assert lookup[0, 7] != 2
    assert lookup[3, 6] != 1


def test_relations_calls_do_not_leak_state():
    notes = events([0.0, 0.2, 0.4], pitches=[60, 62, 64])
    chain = score_context.relations(notes, successor=np.array([1, 2, -1]))
    isolated = score_context.relations(notes, successor=np.full(3, -1))
    chain_again = score_context.relations(notes, successor=np.array([1, 2, -1]))

    for first, again in zip(chain, chain_again):
        np.testing.assert_array_equal(first, again)
    assert np.any(chain[1][:, :6] > 0)
    assert not np.any(isolated[1][:, :6] > 0)


def test_unsorted_events_keep_successor_indices_in_input_order():
    # Input rows are intentionally out of temporal order. Links refer to rows.
    notes = events([0.4, 0.0, 0.2], pitches=[64, 60, 62])
    lookup, _, _ = score_context.relations(notes, successor=np.array([-1, 2, 0]))

    assert lookup[1, 1] == 2
    assert lookup[2, 1] == 0
    assert lookup[0, 0] == 2
    assert lookup[2, 0] == 1


def _tiny_graph_model(n_features=2, hidden=2, outputs=len(score_parts.NAMES)):
    # Stable, small matrices exercise the portable numpy inference path.
    block_width = 4 * hidden + 18
    return {
        "mean": np.zeros(n_features),
        "std": np.ones(n_features),
        "neural_weight": 1.0,
        "g_w0": np.full((n_features, hidden), 0.08),
        "g_b0": np.full(hidden, 0.01),
        "g_w1": np.full((hidden, hidden), 0.06),
        "g_b1": np.full(hidden, -0.02),
        "g_w2": np.full((block_width, hidden), 0.015),
        "g_b2": np.full(hidden, 0.03),
        "g_w3": np.full((hidden, outputs), 0.04),
        "g_b3": np.linspace(-0.1, 0.1, outputs),
    }


def test_probabilities_uses_notes_to_run_graph_compatible_inference():
    notes = [
        {"start": 0.0, "end": 0.18, "pitch": 60, "odds": 0.2},
        {"start": 0.2, "end": 0.38, "pitch": 62, "odds": 0.8},
        {"start": 0.4, "end": 0.58, "pitch": 64, "odds": 0.4},
    ]
    x = np.array([[0.2, -0.1], [0.0, 0.3], [-0.2, 0.1]], dtype=np.float32)
    model = _tiny_graph_model()

    result = score_parts.probabilities(x, model, 2, notes=notes)

    assert result.shape == (3, len(score_parts.NAMES))
    assert np.isfinite(result).all()
    assert np.all((result >= 0) & (result <= 1))
    # The graph wrapper should agree with direct inference on its relation graph.
    timing = np.array([[n[k] for k in ("start", "end", "pitch", "odds")] for n in notes])
    expected = score_context.predict(x, model, score_context.relations(timing))
    np.testing.assert_allclose(result, expected)


def test_probabilities_rejects_graph_context_without_matching_notes():
    model = _tiny_graph_model()
    with pytest.raises(ValueError, match="one event per feature row"):
        score_parts.probabilities(np.zeros((2, 2)), model, 2, notes=[])


def test_empty_graph_inputs_return_empty_finite_arrays():
    graph = score_context.relations(np.empty((0, 4)))
    assert graph[0].shape == (0, 8)
    assert graph[1].shape == (0, 8)
    assert graph[2].shape == (0, 18)
    assert all(np.isfinite(value).all() for value in graph)

    result = score_parts.probabilities(
        np.empty((0, 2)), _tiny_graph_model(), 2, notes=[]
    )
    assert result.shape == (0, len(score_parts.NAMES))
    assert np.isfinite(result).all()
