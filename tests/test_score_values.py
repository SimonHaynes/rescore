import numpy as np

from rescore.transcriber import score_values
from rescore.transcriber.score_clock import DIV


def note(start=0.0, pitch=60, end=None, **overrides):
    item = {
        "start": float(start),
        "end": float(start + 0.2 if end is None else end),
        "quiet": float(start + 0.2 if end is None else end),
        "release": float(start + 0.2 if end is None else end),
        "silent": float(start + 0.2 if end is None else end),
        "pitch": pitch,
        "odds": 0.9,
    }
    item.update(overrides)
    return item


def test_value_feature_dimensions_are_finite_and_candidate_order_is_stable():
    notes = [note(0.5, 60), note(1.0, 64)]
    ticks = np.array([24, 48])
    evidence = score_values.ValueEvidence(notes, np.arange(10.0), ticks)
    plain = evidence.features(np.array([0, 1]), context=False)
    contextual = evidence.features(np.array([0, 1]), context=True)

    assert plain.shape == (2 * len(score_values.VALUES), 23)
    assert contextual.shape == (2 * len(score_values.VALUES), 53)
    assert np.isfinite(plain).all()
    assert np.isfinite(contextual).all()
    assert np.array_equal(plain[:len(score_values.VALUES), 0], score_values.VALUES)


def test_following_reattack_and_nearby_pitch_gap_evidence_are_available():
    notes = [note(1, 60), note(4, 62)]
    ticks = np.array([48, 192])
    evidence = score_values.ValueEvidence(notes, np.arange(12.0), ticks)
    features = evidence.features(np.array([0, 1]))
    rows = features.reshape(2, len(score_values.VALUES), -1)

    # For the first note, candidate duration 144 ends at the later nearby pitch.
    at_nearby_reattack = np.flatnonzero(score_values.VALUES == 144)[0]
    row = rows[0, at_nearby_reattack]
    assert row[23] > 0  # other onset mass at candidate end
    assert row[25] > 0  # nearby-pitch weight at candidate end
    assert row[37] == 144  # nearest next nearby-pitch attack gap
    # The second note sees the earlier nearby-pitch attack as previous evidence.
    assert rows[1, 0, 41] == 144


def test_gap_evidence_does_not_vote_for_the_candidate_itself():
    evidence = score_values.ValueEvidence([note(1, 60)], np.arange(10.0), np.array([48]))
    features = evidence.features(np.array([0]))
    row = features[0]
    assert np.all(row[23:26] == 0)
    # Six next/previous same-pitch, nearby-pitch and ensemble gaps all use the
    # sentinel distance when no other attack exists.
    assert np.array_equal(row[[29, 33, 37, 41, 45, 49]], np.full(6, 480))


def test_empty_probabilities_and_batched_probability_shape(monkeypatch):
    empty = score_values.probabilities([], np.arange(3.0), np.array([], int), {})
    assert empty.shape == (0, len(score_values.VALUES))
    assert np.isfinite(empty).all()

    monkeypatch.setattr(
        score_values,
        "tree_scores",
        lambda features, params: np.full(len(features), 0.625, dtype=float),
    )
    notes = [note(0.5, 60), note(1.0, 62)]
    probs = score_values.probabilities(notes, np.arange(10.0), np.array([24, 48]), {})
    assert probs.shape == (2, len(score_values.VALUES))
    assert np.isfinite(probs).all()
    assert np.all((0 <= probs) & (probs <= 1))


def test_chosen_values_clip_to_score_end_even_when_nothing_fits():
    ticks = np.array([0, 90, 99])
    probabilities = np.broadcast_to(score_values.VALUES, (3, len(score_values.VALUES))).copy()
    chosen = score_values.choose(ticks, probabilities, total=100)
    assert np.array_equal(chosen, np.array([96, 9, 1]))
    assert np.all(ticks + chosen <= 100)
