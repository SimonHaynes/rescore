import numpy as np

from rescore.transcriber import progression
from rescore.transcriber.chords import STATES, N

CADENCE = [0, 0, 5, 5, 7, 7, 0, 0]  # I IV V I as major triads


def corpus():
    downs = np.tile([1, 0], 32)
    return [
        (np.array([(r + k) % 12 for r in CADENCE * 8]), downs, np.full(64, k))
        for k in range(12)
    ]


def test_moves_are_shared_between_keys_and_normalised():
    model = progression.fit(corpus(), backoff=1.0)
    assert np.allclose(model.move.sum(1), 1) and np.allclose(np.diag(model.move), 0)
    assert model.move[7].argmax() == 0 and model.move[0].argmax() == 5
    assert model.change[0, 1] > model.change[0, 0]


def test_progression_settles_an_ambiguous_chord_and_finds_the_key():
    model = progression.fit(corpus(), backoff=1.0)
    truth = np.array([(r + 2) % 12 for r in CADENCE * 2])
    evidence = np.full((16, STATES), 0.1 / STATES)
    evidence[np.arange(16), truth] = 0.9
    evidence[4:6] = 0.1 / STATES
    evidence[4:6, [9, 1]] = 0.42, 0.48  # A major or, slightly preferred, C sharp
    after, keys = progression.combine(model, evidence, np.tile([1, 0], 8))
    assert np.allclose(after.sum(1), 1) and np.allclose(keys.sum(1), 1)
    assert (after.argmax(1) == truth).all()
    assert (keys.argmax(1) == 2).all()


def test_clear_evidence_survives_an_unusual_move():
    model = progression.fit(corpus(), backoff=1.0)
    evidence = np.full((8, STATES), 0.001 / STATES)
    truth = np.array([0, 0, 13, 13, 0, 0, 0, 0])
    evidence[np.arange(8), truth] = 0.999
    after, _ = progression.combine(model, evidence, np.tile([1, 0], 4))
    assert (after.argmax(1) == truth).all()


def test_combining_transposes_with_the_evidence():
    model = progression.fit(corpus(), backoff=1.0)
    evidence = np.random.default_rng(0).dirichlet(np.ones(STATES), 10)
    index = progression.transpose(np.arange(STATES), 5)
    moved = np.zeros_like(evidence)
    moved[:, index] = evidence
    downs = np.tile([1, 0], 5)
    a = progression.combine(model, evidence, downs)[0]
    b = progression.combine(model, moved, downs)[0]
    assert np.allclose(a, b[:, index])
    assert progression.transpose([N], 3)[0] == N


def test_a_second_opinion_uses_neighbours_and_blending_can_ignore_it():
    from rescore.transcriber.chords import TONES

    model = progression.fit(corpus(), backoff=1.0)
    truth = np.array(CADENCE * 2)
    sound = np.concatenate([TONES[truth] / 3, np.eye(12, dtype=np.float32)[truth]], 1)
    sound[5] = 0
    sound[5, [7, 2, 11, 4]] = 0.25  # G major with a stray E, and no bass
    after, _ = progression.second_opinion(model, sound, np.tile([1, 0], 8))
    assert (after.argmax(1) == truth).all()
    flat = np.full((16, STATES), 1 / STATES)
    assert np.allclose(progression.blend(flat, after, 0.0), flat)
    assert (progression.blend(flat, after, 0.3).argmax(1) == truth).all()
