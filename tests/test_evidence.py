import numpy as np
import pytest

from rescore.transcriber.evidence import posterior, select


def test_posterior_moves_toward_half_as_covariance_increases():
    features = np.array([[1.0]])
    params = {
        "mean": np.array([0.0]),
        "scale": np.array([1.0]),
        "coef": np.array([0.0, 4.0]),
        "cov": np.zeros((2, 2)),
    }
    certain = posterior(features, params)[0]
    params["cov"] = np.eye(2) * 4
    uncertain = posterior(features, params)[0]
    assert 0.5 < uncertain < certain < 1.0


def test_select_suppresses_duplicates_and_keeps_supported_repeat():
    t = np.array([10, 11, 18])
    j = np.array([20, 20, 20])
    features = np.zeros((3, 6))
    window = np.zeros((3, 7))
    window[:, 3] = 0.9
    trees = np.array([0.8, 0.7, 0.8])
    bayes = np.array([0.8, 0.7, 0.8])
    result = select(t, j, features, window, trees, bayes, 30)
    assert result[10, 20] > 0
    assert result[11, 20] == 0
    assert result[18, 20] > 0


def test_select_clips_to_legal_frames_and_rejects_zero_scores():
    t = np.array([0, 9])
    j = np.array([5, 6])
    features = np.zeros((2, 6))
    window = np.zeros((2, 7))
    window[:, 3] = 1.0
    result = select(t, j, features, window, np.ones(2), np.ones(2), 10)
    assert result[0, 5] > 0
    assert result[9, 6] > 0
    assert np.count_nonzero(result) == 2
    rejected = select(
        t, j, features, np.zeros_like(window), np.zeros(2), np.zeros(2), 10
    )
    assert not rejected.any()


def test_transients_finite_shape_on_odd_sizes():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rescore.transcriber.transients import transients

    for size in (1, 512, 512 * 512 + 1):
        result = transients(np.zeros(size, dtype=np.float32))
        assert result.shape == ((size + 511) // 512, 76, 14)
        assert np.isfinite(result).all()


def test_regular_neighbours_recover_a_weak_repeat_only_if_already_sounding():
    t = np.array([5, 15, 25])
    j = np.array([20, 20, 20])
    f = np.zeros((3, 6))
    strength = np.array([0.9, 0.23, 0.9])
    windows = np.zeros((3, 7))
    windows[:, 3] = strength
    assert not select(t, j, f, windows, strength, strength, 32)[15, 20]
    f[:, 5] = 0.95
    assert not select(t, j, f, windows, strength, strength, 32, pulse_weight=0)[15, 20]
    assert select(t, j, f, windows, strength, strength, 32)[15, 20] > 0
    j[-1] = 21
    assert not select(t, j, f, windows, strength, strength, 32)[15, 20]


def test_window_timing_can_move_a_candidate_away_from_the_original_peak():
    t = np.array([5])
    j = np.array([60])
    scores = np.array([[0.0, 0.0, 0.0, 0.25, 0.75, 0.95, 0.5]])
    refined = select(t, j, np.zeros((1, 6)), scores, np.ones(1), np.ones(1), 16)
    assert np.argwhere(refined).tolist() == [[7, 60]]


def test_silence_yields_no_attack_candidates():
    from rescore.transcriber.evidence import candidates

    t, j, f = candidates(
        np.zeros((12, 76, 28)), np.zeros((12, 76, 8)), np.zeros((12, 76, 14))
    )
    assert not len(t) and not len(j) and f.shape == (0, 86)
