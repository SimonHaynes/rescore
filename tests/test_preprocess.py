import numpy as np

from benchmarks.preprocess import RATE, _fixture, _truth, score


def test_score_matches_pitch_and_onset_once():
    truth = [(1000, 60), (2000, 62)]
    result = score([(1010, 60), (5000, 62), (1990, 61)], truth)
    assert result["events"] == 3
    assert result["truth"] == 2
    assert result["recall"] == 0.5
    assert result["precision"] == 1 / 3


def test_score_empty_is_finite():
    result = score([], [(100, 60)])
    assert np.isfinite(result["f1"])


def test_fixture_timing_is_controlled():
    truth = _truth(_fixture())
    assert truth[0][0] == 0
    assert max(sample for sample, _ in truth) < 16 * RATE


def test_harmonic_and_percussive_components_reconstruct_quiet_audio():
    from benchmarks.preprocess import hpss

    rng = np.random.default_rng(42)
    audio = (1e-5 * rng.normal(size=8193)).astype(np.float32)
    harmonic, percussive = hpss(audio)
    np.testing.assert_allclose(harmonic + percussive, audio, atol=1e-10)
