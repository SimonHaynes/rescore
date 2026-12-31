import numpy as np

from rescore.transcriber.onset_fusion import corrected, detect, proposals
from rescore.transcriber.orchestral import STEP


def test_secondary_player_and_repeated_pitch_starts():
    maps = np.zeros((50, 76, 6), dtype=np.float32)
    maps[0:2, 4, 0] = 0.8
    maps[10, 4, 0] = 0.6
    maps[10, 4, 3] = 0.7
    maps[49, 4, 3] = 0.5
    x = np.zeros((43, 76, 28), dtype=np.float32)
    t, p, f = proposals(maps, x)
    np.testing.assert_array_equal(t, [0, 10, 49])
    np.testing.assert_array_equal(p, [4, 4, 4])
    np.testing.assert_allclose(f[:, 0], [0.8, 0.7, 0.5])
    params = {
        "trees": [],
        "intercept": 0.0,
        "coef": np.zeros(f.shape[1]),
        "bias": 0.5,
        "threshold": 0.45,
    }
    score = detect(maps, x, params)
    assert np.flatnonzero(score[:, 4]).tolist() == [0, round(0.21 / STEP), 42]
    assert not detect(maps, x, {**params, "threshold": 0.55}).any()
    assert not detect(np.zeros_like(maps), x, params).any()


def test_corrected_coincident_pitch_uses_one_event():
    t = np.array([5, 6])
    p = np.array([60, 60])
    x = np.array([[0.5], [-0.5]])
    params = {"trees": [], "intercept": 0.0, "coef": np.ones(1), "bias": 0.0}
    result = corrected(t, p, x, params, 20)
    assert np.count_nonzero(result) == 1
    assert result[round(0.11 / STEP), 60] == 0.5
