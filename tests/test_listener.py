import numpy as np
import pytest

torch = pytest.importorskip("torch")
from rescore.transcriber import listener


def test_fixed_budget_replaces_weak_proposals_and_preserves_count():
    pytest.importorskip("sklearn")
    from benchmarks.listener_eval import fixed_budget

    direct = np.zeros((12, 2))
    direct[9, 1] = 0.6
    mask = fixed_budget(
        np.array([0, 1]), np.array([0, 1]), [0.8, 0.15], direct, direct > 0
    )
    assert mask.sum() == 2 and mask[0, 0] and mask[9, 1]


def test_windows_and_independent_inputs():
    rng = np.random.default_rng(2)
    original = rng.random((11, 3, 28))
    flux = rng.random((11, 3, 14))
    x = listener.inputs(original, flux)
    original[:, :, [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 25, 26, 27]] = 0
    assert np.array_equal(x, listener.inputs(original, flux))
    assert x.shape == (11, 3, 28)
    scores = np.zeros((15, 3))
    scores[[2, 4, 11], 1] = [0.8, 0.6, 0.8]
    assert list(np.where(listener.peaks(scores, 0.5))[0]) == [2, 11]


def test_fusion_does_not_duplicate_an_attack():
    x = np.zeros((18, 3))
    y = x.copy()
    x[5, 1] = 0.8
    y[6, 1] = 0.95
    result = listener.fuse(x, y, y)
    assert np.count_nonzero(result) == 1
