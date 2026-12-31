import hashlib

import pytest

from rescore.transcriber import written

EXPECTED_SHA256 = "0a865d2bc68fe6be811aa50a0646b0e1f395cfe237704606ea1f0b1645e80e65"
EXPECTED_CONFIG = {
    "version": 1,  # Archive format. The selected research checkpoint is v13.
    "classifier": "instrument-context-dev-19-8",
    "continuity": 0.25,
    "doubling": 0.38,
    "neural_weight": 0.65,
    "grid": "simple",
    "adaptive": True,
    "phrasing": True,
    "coherent": True,
    "reconsider": True,
    "pickup": True,
}


def test_bundled_written_weights_are_cwd_independent_and_expected(
    tmp_path, monkeypatch
):
    weights = written.WEIGHTS
    assert weights.is_absolute()
    assert weights.is_file()

    monkeypatch.chdir(tmp_path)
    assert written.WEIGHTS == weights
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == EXPECTED_SHA256
    models = written.load()
    assert EXPECTED_CONFIG.items() <= models["config"].items()
    assert models["config"]["neural_weight"] == float(models["parts"]["neural_weight"])


def test_explicit_missing_written_weights_do_not_fall_back(tmp_path):
    missing = tmp_path / "missing-override.npz"

    with pytest.raises(ValueError, match="Missing") as error:
        written.load(missing)

    assert str(missing) in str(error.value)
    assert "written-score.npz" not in str(error.value)
