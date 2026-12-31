import numpy as np

from benchmarks.written_activations import _atomic_save, _ordered, _valid, path_for


def test_activation_cache_is_keyed_and_validated(tmp_path):
    row = {"id": "clip", "audio_sha256": "a" * 64}
    model_hash = "b" * 64
    path = path_for(row, tmp_path)
    assert path.name == "a" * 64 + ".npz"

    _atomic_save(path, row, model_hash, np.array([0.1, 0.2]), np.array([-0.1, 0.4]))
    assert _valid(path, row, model_hash)
    assert not _valid(path, row, "c" * 64)

    _atomic_save(path, row, model_hash, np.array([0.1, np.nan]), np.array([-0.1, 0.4]))
    assert not _valid(path, row, model_hash)


def test_activation_processing_order():
    rows = [
        {"split": "transfer", "id": "long", "seconds": 9.0},
        {"split": "regression", "id": "reg", "seconds": 3.0},
        {"split": "auxiliary", "id": "aux", "seconds": 60.0},
        {"split": "train", "id": "train", "seconds": 3.0},
        {"split": "dev", "id": "dev", "seconds": 3.0},
        {"split": "transfer", "id": "short", "seconds": 2.0},
    ]
    assert [row["id"] for row in _ordered(rows)] == ["dev", "train", "aux", "reg", "short", "long"]
