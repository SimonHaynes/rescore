import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np

import benchmarks.written_beats as written_beats


def test_get_resumes_only_intact_matching_cache(tmp_path, monkeypatch):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"original audio")
    digest = hashlib.sha256(audio.read_bytes()).hexdigest()
    corpus = tmp_path / "corpus.json"
    row = {
        "id": "clip",
        "audio": str(audio),
        "audio_sha256": digest,
        "seconds": 8.0,
        "split": "dev",
    }
    corpus.write_text(json.dumps({"recordings": [row]}))
    model_calls = []

    class FakeModel:
        def __init__(self):
            model_calls.append("load")

        def __call__(self, audio_data, rate):
            return np.array([0.0, 0.5, 1.0, 1.5]), np.array([0.0, 2.0])

    # This tests the cache with a fake tracker. Keep the optional audio stack
    # out of the test and leave the process-wide PyTorch thread count alone.
    monkeypatch.setitem(sys.modules, "beat_this.inference", SimpleNamespace(Audio2Beats=FakeModel))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setattr(written_beats, "_version", lambda: {"model_sha256": "test"})
    monkeypatch.setattr(written_beats, "decode", lambda path: np.zeros(100))
    monkeypatch.setattr(written_beats, "predict", lambda audio_data: (np.zeros((10, 4)), np.zeros((10, 4))))
    monkeypatch.setattr(written_beats, "grid", lambda *args, **kwargs: (np.array([0.0, 0.5, 1.0, 1.5, 2.0]), 4))

    dest = tmp_path / "beats"
    assert written_beats.get(corpus, dest, resume=True) == {"total": 1, "written": 1, "resumed": 0}
    result = json.loads((dest / "clip.json").read_text())
    assert set(result) == {"id", "audio_sha256", "beats", "meter", "raw_beats", "raw_downbeats", "bpm", "tracker", "version"}
    assert result["tracker"] == "model" and result["bpm"] == 120
    assert written_beats.get(corpus, dest, resume=True) == {"total": 1, "written": 0, "resumed": 1}

    audio.write_bytes(b"changed audio")
    row["audio_sha256"] = hashlib.sha256(audio.read_bytes()).hexdigest()
    corpus.write_text(json.dumps({"recordings": [row]}))
    assert written_beats.get(corpus, dest, resume=True) == {"total": 1, "written": 1, "resumed": 0}
    assert len(model_calls) == 3
