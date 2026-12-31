import numpy as np
import pytest

from rescore.transcriber import pretrained

SCALE = 1 << 24


def signal(samples):
    # Exact float32 sample positions make joins easy to inspect.
    return np.arange(samples, dtype=np.float32) / SCALE


class FakeNet:
    def __init__(self, fail_call=None):
        self.calls = []
        self.fail_call = fail_call

    def run(self, mono, *, hop_frac, batch):
        assert hop_frac == 0.75
        assert batch == 1
        self.calls.append((round(float(mono[0]) * SCALE), len(mono)))
        if len(self.calls) == self.fail_call:
            raise RuntimeError("deliberate interrupted inference")
        values = mono[::320]
        maps = {
            head: np.repeat((values + i / 100).astype(np.float32)[:, None], 82, axis=1)
            for i, head in enumerate(pretrained.HEADS)
        }
        return maps, None


def test_resume_maps_preserves_context_joins_and_partial_end(tmp_path):
    chunk = 120 * 16000
    margin = 6 * 16000
    mono = signal(chunk * 2 + 3217)
    net = FakeNet()
    result = pretrained._resume_maps(net, mono, tmp_path / "all.npy")

    middle_length = min(len(mono), 2 * chunk + margin) - (chunk - margin)
    assert net.calls == [
        (0, chunk + margin),
        (chunk - margin, middle_length),
        (2 * chunk - margin, len(mono) - (2 * chunk - margin)),
    ]
    assert result.shape == (len(mono[::320]), 76, 6)
    expected = mono[::320, None] + np.arange(6, dtype=np.float32)[None, :] / 100
    np.testing.assert_allclose(result.astype(np.float32)[:, 0, :], expected, atol=2e-4)


def test_resume_maps_skips_completed_blocks_after_failure(tmp_path):
    chunk = 120 * 16000
    margin = 6 * 16000
    mono = signal(chunk * 2 + 3217)
    dest = tmp_path / "resume.npy"
    interrupted = FakeNet(fail_call=2)
    with pytest.raises(RuntimeError, match="interrupted"):
        pretrained._resume_maps(interrupted, mono, dest)
    folder = tmp_path / "resume.blocks"
    assert sorted(p.name for p in folder.glob("*.npy")) == ["0-6000.npy"]

    retry = FakeNet()
    result = pretrained._resume_maps(retry, mono, dest)
    assert retry.calls == [
        (chunk - margin, min(len(mono), 2 * chunk + margin) - (chunk - margin)),
        (2 * chunk - margin, len(mono) - (2 * chunk - margin)),
    ]
    assert result.shape == (len(mono[::320]), 76, 6)


@pytest.mark.parametrize("kind", ["corrupt", "wrong-size", "nonfinite"])
def test_checked_rejects_bad_archives(tmp_path, kind):
    path = tmp_path / "bad.npy"
    if kind == "corrupt":
        path.write_bytes(b"not a numpy archive")
    else:
        shape = (3, 76, 6) if kind == "wrong-size" else (2, 76, 6)
        values = np.zeros(shape, dtype=np.float16)
        if kind == "nonfinite":
            values[0, 0, 0] = np.nan
        np.save(path, values)
    assert pretrained._checked(path, 2) is None


def test_short_cached_maps_hit_skips_model_and_resampling(tmp_path, monkeypatch):
    audio = np.zeros(441, dtype=np.float32)
    path = tmp_path / "cached.npy"
    saved = np.full((1, 76, 6), 0.25, dtype=np.float16)
    np.save(path, saved)
    monkeypatch.setattr(
        pretrained, "assets", lambda: (tmp_path / "config", tmp_path / "weights")
    )
    monkeypatch.setattr(pretrained, "map_path", lambda _audio, _files: path)
    monkeypatch.setattr(
        pretrained.soxr, "resample", lambda *a, **k: pytest.fail("resampled cache hit")
    )
    monkeypatch.setattr(
        pretrained, "load", lambda *_: pytest.fail("loaded model on cache hit")
    )

    result = pretrained.cached_maps(audio)
    assert result.dtype == np.float32
    assert result.shape == (1, 76, 6)
    np.testing.assert_array_equal(result, saved.astype(np.float32))


def test_map_path_changes_with_audio_or_weight_contents(tmp_path, monkeypatch):
    monkeypatch.setattr(pretrained, "CACHE", tmp_path / "cache")
    config, weights = tmp_path / "config.json", tmp_path / "weights.bin"
    config.write_bytes(b"same config")
    weights.write_bytes(b"weights one")
    audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    original = pretrained.map_path(audio, (config, weights))
    assert pretrained.map_path(audio.copy(), (config, weights)) == original
    assert pretrained.map_path(audio + np.float32(0.01), (config, weights)) != original

    weights.write_bytes(b"weights two")
    assert pretrained.map_path(audio, (config, weights)) != original
