import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from rescore.transcriber import conductor, pretrained
from rescore.transcriber.conductor import Conductor, load_net, predict, save_state
from rescore.transcriber.networks import _predict


def test_conductor_inputs_ignores_bsed_fitted_channels():
    rng = np.random.default_rng(3)
    original = rng.random((9, 4, 28), dtype=np.float32)
    flux = rng.random((9, 4, 14), dtype=np.float32)
    actual = conductor.inputs(original, flux)
    original[:, :, [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 24, 25, 26, 27]] = 0
    np.testing.assert_array_equal(actual, conductor.inputs(original, flux))


def test_dettato_alignment_interpolates_and_clamps_edges():
    maps = np.arange(4 * 2 * 1, dtype=np.float32).reshape(4, 2, 1)
    old_step = pretrained.STEP
    pretrained.STEP = 0.03
    try:
        aligned = pretrained.align(maps, 5)
    finally:
        pretrained.STEP = old_step
    np.testing.assert_allclose(aligned[:, 0, 0], [0, 3, 6, 6, 6])


@pytest.fixture(autouse=True)
def _one_thread():
    prior = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prior)


def test_conductor_state_round_trip_and_finite_output():
    torch.manual_seed(4)
    model = Conductor(n_inputs=34, c=8).eval()
    restored = load_net(save_state(model))
    x = np.random.default_rng(4).normal(size=(7, 5, 34)).astype(np.float32)
    with torch.inference_mode():
        expected = model(torch.from_numpy(x[None])).numpy()
        actual = restored(torch.from_numpy(x[None])).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert np.isfinite(actual).all()


def test_chunked_prediction_matches_direct_inference():
    torch.manual_seed(5)
    model = Conductor(n_inputs=28, c=8).eval()
    x = np.random.default_rng(5).normal(size=(535, 7, 28)).astype(np.float32)
    chunked = _predict(model, x, context=38)
    with torch.inference_mode():
        direct = model(torch.from_numpy(x[None]))[0].numpy()
    np.testing.assert_allclose(chunked, direct, rtol=1e-5, atol=1e-6)
    assert np.isfinite(predict([model], x)).all()


def test_transfer_ensemble_package_matches_inference(tmp_path):
    pytest.importorskip("sklearn")
    from benchmarks.conductor_eval import package

    torch.manual_seed(8)
    models = [Conductor(34, c=8).eval() for _ in range(2)]
    path = tmp_path / "test.safetensors"
    package(models, 0.43, path)
    restored, threshold = conductor.load(path)
    assert len(restored) == 2 and threshold == 0.43
    x = np.random.default_rng(8).normal(size=(50, 76, 34)).astype(np.float32)
    np.testing.assert_allclose(predict(models, x), predict(restored, x), atol=1e-6)


def test_calibrated_ensemble_selects_repeated_pitch_once_per_peak():
    y = np.zeros((25, 76, 7), dtype=np.float32)
    y[:, 0, 2] = 1
    y[[3, 4, 12, 21], 0, 0:2] = np.array([0.91, 0.82, 0.48, 0.3])[:, None]
    assert np.flatnonzero(conductor.detect(y, 0.45)[:, 0]).tolist() == [3, 12]


def test_recording_cache_is_specific_to_audio_and_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(pretrained, "CACHE", tmp_path)
    files = [tmp_path / "config.json", tmp_path / "weights"]
    for file in files:
        file.write_bytes(b"first")
    calls = []
    monkeypatch.setattr(pretrained, "assets", lambda: files)

    class Net:
        def run(self, mono, hop_frac, batch):
            calls.append(mono)
            frames = int(np.ceil(len(mono) / 320))
            maps = {
                head: np.full((frames, 88), 0.77, np.float32)
                for head in pretrained.HEADS
            }
            return maps, None

    monkeypatch.setattr(pretrained, "load", lambda files: Net())
    signal = np.arange(44100, dtype=np.float32)
    first = pretrained.cached_maps(signal)
    np.testing.assert_array_equal(first, pretrained.cached_maps(signal.copy()))
    assert len(calls) == 1
    pretrained.cached_maps(signal + 1)
    files[1].write_bytes(b"other")
    pretrained.cached_maps(signal)
    assert len(calls) == 3


def test_offline_detection_requires_both_files(tmp_path, monkeypatch):
    monkeypatch.setenv("DETTATO_WEIGHTS", str(tmp_path))
    monkeypatch.setattr(pretrained.importlib.util, "find_spec", lambda name: True)
    root = tmp_path / "dettato"
    root.mkdir()
    (root / "config.json").touch()
    assert not pretrained.ready()
    (root / "model.safetensors").touch()
    assert pretrained.ready()
