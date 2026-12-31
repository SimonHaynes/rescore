import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from rescore.transcriber.articulation import ArticulationNet, events, peaks, predict
from rescore.transcriber.orchestral import PART_PITCHES


def test_repeated_attacks_on_held_pitch_split_events():
    prior = np.zeros((24, 76), dtype=np.float32)
    prior[:, 60 - 24] = 0.9
    pred = np.zeros((24, 76, 8), dtype=np.float32)
    pred[3, 60 - 24, 3] = 0.99
    pred[15, 60 - 24, 4] = 0.99
    pred[3:5, 60 - 24, 0] = 0.99
    pred[15:17, 60 - 24, 0] = 0.99
    pred[[3, 15], 70 - 24, 3] = 0.99
    pred[3:5, 70 - 24, 0] = 0.2
    pred[15:17, 70 - 24, 0] = 0.2
    attacks = peaks(pred, prior)
    assert attacks[:, 60 - 24].nonzero()[0].tolist() == [3, 15]
    assert not attacks[:, 70 - 24].any()
    active = prior.copy()
    result = events(pred, active, attacks, duration=1.0)
    pitch_events = [event for event in result if event[2] == 60]
    assert len(pitch_events) == 2
    assert pitch_events[0][1] == pitch_events[1][0]


def test_two_frame_flat_peak_registers_once():
    pred = np.zeros((20, 76, 8), dtype=np.float32)
    prior = np.zeros((20, 76), dtype=np.float32)
    j = 60 - 24
    prior[:, j] = 0.9
    pred[7:9, j, 3] = 0.99
    pred[7:9, j, 0] = 0.99
    assert peaks(pred, prior)[:, j].nonzero()[0].tolist() == [7]


def test_no_hits_returns_no_events():
    pred = np.zeros((12, 76, 8), dtype=np.float32)
    active = np.zeros((12, 76), dtype=np.float32)
    attacks = np.zeros((12, 76), dtype=bool)
    assert events(pred, active, attacks, duration=1.0) == []


def test_chunked_inference_matches_full_network_on_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = ArticulationNet().eval()
    x = (
        np.random.default_rng(17)
        .normal(size=(530, len(PART_PITCHES), 28))
        .astype(np.float32)
    )
    chunked = predict(model, x)
    with torch.inference_mode():
        full = torch.sigmoid(model(torch.from_numpy(x[None]))[0]).numpy()
    np.testing.assert_allclose(chunked, full, rtol=1e-5, atol=1e-6)
