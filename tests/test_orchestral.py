"""Regression checks for the orchestral detector without the training datasets."""

import json

import numpy as np
import pytest

from rescore.cli import parser
from rescore.transcriber.orchestral import STEP, contour, on_grid, timed_parts
from rescore.transcriber.lead_sheet import reduce_frames


def test_grid_integration_rests_and_ambiguous_changes():
    path = np.array([0, 60, 62, 62])
    parts = np.zeros((4, 76, 4))
    parts[1:, 36, 0] = 1
    bounds = STEP * np.array([-3, -0.5, 0.5, 2.5, 3.5, 5])
    votes, strength = on_grid((path, None, parts), bounds, 109)
    np.testing.assert_allclose(votes.sum(1), 1)
    np.testing.assert_allclose(votes[:, 0], [1, 1, 0, 0, 1], atol=1e-10)
    np.testing.assert_allclose(votes[2, [60, 62]], [0.5, 0.5])
    np.testing.assert_allclose(strength[:, 60], [0, 0, 1, 1, 0], atol=1e-10)


def test_simultaneous_unisons_and_melody_reattack():
    path = np.full(40, 69)
    parts = np.zeros((40, 76, 4))
    parts[:, 45, :2] = 0.7
    parts[:20, 45, 2] = 0.6
    parts[10:20, 36, [0, 3]] = 0.8
    attacks = np.zeros((80, 109))
    attacks[32, 69] = 0.85
    tracks = timed_parts(path, np.ones(40), parts, attacks, 39.7 * STEP)
    assert len(tracks["pitches"]) == 2
    assert [n[2] for n in tracks["contour"]] == [69, 69]
    assert tracks["contour"][0][1] == tracks["contour"][1][0]
    assert tracks["strings"][0][1] > tracks["woodwinds"][0][1]
    assert tracks["brass"][0][2] == 60
    json.dumps(tracks, allow_nan=False)


def test_detector_uses_contour_and_omits_silent_intervals():
    notes = np.zeros((344, 109))
    notes[:172, [48, 64, 72]] = 0.8
    attacks = np.zeros_like(notes)
    logits = np.zeros((172, 64))
    logits[:, 72 - 36] = 10
    path, confidence = contour(logits, np.zeros((64, 64)), notes, attacks)
    assert (path[:80] == 72).all() and (path[90:] == 0).all()
    parts = np.zeros((172, 76, 4))
    parts[:86, [24, 40, 48], 0] = 0.85
    sheet = reduce_frames(
        "Example",
        notes,
        attacks,
        audio=np.zeros(88200),
        harmonics=notes,
        orchestra=(path, confidence, parts),
        meter=4,
        bpm=120,
        downbeat=0,
    )
    assert sheet["bars"][0]["melody"] == [[0, 16, 72]]
    assert sheet["bars"][0]["bass"][0][-1] == 48
    assert sheet["bars"][0]["response"][0][-1] == 64
    assert len(sheet["detected_parts"]["pitches"]) == 3
    json.dumps(sheet, allow_nan=False)


def test_cli_uses_optional_detector():
    args = parser().parse_args(
        [
            "analyze",
            "a.wav",
            "--detector",
            "orchestral",
            "--weights",
            "weights.safetensors",
            "-o",
            "test.json",
        ]
    )
    assert args.detector == "orchestral" and args.weights.name == "weights.safetensors"


def test_network_context_and_annotation_mask():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from rescore.transcriber.networks import Net, _predict
    from benchmarks.train import melody_labels, transition_costs

    x = np.random.default_rng(3).normal(size=(528, 8, 63)).astype(np.float32)
    model = Net(63).eval()
    with torch.inference_mode():
        full = model(torch.from_numpy(x[None]))[0].numpy()
    np.testing.assert_allclose(_predict(model, x), full, atol=1e-5)
    y = melody_labels(np.arange(5) / 100, np.full(5, 440.0), 4)
    np.testing.assert_array_equal(y, [69, 69, 0, 0])
    transition = transition_costs([(None, np.array([60, 61, 0, 80]), "clip")])
    np.testing.assert_allclose(transition, transition.T)
    assert transition[0, 0] < transition[0, 1] < transition[0, 20]
