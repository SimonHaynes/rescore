import numpy as np
import pytest
import soundfile as sf

from rescore.transcriber.score_stereo import FEATURE_COUNT, spatial


def tone(rate, frequency=440.0, duration=2.0, amplitude=0.5, channels=1, phase=0.0):
    times = np.arange(round(rate * duration)) / rate
    signal = amplitude * np.sin(2 * np.pi * frequency * times + phase)
    if channels == 1:
        return signal.astype(np.float32)
    return np.column_stack([signal] * channels).astype(np.float32)


def write(path, audio, rate):
    sf.write(path, audio, rate, subtype="FLOAT")
    return path


def test_mono_spectral_features_are_finite_bounded_and_note_ordered(tmp_path):
    rate = 44100
    path = write(tmp_path / "tones.wav", tone(rate, 440, 2.0), rate)
    notes = [
        {"start": 1.0, "end": 1.75, "pitch": 69},
        {"start": 0.1, "end": 0.8, "pitch": 69},
    ]
    features = spatial(path, notes)
    separately = spatial(path, [notes[1], notes[0]])

    assert features.shape == (2, FEATURE_COUNT)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()
    assert np.all(np.abs(features[:, 16:24]) <= 1.0)
    assert np.all((0 <= features[:, 24:32]) & (features[:, 24:32] <= 1))
    assert np.allclose(features, separately[::-1])
    assert np.allclose(features[:, 16:32], 0.0, atol=1e-6)
    assert features[0, 0] > 0.8  # the fundamental dominates a pure tone


def test_stereo_side_swap_reverses_balance_and_preserves_side_energy(tmp_path):
    rate = 22050
    left_only = np.column_stack([tone(rate, channels=1), np.zeros(rate * 2, np.float32)])
    right_only = left_only[:, ::-1].copy()
    left_path = write(tmp_path / "left.wav", left_only, rate)
    right_path = write(tmp_path / "right.wav", right_only, rate)
    notes = [{"start": 0.2, "end": 1.7, "pitch": 69}]

    left = spatial(left_path, notes)[0]
    right = spatial(right_path, notes)[0]
    assert left.shape == (FEATURE_COUNT,)
    assert np.allclose(left[:16], right[:16], atol=1e-6)
    assert np.allclose(left[16:24], -right[16:24], atol=1e-6)
    assert np.allclose(left[24:32], right[24:32], atol=1e-6)
    assert np.all(left[16:24] > 0.99)
    assert np.all(left[24:32] > 0.25)


def test_mono_equals_dual_mono_and_silence_or_outside_audio_is_finite(tmp_path):
    rate = 22050
    mono = tone(rate, 330, 1.5)
    mono_path = write(tmp_path / "mono.wav", mono, rate)
    stereo_path = write(tmp_path / "dual.wav", np.column_stack([mono, mono]), rate)
    notes = [{"start": 0.1, "end": 1.2, "pitch": 64}]
    assert np.allclose(spatial(mono_path, notes), spatial(stereo_path, notes), atol=1e-6)

    silence_path = write(tmp_path / "silence.wav", np.zeros(rate, np.float32), rate)
    silent = spatial(silence_path, notes)
    outside = spatial(silence_path, [{"start": 4, "end": 5, "pitch": 69}])
    assert np.isfinite(silent).all() and np.allclose(silent, 0)
    assert np.isfinite(outside).all() and np.allclose(outside, 0)
    empty_path = write(tmp_path / "empty.wav", np.zeros((0, 1), np.float32), rate)
    assert np.allclose(spatial(empty_path, notes), 0)


def test_local_snippet_offset_matches_equivalent_standalone_audio(tmp_path):
    rate = 22050
    local = tone(rate, 523.25, 1.0)
    full = np.r_[np.zeros(rate), local, np.zeros(rate)].astype(np.float32)
    local_path = write(tmp_path / "local.wav", local, rate)
    full_path = write(tmp_path / "full.wav", full, rate)
    note = [{"start": 0.15, "end": 0.75, "pitch": 72}]
    assert np.allclose(spatial(local_path, note), spatial(full_path, note, offset=1.0), atol=1e-5)


def test_empty_notes_clipping_and_unsupported_inputs(tmp_path):
    assert spatial(tmp_path / "missing.wav", []).shape == (0, FEATURE_COUNT)
    low_rate = write(tmp_path / "low.wav", np.zeros(4000, np.float32), 2000)
    with pytest.raises(ValueError, match="sample rate"):
        spatial(low_rate, [{"start": 0, "end": 0.2, "pitch": 60}])
    multichannel = write(
        tmp_path / "multi.wav", np.zeros((22050, 3), np.float32), 22050
    )
    with pytest.raises(ValueError, match="mono or stereo"):
        spatial(multichannel, [{"start": 0, "end": 0.2, "pitch": 60}])

    with pytest.raises(ValueError, match="offset"):
        spatial(low_rate, [], offset=-1)
    with pytest.raises(ValueError, match="MIDI pitch"):
        spatial(low_rate, [{"start": 0, "end": 0.2, "pitch": 128}])

