import json

import numpy as np
import soundfile as sf

from benchmarks import channel_audit


def test_side_mid_and_block_boundaries(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    monkeypatch.setattr(channel_audit, "BLOCK_FRAMES", 3)
    x = np.array([0.25, -0.25, 0.25, -0.25])
    y = np.array([0.125, 0.125, -0.125, -0.125])
    sf.write(path, np.column_stack([x + y, x - y]), 48000)
    row = channel_audit.audit(path)
    assert row["frames"] == 4
    assert np.isclose(row["side_mid_rms_db"], 20 * np.log10(0.5))
    assert np.isclose(row["lr_correlation"], 0.6)


def test_no_spatial_information(tmp_path):
    path = tmp_path / "input.wav"
    x = np.array([0.25, -0.25])
    for data in [
        x,
        np.column_stack([x, x]),
        np.column_stack([x, -x]),
        np.zeros((2, 2)),
    ]:
        sf.write(path, data, 44100)
        row = channel_audit.audit(path)
        assert row["side_mid_rms_db"] is None
        json.dumps(row, allow_nan=False)
