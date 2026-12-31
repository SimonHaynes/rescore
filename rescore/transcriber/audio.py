"""Local audio decoding and Basic Pitch frame inference."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import soxr

RATE = 22050
HOP = 256


def decode(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if (
        len(mono) < rate * 0.2
        or not np.isfinite(mono).all()
        or np.max(np.abs(mono)) < 1e-5
    ):
        raise ValueError("Need at least 0.2 seconds of audible audio")
    return soxr.resample(mono, rate, RATE)


def predict(audio):
    """Return pitch and attack strengths indexed by time and concert MIDI number."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    model = ort.InferenceSession(
        str(Path(__file__).parent / "model/nmp.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )
    # Align the stride exactly to the FFT hop. Discard edge frames on both sides.
    stride = 140 * HOP
    padded = np.pad(audio, (16 * HOP, 43844))
    frames = []
    for i in range(0, len(audio), stride):
        block = padded[i : i + 43844].reshape(1, -1, 1)
        note, onset = model.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": block},
        )
        frames.append(np.stack([note[0, 16:156], onset[0, 16:156]]))
    output = np.concatenate(frames, axis=1)[:, : int(np.ceil(len(audio) / HOP))]
    return np.pad(output, ((0, 0), (0, 0), (21, 0)))
