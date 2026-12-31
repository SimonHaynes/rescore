"""Short-window pitch attacks from spectral growth and phase continuity."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .audio import HOP, RATE
from .orchestral import PART_PITCHES


def transients(audio):
    """Track changing partials at twice the pitch frame rate.

    An established sinusoid advances in phase by a similar amount on successive
    frames. Compare the new complex spectrum with a prediction from that motion.
    """
    size = 2048
    samples = np.pad(audio.astype(np.float32, copy=False), size // 2)
    windows = np.lib.stride_tricks.sliding_window_view(samples, size)[::HOP]
    windows = windows[: (len(audio) + HOP - 1) // HOP]
    taper = np.hanning(size).astype(np.float32)
    hz = 440 * 2 ** ((PART_PITCHES - 69) / 12)
    harmonics = np.rint(hz[:, None] * np.arange(1, 9) * size / RATE).astype(int)
    valid = harmonics <= size // 2
    bins = harmonics.clip(max=size // 2)
    out = []
    for start in range(0, len(windows), 512):
        # Two frames of phase history and one extra frame to align the change.
        indices = np.arange(start - 2, min(start + 512, len(windows)) + 1).clip(
            0, len(windows) - 1
        )
        z = rfft(windows[indices] * taper)
        mag = abs(z)
        unit = z / (mag + 1e-8)
        expected = z[1:-1] * unit[1:-1] * unit[:-2].conj()
        residual = abs(z[2:] - expected)
        growth = np.maximum(mag[2:] - mag[1:-1], 0)
        phase = np.maximum(residual - abs(mag[2:] - mag[1:-1]), 0)
        # Normalise locally in frequency, with a broadband floor for quiet bins.
        amp = mag[2:]
        floor = (
            uniform_filter1d(amp, 41, axis=1) + 0.015 * amp.max(1, keepdims=True) + 1e-6
        )
        fields = []
        for a in (growth, phase):
            strength = np.log1p(maximum_filter1d(a, 3, axis=1) / floor)
            partial = strength[:, bins] * valid
            merged = np.stack(
                [
                    partial[:, :, 0],
                    partial[:, :, 1],
                    partial[:, :, 2:5].mean(2),
                    partial[:, :, 5:].mean(2),
                    partial.mean(2),
                    partial.max(2),
                ],
                axis=-1,
            )
            fields.append(np.maximum(merged[0:-1:2], merged[1::2]))
            global_level = strength[:, :400].mean(1)
            fields.append(
                np.broadcast_to(
                    np.maximum(global_level[0:-1:2], global_level[1::2])[:, None, None],
                    (*fields[0].shape[:2], 1),
                )
            )
        out.append(np.concatenate(fields, axis=-1))
    return np.vstack(out)
