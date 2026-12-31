"""Pitch evidence for melody tracking in dense mixtures."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from .audio import HOP, RATE


def harmonic_salience(audio, frames):
    """Vote for fundamentals from local spectral peaks, on the Basic Pitch grid."""
    window = 2048
    fft_size = 4096
    step = HOP * 2
    padded = np.pad(audio, window // 2)
    blocks = np.lib.stride_tricks.sliding_window_view(padded, window)[::step]
    result = np.zeros((len(blocks), 109), dtype=np.float32)
    taper = np.hanning(window).astype(np.float32)
    for start in range(0, len(blocks), 256):
        mag = np.abs(rfft(blocks[start : start + 256] * taper, n=fft_size))
        # Interpolate each peak in log magnitude to avoid rounding low notes to FFT bins.
        mid = mag[:, 1:-1]
        rows, k = np.where(
            (mid > mag[:, :-2])
            & (mid >= mag[:, 2:])
            & (mid > mag.max(axis=1, keepdims=True) * 0.018)
        )
        k += 1
        a, b, c = [np.log(mag[rows, k + delta] + 1e-10) for delta in (-1, 0, 1)]
        freq = (k + 0.5 * (a - c) / np.minimum(a + c - 2 * b, -1e-6)) * RATE / fft_size
        height = mag[rows, k] ** 0.75 * np.minimum(1, freq / 700) ** 0.95
        for h in range(1, 11):
            position = 69 + 12 * np.log2(freq / (440 * h))
            nearest = position.round().astype(int)
            use = (nearest >= 28) & (nearest < 100)
            weight = (
                height * (0.80 ** (h - 1)) * np.cos((position - nearest) * 2.25) ** 2
            )
            np.add.at(result, (rows[use] + start, nearest[use]), weight[use])
    smooth = gaussian_filter1d(result, 1.3, axis=0)
    smooth /= np.maximum(smooth.max(axis=1, keepdims=True), 1e-6)
    return smooth.repeat(2, axis=0)[:frames]


def foreground(harmonics, strength, attacks):
    """Combine harmonic and neural evidence, discount persistent backing tones."""
    pitches = np.arange(strength.shape[1])
    # Bias towards melodic registers only in a mixture. A solo low instrument
    # should not lose its fundamental to one of its own harmonics.
    weight = np.interp(
        pitches,
        [0, 39, 50, 60, 68, 72, 79, 84, 90, 100],
        [0.1, 0.15, 0.35, 0.73, 1, 1.1, 1.2, 1.18, 0.82, 0.2],
    )
    evidence = harmonics * np.sqrt(0.3 + strength) * weight
    # Track *changes* in the foreground. A pedal or a sustained pad should
    # gradually become background. Never completely subtract a held note.
    evidence /= np.maximum(0.1, evidence.max(axis=1, keepdims=True))
    floor = gaussian_filter1d(evidence, 32, axis=0, mode="reflect")
    emission = evidence - 0.58 * floor + 0.12 * np.maximum(attacks - 0.4, 0)
    # The harmonic vote is relative even in silence. Use the neural detector
    # for absolute activity and for sparse/isolated instruments.
    activity = strength.max(axis=1)
    sparse = (strength > 0.27).sum(axis=1) <= 1
    emission[sparse] = strength[sparse] * 1.4
    emission[:, 0] = np.where(activity < 0.23, 1.2, 0.21)
    distance = abs(pitches[:, None] - pitches)
    penalty = 0.16 * (distance > 0) + 0.033 * np.minimum(distance, 20)
    penalty[0, :] = penalty[:, 0] = 0.37
    penalty[0, 0] = 0
    return emission, penalty
