"""Fit competing harmonic spectra to a mixture and extract pitch-guided audio."""

from functools import lru_cache

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import hann
from scipy.sparse import csr_matrix

from .audio import HOP, RATE
from .orchestral import PART_PITCHES, STEP

SIZE = 4096
STRIDE = 2 * HOP
WINDOW = hann(SIZE, sym=False).astype(np.float32)


@lru_cache(maxsize=1)
def _dictionary():
    """Two spectral envelopes per pitch allow for darker and brighter voices."""
    f = np.arange(SIZE // 2 + 1, dtype=np.float32) * RATE / SIZE
    basis = []
    for p in PART_PITCHES:
        harmonics = np.arange(1, 13)
        hz = 440 * 2 ** ((p - 69) / 12) * harmonics
        # Allow for both the analysis window and tuning/vibrato.
        sigma = np.hypot(4.2, 0.013 * hz)
        peaks = np.exp(-0.5 * ((f[None, :] - hz[:, None]) / sigma[:, None]) ** 2)
        for slope in (1.35, 0.45):
            envelope = harmonics**-slope
            if slope < 1:
                envelope[0] *= 0.42
            template = envelope @ peaks
            template[template < 0.002] = 0
            basis.append(template / np.linalg.norm(template))
    basis = np.array(basis, dtype=np.float32)
    return csr_matrix(basis), basis @ basis.T


def _blocks(audio):
    padded = np.pad(audio, SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::STRIDE]
    n = (len(audio) + STRIDE - 1) // STRIDE
    for start in range(0, n, 256):
        s = slice(start, min(start + 256, n))
        yield s, rfft(frames[s] * WINDOW)


def _fit(mag, prior):
    """Nonnegative spectral fit. Each update discounts shared partials."""
    basis, gram = _dictionary()
    corr = (basis @ mag.T).T
    gains = corr * np.repeat(0.05 + prior, 2, axis=1)
    floor = 0.008 * corr.max(axis=1, keepdims=True) + 1e-8
    for _ in range(7):
        gains *= corr / (gains @ gram + floor)
    return gains, corr


def competition(audio, prior):
    """Relative contribution and fraction of harmonic evidence left after competition."""
    features = []
    for s, spec in _blocks(audio):
        gains, corr = _fit(abs(spec), prior[s])
        level = gains.reshape(len(gains), -1, 2).sum(axis=2)
        match = corr.reshape(len(gains), -1, 2).max(axis=2)
        ratio = level / (match + 0.01 * match.max(axis=1, keepdims=True) + 1e-8)
        rel = level / (level.max(axis=1, keepdims=True) + 1e-8)
        features.append(np.stack([rel, ratio], axis=-1))
    return np.vstack(features)


def _activity(sheet, label, n):
    """Expand score ticks into a soft pitch guide on the original recording clock."""
    from ..score.sheet import DIV

    beats = sheet["beats"]
    grid = np.arange(len(beats)) * DIV
    active = np.zeros((n, len(PART_PITCHES)), np.float32)
    for i, bar in enumerate(sheet["bars"]):
        for t, d, p in bar.get(label, []):
            if p not in PART_PITCHES:
                continue
            tick = i * sheet["meter"] * DIV + t
            a, b = np.rint(np.interp([tick, tick + d], grid, beats) / STEP).astype(int)
            active[max(0, a) : max(0, b), p - 24] = 1
    return gaussian_filter1d(active, 1.8, axis=0)


def isolate(audio, sheet, voice):
    """Keep original phase and share each partial with the other competing pitches."""
    if voice not in ("melody", "bass", "response", "accompaniment"):
        raise ValueError("Unknown isolation voice")
    label = "melody" if voice == "accompaniment" else voice
    n = (len(audio) + STRIDE - 1) // STRIDE
    target = _activity(sheet, label, n)
    if not target.any():
        raise ValueError(f"No {label} notes in the recording")
    other = np.maximum.reduce(
        [_activity(sheet, k, n) for k in ("bass", "response", "melody") if k != label]
    )
    basis, _ = _dictionary()
    signal = np.zeros(len(audio) + SIZE, np.float32)
    norm = np.zeros_like(signal)
    for s, spec in _blocks(audio):
        mag = abs(spec)
        gains, _ = _fit(mag, np.maximum(target[s], other[s]) + 0.08)
        share = target[s] / np.maximum(1, target[s] + other[s])
        wanted = (basis.T @ (gains * np.repeat(share, 2, axis=1)).T).T
        total = (basis.T @ gains.T).T
        # Leave diffuse noise and unexplained energy with the residual.
        mask = wanted / (total + 0.15 * np.maximum(mag - total, 0) + 1e-8)
        block = irfft(spec * mask) * WINDOW
        for frame, row in enumerate(block, s.start):
            i = frame * STRIDE
            signal[i : i + SIZE] += row
            norm[i : i + SIZE] += WINDOW**2
    window = slice(SIZE // 2, SIZE // 2 + len(audio))
    stem = signal[window] / norm[window]
    return audio - stem if voice == "accompaniment" else stem


def predictors(cnn, bp, on, c=None):
    """Time context for distinguishing note tails from continuing excitation."""
    from scipy.special import logit

    arrays = [logit(cnn.clip(0.002, 0.998)), cnn, bp, on]
    if c is not None:
        arrays.extend([np.sqrt(c[:, :, 0]), c[:, :, 1]])
    x = np.stack(arrays, axis=-1)
    # Keep past and future separate: many low notes ring beyond their release.
    frames = np.arange(len(cnn))
    shifts = [x[(frames + k).clip(0, len(x) - 1)] for k in (-8, -3, 3, 8)]
    return np.concatenate([x, *shifts], axis=-1)


def calibrated(cnn, bp, on, c, coefficients):
    from scipy.special import expit

    x = predictors(cnn, bp, on, c)
    return expit(x @ coefficients[:-1] + coefficients[-1])
