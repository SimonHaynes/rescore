"""Estimate a recording-specific harmonic envelope for each guided voice."""

import numpy as np
from scipy.fft import irfft
from scipy.ndimage import maximum_filter1d
from scipy.sparse import csr_matrix

from .audio import RATE
from .harmonics import SIZE, STRIDE, WINDOW, _activity, _blocks, _dictionary
from .orchestral import PART_PITCHES

VOICES = ("melody", "bass", "response")
H = np.arange(1, 13)
FREQ = 440 * 2 ** ((PART_PITCHES - 69) / 12)
BINS = np.rint(FREQ[:, None] * H * SIZE / RATE).astype(int)


def profiles(audio, guide):
    """Use exposed frames with strong partial contrast, discount shared harmonics."""
    rows = [[] for _ in VOICES]
    for s, spec in _blocks(audio):
        mag = abs(spec)
        peak = maximum_filter1d(mag, 3, axis=1)
        local = guide[s]
        pitch = local.argmax(2)
        strength = local.max(2)
        hz = FREQ[pitch, None] * H
        for k in range(3):
            idx = np.flatnonzero(strength[:, k] > 0.8)
            if not len(idx):
                continue
            bins = BINS[pitch[idx, k]]
            levels = peak[idx[:, None], bins.clip(max=SIZE // 2)] * (bins <= SIZE // 2)
            overlap = np.zeros_like(levels, dtype=bool)
            for other in range(3):
                if other == k:
                    continue
                diff = np.min(
                    abs(hz[idx, k, :, None] - hz[idx, other, None, :]), axis=2
                )
                overlap |= (diff < np.maximum(10, hz[idx, k] * 0.02)) & (
                    strength[idx, other, None] > 0.3
                )
            levels[overlap] = np.nan
            norm = np.sqrt(np.nansum(levels**2, axis=1))
            good = (norm > 0.18 * mag[idx].max(1)) & (norm > 1e-6)
            if good.any():
                rows[k].append(levels[good] / norm[good, None])
    default = H**-0.9
    result = []
    for pieces in rows:
        if not pieces:
            result.append(default)
            continue
        matrix = np.vstack(pieces)
        values = []
        for i, col in enumerate(matrix.T):
            clean = col[np.isfinite(col)]
            values.append(
                (np.sum(np.minimum(clean, np.quantile(clean, 0.8))) + 12 * default[i])
                / (len(clean) + 12)
                if len(clean)
                else default[i]
            )
        result.append(np.array(values))
    return np.array(result, dtype=np.float32)


def basis_for(profiles, guide):
    entries = np.argwhere(guide.max(0) > 0.05)
    freq = np.arange(SIZE // 2 + 1) * RATE / SIZE
    basis = []
    for k, p in entries:
        centers = FREQ[p] * H
        sigma = np.hypot(4.2, 0.013 * centers)
        shape = profiles[k] @ np.exp(
            -0.5 * ((freq[None, :] - centers[:, None]) / sigma[:, None]) ** 2
        )
        shape[shape < 0.002] = 0
        basis.append(shape / max(np.linalg.norm(shape), 1e-8))
    return csr_matrix(np.array(basis, dtype=np.float32)), entries.T


def isolate(audio, sheet, voice):
    """Fit guided instruments alongside a low-priority background dictionary."""
    label = "melody" if voice == "accompaniment" else voice
    if label not in VOICES:
        raise ValueError("Unknown isolation voice")
    n = (len(audio) + STRIDE - 1) // STRIDE
    guide = np.stack([_activity(sheet, k, n) for k in VOICES], axis=1)
    key = VOICES.index(label)
    if not guide[:, key].any():
        raise ValueError(f"No {label} notes in the recording")
    learned, (role, pitch) = basis_for(profiles(audio, guide), guide)
    from scipy.sparse import vstack

    basis = vstack([learned, _dictionary()[0]], format="csr")
    gram = (basis @ basis.T).toarray()
    # Keep a small background to absorb unguided instruments and bad guides.
    which = np.flatnonzero(role == key)
    target = basis[which]
    signal = np.zeros(len(audio) + SIZE, np.float32)
    norm = np.zeros_like(signal)
    for s, spec in _blocks(audio):
        mag = abs(spec)
        corr = (basis @ mag.T).T
        activation = guide[s][:, role, pitch]
        gains = corr * 0.035
        gains[:, : len(role)] = activation * corr[:, : len(role)]
        penalty = np.broadcast_to(
            0.045 * np.max(corr, axis=1, keepdims=True) + 1e-8, gains.shape
        ).copy()
        penalty[:, : len(role)] *= 1.05 - activation
        for _ in range(8):
            gains *= corr / (gains @ gram + penalty)
        wanted = (target.T @ gains[:, which].T).T
        total = (basis.T @ gains.T).T
        mask = np.minimum(
            1, wanted / (total + 0.15 * np.maximum(mag - total, 0) + 1e-8)
        )
        for frame, row in enumerate(irfft(spec * mask) * WINDOW, s.start):
            i = frame * STRIDE
            signal[i : i + SIZE] += row
            norm[i : i + SIZE] += WINDOW**2
    span = slice(SIZE // 2, SIZE // 2 + len(audio))
    stem = signal[span] / norm[span]
    return audio - stem if voice == "accompaniment" else stem
