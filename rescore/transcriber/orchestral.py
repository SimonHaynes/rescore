"""Features and inference for the Orchset melody experiments."""

import itertools

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

from .audio import HOP, RATE

PITCHES = np.arange(36, 100)
STEP = 2 * HOP / RATE


def _spectrum(audio, n, pitches):
    """Peak strength at each partial and its contrast against nearby frequencies."""
    size = 4096
    padded = np.pad(audio, size // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[:: 2 * HOP][:n]
    taper = np.hanning(size).astype(np.float32)
    bins = (440 * 2 ** ((pitches - 69) / 12))[:, None] * np.arange(1, 9) * size / RATE
    valid = bins < size // 2
    delta = np.maximum(1.0, 0.026 * bins)
    probes = (
        np.rint(bins[:, :, None] + delta[:, :, None] * np.linspace(-1, 1, 7))
        .astype(int)
        .clip(0, size // 2)
    )
    peaks = np.empty((n, len(pitches), 8), np.float32)
    ratio = np.empty_like(peaks)
    for i in range(0, n, 128):
        x = abs(rfft(frames[i : i + 128] * taper))
        peak = x[:, probes].max(axis=-1) * valid
        local = uniform_filter1d(x, 35, axis=1)[:, probes[:, :, 3]]
        scale = np.maximum(x.max(axis=1)[:, None, None], 1e-5)
        peaks[i : i + len(x)] = np.log1p(80 * peak / scale)
        ratio[i : i + len(x)] = np.log1p(peak / (local + scale * 0.01))
    return peaks, ratio


def features(audio, notes, attacks, harmonics, pitches=PITCHES):
    """One feature vector per candidate pitch, with no score or metadata input."""
    n = notes[::2]
    h = harmonics[::2]
    strong = n[:, pitches]
    harm = h[:, pitches]
    peak, ratio = _spectrum(audio, len(n), pitches)
    pitch = np.broadcast_to((pitches - 74) / 12, strong.shape)
    parts = [pitch, pitch**2, strong, harm, attacks[::2, pitches]]
    for x in (peak, ratio):
        parts.extend([x[:, :, i] for i in range(5)])
        parts.extend(
            [x[:, :, 5:].mean(axis=-1), x.mean(axis=-1), x[:, :, ::2].mean(axis=-1)]
        )
    for offset in [-19, -12, -7, 7, 12, 19]:
        ids = (pitches + offset).clip(0, n.shape[1] - 1)
        parts.extend([n[:, ids], h[:, ids]])
    votes = harm * np.sqrt(strong + 0.3)
    for x in (strong, harm, votes, ratio.mean(axis=-1), peak[:, :, 0]):
        smooth = gaussian_filter1d(x, 2, axis=0)
        floor = uniform_filter1d(x, 37, axis=0)
        parts.extend(
            [
                smooth,
                floor,
                smooth - floor,
                smooth / (floor + 0.22),
                smooth - maximum_filter1d(smooth, 9, axis=1),
                np.std(x, axis=0, keepdims=True) + np.zeros_like(x),
            ]
        )
    return np.stack(parts, axis=-1).astype(np.float32)


PART_PITCHES = np.arange(24, 100)
LAYERS = ("pitches", "strings", "woodwinds", "brass")
PART_THRESHOLD = 0.45


def contour(logits, transition, notes, attacks):
    """Track one pitch with octave sharing and a learned interval prior."""
    from scipy.special import logsumexp, softmax

    from .lead_sheet import _path

    classes = np.stack([logsumexp(logits[:, i::12], axis=1) for i in range(12)], axis=1)
    votes = 0.5 * (logits + classes[:, PITCHES % 12])
    votes += 3 * np.maximum(attacks[::2, PITCHES] - 0.35, 0)
    path = PITCHES[_path(votes, transition * 0.65)]
    score = softmax(logits, axis=1)[np.arange(len(path)), path - 36]
    activity = uniform_filter1d(notes[::2, PITCHES].max(axis=1), 5)
    path[activity < 0.29] = 0
    return path, score


def _event(a, b, pitch, confidence, limit, offset=0):
    return [
        round(max(0.0, (a + offset) * STEP), 6),
        round(min(limit, (b + offset) * STEP), 6),
        int(pitch),
        round(float(confidence), 4),
    ]


def timed_parts(path, score, parts, attacks, duration):
    """Retain independent, potentially overlapping pitch and family estimates."""
    from scipy.signal import find_peaks

    layers = {}
    for k, key in enumerate(LAYERS):
        active = parts[:, :, k] >= PART_THRESHOLD
        edges = np.diff(active.astype(np.int8), axis=0, prepend=0, append=0)
        events = []
        for j, column in enumerate(edges.T):
            for a, b in np.flatnonzero(column).reshape(-1, 2):
                events.append(
                    _event(a, b, PART_PITCHES[j], parts[a:b, j, k].mean(), duration)
                )
        layers[key] = sorted(events)
    # Frame centres are spaced STEP seconds apart. Put changes halfway between them.
    edges = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)]
    track = []
    for a, b in itertools.pairwise(edges):
        p = path[a]
        if not p:
            continue
        peaks = find_peaks(
            attacks[::2, p][a:b], distance=5, height=0.71, prominence=0.16
        )[0]
        cuts = [a] + [a + k for k in peaks if 4 <= k <= b - a - 4] + [b]
        for u, v in itertools.pairwise(cuts):
            track.append(_event(u, v, p, score[u:v].mean(), duration, -0.5))
    layers["contour"] = track
    return layers


def feature_blocks(audio, notes, attacks, harmonics):
    """Yield overlapping input blocks and the crop preserving the central frames."""
    count = len(notes[::2])
    for start in range(0, count, 1536):
        end = min(count, start + 1536)
        a, b = max(0, start - 64), min(count, end + 64)
        span = slice(2 * a, 2 * b)
        inputs = (
            audio[2 * a * HOP : 2 * b * HOP],
            notes[span],
            attacks[span],
            harmonics[span],
        )
        keep = slice(start - a, end - a)
        yield inputs, keep


def infer(models, audio, notes, attacks, harmonics):
    """Limit spectral feature memory on long recordings, retaining boundary context."""
    from .networks import melody_logits, part_probabilities

    # Keep blocks near the training excerpt length. Context includes smoothing
    # filters, FFT windows, and the network's six frames on either side.
    logits, probabilities = [], []
    for inputs, keep in feature_blocks(audio, notes, attacks, harmonics):
        logits.append(melody_logits(models, features(*inputs))[keep])
        probabilities.append(
            part_probabilities(models, features(*inputs, PART_PITCHES))[keep]
        )
    path, score = contour(np.vstack(logits), models["transition"], notes, attacks)
    return path, score, np.vstack(probabilities)


def on_grid(estimate, times, size):
    """Integrate each acoustic frame over the portion falling inside a score tick."""
    path, _, parts = estimate
    votes = np.zeros((len(times) - 1, size))
    strength = np.zeros_like(votes)
    for t, (start, end) in enumerate(itertools.pairwise(times)):
        lo = max(0, int(np.floor(start / STEP + 0.5)))
        hi = min(len(path), int(np.ceil(end / STEP + 0.5)))
        if hi <= lo:
            votes[t, 0] = 1
            continue
        pos = np.arange(lo, hi) * STEP
        weight = (
            np.minimum(pos + STEP / 2, end) - np.maximum(pos - STEP / 2, start)
        ) / (end - start)
        votes[t] = np.bincount(path[lo:hi], weight, minlength=size)
        votes[t, 0] += max(0.0, 1 - weight.sum())
        strength[t, PART_PITCHES] = weight @ parts[lo:hi, :, 0]
    return votes, strength
