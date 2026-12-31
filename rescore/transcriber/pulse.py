"""Recover beat boundaries in seconds, with one quarter note per beat."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import correlate, find_peaks

from .audio import HOP, RATE

FPS = RATE / HOP


def _steady_period(audio):
    """Look for a strong, regular percussion pulse in the middle of the mix."""
    if audio is None or len(audio) < RATE * 10:
        return None
    center = len(audio) // 2
    region = audio[max(0, center - RATE * 18) : center + RATE * 18]
    frames = np.lib.stride_tricks.sliding_window_view(region, 1024)[::HOP]
    mag = np.abs(np.fft.rfft(frames * np.hanning(1024).astype("float32")))
    flux = np.maximum(np.diff(np.log1p(10 * mag), axis=0), 0).sum(axis=1)
    smooth = gaussian_filter1d(flux, 1.25)
    smooth /= np.maximum(maximum_filter1d(smooth, 100), 0.05)
    ac = correlate(smooth - smooth.mean(), smooth - smooth.mean(), mode="full")[
        len(smooth) - 1 :
    ]
    ac /= max(ac[0], 0.001)
    lags = find_peaks(ac)[0]
    valid = [
        k
        for k in lags
        if 0.35 * FPS <= k < FPS
        and ac[k] > 0.4
        and ac[2 * k] > 0.3
        and ac[3 * k] > 0.25
    ]
    return max(
        valid, key=lambda k: ac[k] + 0.6 * ac[2 * k] + 0.3 * ac[3 * k], default=None
    )


def _pulse(notes, onsets, audio):
    # A short local envelope removes the sustained component of onset predictions.
    rise = np.maximum(notes[3:] - notes[:-3], 0)
    flux = np.maximum(onsets[1:-2] - 0.3, 0) * rise
    strength = np.pad(flux.sum(axis=1), (1, 2))
    smooth = gaussian_filter1d(strength, 1.6)
    smooth /= np.maximum(maximum_filter1d(smooth, 100), 0.05)
    ac = correlate(smooth, smooth, mode="full")[len(smooth) - 1 :]
    lags = find_peaks(ac)[0]
    lags = lags[(lags >= FPS * 0.35) & (lags <= FPS * 1.04)]
    if not len(lags) or len(notes) < 3 * FPS:
        return 0.5, []
    # Prefer tempi around 110 and reward consistent second and third beats.
    extended = np.pad(ac, (0, 3 * int(max(lags))))
    score = ac[lags] + 0.6 * extended[2 * lags] + 0.3 * extended[3 * lags]
    score *= np.exp(-1.6 * np.log(lags / (FPS * 60 / 110)) ** 2)
    period = _steady_period(audio) or lags[score.argmax()]
    # Dynamic programming allows local accelerations without following every attack.
    steps = np.arange(round(0.78 * period), round(1.28 * period) + 1)
    penalty = 10 * np.log(steps / period) ** 2
    best = np.zeros(len(smooth) + int(steps[-1]))
    prev = np.empty(len(smooth), dtype=int)
    for i, value in enumerate(smooth):
        scores = best[i - steps] - penalty
        j = scores.argmax()
        best[i] = value + scores[j]
        prev[i] = i - steps[j]
    i = best.argmax()
    beats = []
    while i >= 0:
        beats.append(i / FPS)
        i = prev[i]
    return period / FPS, beats[::-1]


def _regularize(beats, period):
    # Reject duplicate detections, interpolate missing beats (e.g. fermatas).
    out = []
    for t in beats:
        if out:
            gap = t - out[-1]
            if gap < period * 0.53:
                continue
            steps = max(1, round(gap / period))
            out.extend(np.linspace(out[-1], t, steps + 1)[1:])
        else:
            out.append(t)
    return np.array(out)


def _accents(notes, beats, period):
    # Bass changes and new notes are more useful than raw loudness for waltzes.
    radius = max(1, round(period * FPS * 0.35))
    peaks = []
    for time in beats:
        i = round(time * FPS)
        before = notes[max(0, i - radius) : i]
        after = notes[i : i + radius]
        diff = np.maximum(
            after.mean(axis=0) - (before.mean(axis=0) if len(before) else 0), 0
        )
        peaks.append(diff.sum() + 3 * diff[:55].sum())
    return np.array(peaks)


def grid(
    notes, onsets, *, meter=None, bpm=None, downbeat=None, detected=None, audio=None
):
    active = np.where(notes.max(axis=1) > 0.24)[0]
    if not len(active):
        raise ValueError("No pitched material detected")
    start, end = active[0] / FPS, (active[-1] + 1) / FPS
    downs = []
    if bpm:
        period = 60 / bpm
        beats = np.arange(start, end, period)
    elif detected is not None and len(detected[0]) >= 4:
        raw, downs = detected
        period = float(np.median(np.diff(raw)))
        if not 0.22 <= period <= 1.6:
            period = 0.5
        beats = _regularize(raw, period)
    else:
        period, beats = _pulse(notes, onsets, audio)
        beats = np.array(beats)
    if len(beats) < 2:
        beats = np.arange(start, end + period, period)
    if not meter and len(downs) > 2:
        lengths = np.diff(np.searchsorted(beats, downs))
        meter = 3 if (lengths == 3).sum() > (lengths == 4).sum() else 4
    if downbeat is not None:
        if not 0 <= downbeat < len(notes) / FPS:
            raise ValueError("Downbeat must be within the recording")
        beats = beats + downbeat - beats[np.abs(beats - downbeat).argmin()]
        phase = np.abs(beats - downbeat).argmin()
        meter = meter or 4
    elif len(downs):
        # Start from the first reliable pair of barlines.
        ix = np.searchsorted(beats, downs)
        good = np.where(np.diff(ix) == (meter or 4))[0]
        phase = ix[good[0]] if len(good) else ix[0]
        meter = meter or 4
    elif bpm or len(beats) < 9:
        phase, meter = 0, meter or 4
    else:
        accents = _accents(notes, beats, period)
        candidates = []
        for size in [meter] if meter else [4, 3]:
            for offset in range(size):
                emphasis = accents[offset::size].mean() / max(accents.mean(), 0.001)
                candidates.append((emphasis + 0.06 * (size == 4), offset, size))
        _, phase, meter = max(candidates)
    # Pad a pickup at the front and retain all pitched material at the tail.
    first = phase % meter
    if first >= len(beats):
        first -= meter
    origin = beats[first] if first >= 0 else beats[0] + period * first
    while origin - start > period * 0.35:
        first -= meter
        origin -= meter * period
    edges = list(beats[max(0, first) :])
    for _ in range(-first):
        edges.insert(0, edges[0] - period)
    while edges[-1] < end - period * 0.14 or len(edges) == 1:
        edges.append(edges[-1] + period)
    while len(edges) > meter + 1 and edges[-meter - 1] >= end - period * 0.14:
        del edges[-meter:]
    while (len(edges) - 1) % meter:
        edges.append(edges[-1] + period)
    return np.array(edges), int(meter)
