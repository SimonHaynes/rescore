"""Compare written event lists without using performance-time measurements."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from benchmarks.written_parts import _normal_instrument

TICKS_PER_QUARTER = 48


def _tick(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("written positions and durations must be finite")
    return math.floor(value * TICKS_PER_QUARTER + 0.5)


def _events(items):
    result = []
    for item in items:
        try:
            quarter = _tick(item["quarter"])
            duration = _tick(item["duration"])
            pitch = int(item["pitch"])
            instrument = _normal_instrument(item.get("instrument"))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Each event needs quarter, duration, and integer pitch") from exc
        if duration < 0:
            raise ValueError("Written duration must not be negative")
        if float(item["pitch"]) != pitch:
            raise ValueError("Written pitch must be an integer MIDI value")
        result.append((pitch, quarter, duration, instrument))
    return result


def _best_translation(reference, estimates):
    """Return exact maximum overlap over all integer translations by FFT."""
    if not reference or not estimates:
        return 0
    ref_ticks = [event[1] for event in reference]
    est_ticks = [event[1] for event in estimates]
    minimum = min(min(ref_ticks) - max(est_ticks), 0)
    maximum = max(max(ref_ticks) - min(est_ticks), 0)
    scores = np.zeros(maximum - minimum + 1, dtype=np.int64)
    ref_pitch = defaultdict(Counter)
    est_pitch = defaultdict(Counter)
    for pitch, tick, _, _ in reference:
        ref_pitch[pitch][tick] += 1
    for pitch, tick, _, _ in estimates:
        est_pitch[pitch][tick] += 1

    for pitch in ref_pitch.keys() & est_pitch.keys():
        left_counts, right_counts = ref_pitch[pitch], est_pitch[pitch]
        lo = min(min(left_counts), min(right_counts))
        hi = max(max(left_counts), max(right_counts))
        span = hi - lo + 1
        fft_size = next_fast_len(2 * span - 1)
        levels = min(max(left_counts.values()), max(right_counts.values()))
        for level in range(1, levels + 1):
            left = np.zeros(span, dtype=np.float64)
            right = np.zeros(span, dtype=np.float64)
            left[[tick - lo for tick, count in left_counts.items() if count >= level]] = 1
            right[[tick - lo for tick, count in right_counts.items() if count >= level]] = 1
            convolution = irfft(
                rfft(left, fft_size) * rfft(right[::-1], fft_size), fft_size
            )[:2 * span - 1]
            lags = np.arange(2 * span - 1, dtype=np.int64) - (span - 1)
            valid = (lags >= minimum) & (lags <= maximum)
            scores[lags[valid] - minimum] += np.rint(convolution[valid]).astype(np.int64)

    best = int(scores.max(initial=0))
    if best == 0:
        return 0
    candidates = np.flatnonzero(scores == best) + minimum
    return int(min(candidates.tolist(), key=lambda shift: (abs(shift), shift)))


def _f1(hits, n_reference, n_estimates):
    return 200.0 * hits / max(1, n_reference + n_estimates)


def symbolic(reference, estimates):
    """Score exact written positions, values, and labels after one global shift.

    Quarter-note positions and durations are rounded to 48 integer ticks per
    quarter. A single integer translation is selected to maximize one-to-one
    pitch/onset overlap; it is applied to all estimate events. No scaling,
    local alignment, or audio-time fields are read. F1 denominators include all
    supplied events, preserving doublings as distinct notes.
    """
    reference = _events(reference)
    estimates = _events(estimates)
    offset = _best_translation(reference, estimates)
    ref_position = Counter((pitch, tick) for pitch, tick, _, _ in reference)
    est_position = Counter((pitch, tick + offset) for pitch, tick, _, _ in estimates)
    position_hits = sum((ref_position & est_position).values())

    ref_written = Counter((pitch, tick, duration) for pitch, tick, duration, _ in reference)
    est_written = Counter(
        (pitch, tick + offset, duration) for pitch, tick, duration, _ in estimates
    )
    written_hits = sum((ref_written & est_written).values())

    ref_labelled = Counter(
        (instrument, pitch, tick, duration)
        for pitch, tick, duration, instrument in reference
    )
    est_labelled = Counter(
        (instrument, pitch, tick + offset, duration)
        for pitch, tick, duration, instrument in estimates
    )
    labelled_hits = sum((ref_labelled & est_labelled).values())
    return {
        "offset_ticks": int(offset),
        "position_f1": _f1(position_hits, len(reference), len(estimates)),
        "written_f1": _f1(written_hits, len(reference), len(estimates)),
        "labelled_written_f1": _f1(labelled_hits, len(reference), len(estimates)),
    }
