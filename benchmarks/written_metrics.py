"""Offline event metrics for audio-to-written-score transcription.

CSV timing keeps two clocks: ``start_sec``/``end_sec`` are performance
seconds, while ``start_quarter``/``duration_quarter`` are the unfolded score
clock in quarter notes.  Estimates should carry ``start`` in seconds and
``quarter``/``duration`` in written quarter notes.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read_reference(path):
    """Read one BSD/BSED Note-Level-Alignment CSV into normalized event dicts.

    ``path`` is the CSV itself. Timpani and pitches outside MIDI 24..99 are
    excluded, matching the existing BSED benchmark convention.
    """
    events = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            pitch = int(row["pitch"])
            instrument = row["instrument"].strip()
            if instrument == "Timpani" or not 24 <= pitch <= 99:
                continue
            duration = 4 * float(row["duration_quarter"])
            # Some exported annotations clamp sub-sixteenth durations to
            # 0.062 whole-note units. When both measure positions give a
            # short, positive local span, that span recovers the score value.
            # Restrict this repair to short values and at most a quarter-bar;
            # longer spans can cross repeats or a meter change.
            meter = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", row["time_sig"])
            measure_span = float(row["end_meas"]) - float(row["start_meas"])
            if meter and 0 < measure_span <= 0.25 and duration < 0.25:
                numerator, denominator = map(int, meter.groups())
                measured = measure_span * numerator * 4 / denominator
                if abs(measured - duration) > 1 / 24:
                    duration = round(measured * 48) / 48
            events.append({
                "start": float(row["start_sec"]),
                "end": float(row["end_sec"]),
                "quarter": float(row["start_quarter"]),
                # The source column is misnamed: its values use whole-note
                # units, unlike start_quarter, which is in quarter notes.
                "duration": duration,
                "pitch": pitch,
                "part": row["part"].strip(),
                "instrument": instrument,
                "time_sig": row["time_sig"].strip(),
            })
    return events


def _components(refs, ests, tolerance):
    """Yield per-pitch local candidate components, not whole-piece matrices."""
    by_pitch = defaultdict(lambda: ([], []))
    for i, event in enumerate(refs):
        by_pitch[event["pitch"]][0].append((event["start"], i))
    for i, event in enumerate(ests):
        by_pitch[event["pitch"]][1].append((event["start"], i))
    for a, b in by_pitch.values():
        nodes = sorted(
            [(t, 0, i) for t, i in a] + [(t, 1, i) for t, i in b]
        )
        rr, ee, previous = [], [], None
        for t, side, idx in nodes:
            # A gap over tolerance cannot contain any cross-side candidate.
            if previous is not None and t - previous > tolerance + 1e-12:
                if rr and ee:
                    yield rr, ee
                rr, ee = [], []
            (rr if side == 0 else ee).append(idx)
            previous = t
        if rr and ee:
            yield rr, ee


def match_events(reference, estimates, tolerance=0.05):
    """Maximum-cardinality, minimum-total-absolute-error exact-pitch matches.

    Returns ``(reference_index, estimate_index)`` pairs. Matching is performed
    in small local time components, so the assignment matrix does not scale
    with an entire movement. Events at the same time (including doublings) are
    still distinct and can each match once.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    result = []
    for rr, ee in _components(reference, estimates, tolerance):
        nr, ne = len(rr), len(ee)
        if not nr or not ne:
            continue
        delta = np.abs(
            np.subtract.outer(
                [reference[i]["start"] for i in rr],
                [estimates[j]["start"] for j in ee],
            )
        )
        valid = delta <= tolerance + 1e-12
        # Each ref gets a private dummy option. The penalty exceeds every
        # possible sum of valid timing errors, making cardinality primary.
        penalty = (nr + 1) * max(tolerance, 1e-9)
        cost = np.full((nr, ne + nr), penalty * 2, dtype=float)
        cost[:, :ne] = np.where(valid, delta, penalty * 2)
        cost[:, ne:] = penalty
        rows, cols = linear_sum_assignment(cost)
        result.extend(
            (rr[r], ee[c])
            for r, c in zip(rows, cols)
            if c < ne and valid[r, c]
        )
    return sorted(result)


def _f1(hits, n_ref, n_est):
    return 2 * hits / max(1, n_ref + n_est)


def written_metrics(reference, estimates, tolerance=0.05):
    """Return attack, written-duration, local-spacing and joint event metrics.

    Attack matching uses raw estimate seconds. Written durations match within
    1/24 quarter note. Local spacing compares differences on the full unfolded
    quarter-note clocks for consecutive distinct reference attack positions;
    doublings at one written position count once. The spacing test tolerance
    is also 1/24 quarter note. ``joint_f1`` treats a duration miss as both a
    false positive and false negative, over all reference and estimate events.
    """
    pairs = match_events(reference, estimates, tolerance)
    matched = len(pairs)
    duration_hits = sum(
        abs(reference[i]["duration"] - estimates[j]["duration"])
        <= 1 / 24 + 1e-12
        for i, j in pairs
    )
    groups = defaultdict(list)
    for i, j in pairs:
        groups[reference[i]["quarter"]].append(estimates[j]["quarter"])
    ordered = sorted((q, float(np.median(qs))) for q, qs in groups.items())
    spacing_total = max(0, len(ordered) - 1)
    spacing_hits = sum(
        abs((bq - aq) - (be - ae)) <= 1 / 24 + 1e-12
        for (aq, ae), (bq, be) in zip(ordered, ordered[1:])
    )
    nr, ne = len(reference), len(estimates)
    return {
        "reference_count": nr,
        "estimate_count": ne,
        "matched_count": matched,
        "unmatched_reference_count": nr - matched,
        "unmatched_estimate_count": ne - matched,
        "onset_precision": 100 * matched / max(1, ne),
        "onset_recall": 100 * matched / max(1, nr),
        "onset_f1": 100 * _f1(matched, nr, ne),
        "duration_match_count": int(duration_hits),
        "duration_accuracy": 100 * duration_hits / max(1, matched),
        "spacing_interval_count": spacing_total,
        "spacing_match_count": int(spacing_hits),
        "spacing_f1": 100 * _f1(spacing_hits, spacing_total, spacing_total),
        "joint_f1": 100 * _f1(duration_hits, nr, ne),
    }
