"""Raw onset reference and onset matching for BSED note annotations."""

import csv
from pathlib import Path

import numpy as np


def reference(root, path, n_frames, step):
    """Read BSED alignment attacks into a bool [frame, MIDI 24..99] roll."""
    if step <= 0:
        raise ValueError("Frame step must be positive")
    roll = np.zeros((n_frames, 76), dtype=bool)
    for time, end, pitch in notes(root, path):
        frame = round(time / step)
        if 0 <= frame < n_frames and round(end / step) > frame:
            roll[frame, pitch - 24] = True
    return roll


def attack_counts(truth, pred, step):
    """Return greedy one-to-one same-pitch onset matches within 50 ms."""
    truth, pred = np.asarray(truth, dtype=bool), np.asarray(pred, dtype=bool)
    if (
        step <= 0
        or truth.shape != pred.shape
        or truth.ndim != 2
        or truth.shape[1] != 76
    ):
        raise ValueError("Expected equal [frames, 76] rolls and positive step")
    matched = 0
    tolerance = 0.05 / step
    for pitch in range(76):
        refs = np.flatnonzero(truth[:, pitch])
        estimates = np.flatnonzero(pred[:, pitch])
        i = j = 0
        while i < len(refs) and j < len(estimates):
            delta = estimates[j] - refs[i]
            if abs(delta) <= tolerance:
                matched += 1
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return int(matched), int(np.count_nonzero(truth)), int(np.count_nonzero(pred))


def notes(root, path):
    """Native timestamps before mapping annotations to the training grid."""
    directory = Path(root) / "03_NoteAnnotations/Note-Level-Alignment"
    with (directory / (Path(path).stem + ".csv")).open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            pitch = int(row["pitch"])
            if row["instrument"] != "Timpani" and 24 <= pitch <= 99:
                yield float(row["start_sec"]), float(row["end_sec"]), pitch


def matched_attacks(truth, pred, tolerance=0.05):
    """One-to-one earliest feasible matches for each pitch on native clocks."""
    from collections import defaultdict

    truth, pred = set(truth), set(pred)
    estimates = defaultdict(list)
    for at, pitch in sorted(pred, reverse=True):
        estimates[pitch].append(at)
    matches = set()
    for at, pitch in sorted(truth):
        candidates = estimates[pitch]
        while candidates and candidates[-1] < at - tolerance - 1e-8:
            candidates.pop()
        if candidates and candidates[-1] <= at + tolerance + 1e-8:
            matches.add((at, pitch))
            candidates.pop()
    return matches


def timed_counts(truth, pred):
    """Score unique (seconds, pitch) attacks on their native clocks."""
    truth, pred = set(truth), set(pred)
    return len(matched_attacks(truth, pred)), len(truth), len(pred)
