"""Local BSED 1.0 split and piano-roll metrics for simultaneous parts.

Berendes, Saha, Maman, Arifi-Müller & Müller (2026), Beethoven Symphony
Excerpt Dataset, https://doi.org/10.5334/tismir.343 and
https://zenodo.org/records/20344500 (CC BY-NC-SA 4.0).

This project holds out symphonies 4, 6 and 8, grouping all five performances
of each excerpt together. This differs from the authors' BSD-to-BSED protocol.
Each run of active frames counts as one note. Unisons and contiguous repeated
pitches merge within each label. Family scores distinguish cross-family unisons.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

FAMILIES = ("any", "strings", "woodwinds", "brass")
_INSTRUMENTS = {
    1: ("Violin", "Viola", "Violoncello", "Contrabass"),
    2: ("Flute", "Oboe", "Clarinet", "Bassoon", "Contrabassoon"),
    3: ("French Horn", "Trumpet", "Alto Trombone", "Tenor Trombone", "Bass Trombone"),
}
_FAMILY = {name: i for i, names in _INSTRUMENTS.items() for name in names}


def recordings(root):
    """Return all 100 tuning-corrected WAV files under the BSED_1.0 directory."""
    files = sorted((Path(root) / "02_Audio/wav_44100_440Hz").glob("BSED-*.wav"))
    expected = {f"BSED-{i:02d}_{v}" for i in range(1, 21) for v in range(1, 6)}
    if len(files) != 100 or {f.stem[:9] for f in files} != expected:
        raise ValueError("Expected 20 BSED excerpts, each in five performances")
    return files


def is_test(path):
    return int(Path(path).stem.split("_")[0].removeprefix("BSED-")) in {
        9,
        10,
        13,
        14,
        17,
        18,
    }


def reference(root, path, n_frames, step):
    """Read note-level alignment into [frame, MIDI 24..99, family] at step seconds."""
    if step <= 0:
        raise ValueError("Frame step must be positive")
    directory = Path(root) / "03_NoteAnnotations/Note-Level-Alignment"
    roll = np.zeros((n_frames, 76, 4), dtype=np.uint8)
    with (directory / (Path(path).stem + ".csv")).open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            pitch = int(row["pitch"]) - 24
            instrument = row["instrument"]
            if instrument == "Timpani" or not 0 <= pitch < 76:
                continue
            start = max(0, round(float(row["start_sec"]) / step))
            stop = max(0, round(float(row["end_sec"]) / step))
            roll[start:stop, pitch, [0, _FAMILY[instrument]]] = 1
    return roll


def _runs(roll):
    edges = np.diff(roll.astype(np.int8), axis=0, prepend=0, append=0)
    return [np.flatnonzero(channel).reshape(-1, 2) for channel in edges.T]


def _metrics(truth, pred, step):
    hits = np.count_nonzero(truth & pred)
    nr = np.count_nonzero(truth)
    npred = np.count_nonzero(pred)
    total = onsets = notes = 0
    for ref, est in zip(_runs(truth), _runs(pred), strict=True):
        total += len(ref) + len(est)
        if not len(ref) or not len(est):
            continue
        # Maximum one-to-one matching for each pitch or pitch-family pair.
        # Tolerances follow https://mir-eval.readthedocs.io/latest/api/transcription.html
        delta = abs(ref[:, None, :] - est[None, :, :]) * step
        attack = delta[:, :, 0] <= 0.05
        limit = np.maximum(0.05, 0.2 * (ref[:, 1] - ref[:, 0]) * step)
        full = attack & (delta[:, :, 1] <= limit[:, None])
        onsets += int(attack[linear_sum_assignment(~attack)].sum())
        notes += int(full[linear_sum_assignment(~full)].sum())
    return {
        "precision": hits / max(1, npred),
        "recall": hits / max(1, nr),
        "f1": 2 * hits / max(1, nr + npred),
        "onset_f1": 2 * onsets / max(1, total),
        "note_f1": 2 * notes / max(1, total),
    }


def scores(truth, pred, step):
    """Return fractions in [0, 1] for two binary rolls with step in seconds.

    For 3-D rolls, score the 'any' channel separately and pool the other
    three families as distinct labels. Empty denominators give zero.
    """
    truth, pred = np.asarray(truth), np.asarray(pred)
    if (
        step <= 0
        or truth.shape != pred.shape
        or truth.shape[1:] not in ((76,), (76, 4))
    ):
        raise ValueError(
            "Expected equal [frames, 76] or [frames, 76, 4] rolls and positive step"
        )
    if any(np.any((x != 0) & (x != 1)) for x in (truth, pred)):
        raise ValueError("Threshold probabilities before scoring binary rolls")
    truth, pred = truth.astype(bool), pred.astype(bool)
    if truth.ndim == 2:
        return _metrics(truth, pred, step)
    result = _metrics(truth[:, :, 0], pred[:, :, 0], step)
    families = [x[:, :, 1:].reshape(len(x), 76 * 3) for x in (truth, pred)]
    result.update({f"family_{k}": v for k, v in _metrics(*families, step).items()})
    return result
