"""Scores for multi-part transcriptions, and baselines on the PHENICX mixtures."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmarks.attack_groups import breakdown

LOW, HIGH = 24, 99
OUT = Path(__file__).with_name("parts_baseline.jsonl")


def family(program):
    """General MIDI program (0-127) to a coarse instrument family."""
    if 52 <= program <= 54:
        return "voice"
    if program == 55:
        return "other"
    for limit, name in (
        (8, "keyboard"),
        (16, "chromatic percussion"),
        (24, "organ"),
        (32, "guitar"),
        (40, "bass"),
        (56, "strings"),
        (64, "brass"),
        (80, "woodwind"),
        (104, "synth"),
    ):
        if program < limit:
            return name
    return "other"


def _matches(ref, est, tolerance):
    """Maximum one-to-one same-pitch matching of note starts, as index pairs.

    The two-pointer sweep is optimal because every note has the same tolerance.
    """
    groups = defaultdict(lambda: ([], []))
    for side, notes in enumerate((ref, est)):
        for i, note in enumerate(notes):
            groups[note[2]][side].append((note[0], i))
    pairs = []
    for a, b in groups.values():
        a.sort()
        b.sort()
        i = j = 0
        while i < len(a) and j < len(b):
            delta = b[j][0] - a[i][0]
            if abs(delta) <= tolerance + 1e-8:
                pairs.append((a[i][1], b[j][1]))
                i += 1
                j += 1
            elif delta < 0:
                j += 1
            else:
                i += 1
    return pairs


def _notes(part):
    return [n for n in part["notes"] if LOW <= n[2] <= HIGH]


def _pool(parts, merge=0.0):
    """Unique (start, pitch) notes, keeping the longest end.

    merge=0 removes exact duplicates only, as in benchmarks/boundaries.py. A
    positive value also folds same-pitch starts within that span of the first.
    """
    result, last = [], {}
    for note in sorted((n for p in parts for n in _notes(p)), key=lambda n: n[0]):
        start, end, pitch = note[:3]
        k = last.get(pitch)
        if k is None or start - result[k][0] > merge + 1e-8:
            last[pitch] = len(result)
            result.append([start, end, pitch])
        elif end is not None:
            result[k][1] = end if result[k][1] is None else max(end, result[k][1])
    return result


def _rates(hits, n, k):
    return (
        100 * hits / max(1, k),
        100 * hits / max(1, n),
        200 * hits / max(1, n + k),
    )


def score(reference, estimate, tolerance=0.05):
    """Percentages unless named otherwise. None marks an empty category."""
    ref, est = _pool(reference["parts"]), _pool(estimate["parts"])
    pairs = _matches(ref, est, tolerance)
    precision, recall, f1 = _rates(len(pairs), len(ref), len(est))
    mref, mest = (_pool(x["parts"], tolerance) for x in (reference, estimate))
    merged = _rates(len(_matches(mref, mest, tolerance)), len(mref), len(mest))[2]

    groups = breakdown(
        [(a, a if b is None else b, p) for a, b, p in ref],
        [(a, p) for a, _, p in est],
        tolerance,
    )
    previous, repeats = {}, False
    for start, end, pitch in ref:
        repeats |= previous.get(pitch, -np.inf) >= start - 0.08000001
        previous[pitch] = max(
            previous.get(pitch, -np.inf), start if end is None else end
        )

    rp = [p for p in reference["parts"] if _notes(p)]
    ep = [p for p in estimate["parts"] if _notes(p)]
    hits = np.zeros((len(rp), len(ep)), int)
    for i, a in enumerate(rp):
        for j, b in enumerate(ep):
            hits[i, j] = len(_matches(_notes(a), _notes(b), tolerance))
    same = np.array([[a["family"] == b["family"] for b in ep] for a in rp], bool)
    total = sum(len(_notes(p)) for p in rp + ep)

    def assigned(weights):
        rows, cols = linear_sum_assignment(weights, maximize=True)
        return 200 * int(weights[rows, cols].sum()) / max(1, total)

    close, ratios = [], []
    for i, j in pairs:
        if ref[i][1] is None or est[j][1] is None or ref[i][1] <= ref[i][0]:
            continue
        a, b = ref[i][1] - ref[i][0], est[j][1] - est[j][0]
        close.append(abs(b - a) <= max(0.05, 0.2 * a) + 1e-8)
        ratios.append(b / a)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "merged_f1": merged,
        "repeat_recall": 100 * groups["repeat_recall"] if repeats else None,
        "low_recall": 100 * groups["bass_recall"]
        if any(n[2] < 48 for n in ref)
        else None,
        "part_f1": assigned(hits),
        "instrument_f1": assigned(hits * same.reshape(hits.shape)),
        "reference_parts": len(rp),
        "estimate_parts": len(ep),
        "part_count_error": abs(len(rp) - len(ep)),
        "duration_accuracy": 100 * float(np.mean(close)) if close else None,
        "duration_ratio": float(np.median(ratios)) if ratios else None,
    }


def summary(rows, other=None, samples=10000, seed=0):
    """Mean per piece and, given a paired system, a bootstrap of rows - other.

    Rows sharing a "composition" (else "work") value are resampled together.
    """
    keys = [
        k
        for k, v in rows[0].items()
        if k not in ("composition", "work", "piece", "system")
        and not isinstance(v, str)
    ]

    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    result = {"n": len(rows), "mean": {k: mean(r.get(k) for r in rows) for k in keys}}
    if other is None:
        return result
    if len(other) != len(rows):
        raise ValueError("Paired systems need the same pieces")
    names = [r.get("composition", r.get("work", i)) for i, r in enumerate(rows)]
    if any(
        r.get("composition", r.get("work", i)) != names[i] for i, r in enumerate(other)
    ):
        raise ValueError("Paired rows are in a different order")
    index = {n: i for i, n in enumerate(dict.fromkeys(names))}
    picks = np.random.default_rng(seed).integers(len(index), size=(samples, len(index)))
    result["difference"] = {}
    for k in keys:
        total, count = np.zeros(len(index)), np.zeros(len(index))
        for name, a, b in zip(names, rows, other, strict=True):
            if a.get(k) is not None and b.get(k) is not None:
                total[index[name]] += a[k] - b[k]
                count[index[name]] += 1
        if not count.sum():
            continue
        n = count[picks].sum(1)
        boot = total[picks].sum(1)[n > 0] / n[n > 0]
        low, high = np.percentile(boot, [2.5, 97.5])
        result["difference"][k] = {
            "mean": float(total.sum() / count.sum()),
            "low": float(low),
            "high": float(high),
        }
    return result


def deal(notes, k, tolerance=0.05):
    """Split starts into k parts by pitch order, dealing from the top."""
    parts = [[] for _ in range(k)]
    chord = []
    for note in [*sorted(notes, key=lambda n: n[0]), None]:
        if chord and (note is None or note[0] - chord[0][0] > tolerance):
            for i, n in enumerate(sorted(chord, key=lambda n: -n[2])):
                parts[i % k].append(n)
            chord = []
        if note is not None:
            chord.append(note)
    return {
        "parts": [
            {"name": f"Part {i + 1}", "program": 0, "family": "keyboard", "notes": p}
            for i, p in enumerate(parts)
        ]
    }


def _systems(work):
    """Start notes of the pretrained model and the v11 fusion, from cached maps."""
    from rescore.transcriber import onset_fusion, pretrained
    from rescore.transcriber.orchestral import STEP

    path = pretrained.CACHE / (work + ".npz")
    if not path.is_file():
        raise ValueError(f"Missing {path}; run benchmarks.transfer_check --prepare")
    params = onset_fusion.load(pretrained.CACHE / "fusion-full.npz")
    with np.load(path) as z:
        x, maps = z["x"].astype(np.float32), z["maps"].astype(np.float32)
        raw = [
            [float(a), float(b), int(p), float(c)]
            for a, b, p, c in zip(
                z["onset"], z["offset"], z["pitch"], z["conf"], strict=True
            )
            if LOW <= p <= HIGH
        ]
    conf = onset_fusion.detect(maps, x, params)
    # The fusion predicts starts only, so it has no durations to score.
    fusion = [
        [float(t * STEP), None, int(p + LOW), float(conf[t, p])]
        for t, p in zip(*np.nonzero(conf), strict=True)
    ]
    return {"pretrained": raw, "fusion": fusion}


def baseline():
    from benchmarks import part_data, phenicx

    records, rows = [], defaultdict(list)
    for work in phenicx.works:
        _, _, reference = part_data.phenicx(work)
        k = len(reference["parts"])
        for system, notes in _systems(work).items():
            row = score(reference, deal(notes, k))
            row["instrument_f1"] = None  # this baseline names no instruments
            rows[system].append({"work": work, **row})
            records.append({"work": work, "system": system, **row})
    for system, values in rows.items():
        records.append({"work": "all", "system": system, **summary(values)["mean"]})
    records.append(
        {
            "work": "all",
            "system": "fusion - pretrained",
            "difference": summary(rows["fusion"], rows["pretrained"])["difference"],
        }
    )
    note = "parts: pitch-order dealing, GIVEN the reference part count"
    return [{**r, "note": note} for r in records]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    records = baseline()
    args.output.write_text("".join(json.dumps(r) + "\n" for r in records))
    for r in records:
        print(json.dumps({k: v for k, v in r.items() if k != "note"}))


if __name__ == "__main__":
    main()
