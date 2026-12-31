"""Common inputs and controls for the complete, offline score experiments."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from rescore.transcriber import extract, pretrained
from benchmarks import boundaries
from benchmarks.attack_groups import breakdown
from benchmarks.written_metrics import read_reference, written_metrics

WORK = Path("output/written")
CACHE = Path.home() / ".cache/rescore/written"


def records(*splits):
    rows = json.loads((WORK / "corpus.json").read_text())["recordings"]
    return [r for r in rows if r["split"] in splits]


def save(path, obj):
    """Publish a complete checkpoint or keep the previous one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        try:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    Path(f.name).replace(path)


def reference(row):
    offset = row.get("start", 0)
    limit = offset + row["seconds"] if row["split"] == "auxiliary" else np.inf
    return [dict(n, start=n["start"] - offset, end=n["end"] - offset)
            for n in read_reference(row["reference"])
            if offset <= n["start"] < limit and n["end"] > n["start"]]


def beat_grid(row):
    directory = "auxiliary" if row["split"] == "auxiliary" else "beats"
    beat = json.loads((WORK / directory / (row["id"] + ".json")).read_text())
    if beat["audio_sha256"] != row["audio_sha256"]:
        raise ValueError(f"Different recording for {row['id']}")
    return beat


def frozen_path(row):
    if row["dataset"] == "bsed":
        return pretrained.CACHE / "maps" / (row["id"] + ".npz")
    if row["split"] == "auxiliary":
        return Path(beat_grid(row)["cache"])
    state = json.loads((WORK / "audio" / (row["id"] + ".json")).read_text())
    if not state["complete"]:
        raise ValueError(f"Incomplete maps for {row['id']}")
    return Path(state["cache"])


def maps(row):
    path = frozen_path(row)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(path, allow_pickle=False) as z:
        return z["maps"]


def attack_metrics(ref, starts):
    """Match unique pitch/attack pairs for comparison with benchmark v11."""
    notes = [(n["start"], n["end"], n["pitch"]) for n in ref]
    h, n, k = boundaries.timed_counts([(a, p) for a, _, p in notes], starts)
    return {
        "precision": 100 * h / max(1, k),
        "recall": 100 * h / max(1, n),
        "f1": 200 * h / max(1, n + k),
        **{k: 100 * v for k, v in breakdown(notes, starts).items()},
    }


def mean(rows):
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}


def summarize(results):
    """Macro means over clips, with distinct concert, render and work summaries."""
    groups = defaultdict(list)
    for row in results:
        groups["all"].append(row)
        groups["synthetic" if row["synthetic"] else "concert"].append(row)
        groups[f"symphony_{row['symphony']}"].append(row)
    out = {}
    for group, rows in groups.items():
        out[group] = {"n": len(rows)}
        for key in rows[0]["scores"]:
            out[group][key] = mean([r["scores"][key] for r in rows])
    return out


def measured(row, scores):
    return {k: row[k] for k in ("id", "symphony", "synthetic", "split")} | {"scores": scores}


def detector_control(row, ref):
    """The v11 published detector, and candidate ceilings without label fitting."""
    with np.load(frozen_path(row)) as z:
        starts = [(a, p) for a, p in zip(z["onset"], z["pitch"], strict=True) if 24 <= p <= 99]
        result = {"frozen": attack_metrics(ref, starts)}
        neural = z["maps"]
    onset = np.maximum(neural[:, :, 0], neural[:, :, 3]).astype(np.float32)
    truth = [(n["start"], n["pitch"]) for n in ref]
    for window in (7, 3):
        peaks = (onset == maximum_filter1d(onset, window, axis=0)) & (
            onset > np.pad(onset[:-1], ((1, 0), (0, 0)))
        )
        for threshold in (0.023, 0.006):
            t, p = np.nonzero(peaks & (onset >= threshold))
            h, n, k = boundaries.timed_counts(truth, list(zip(t * .02, p + 24, strict=True)))
            result[f"candidates_{window}_{threshold}"] = {
                "recall": 100 * h / max(1, n), "per_reference": k / max(1, n),
            }
    return result


def baseline_notes(net, neural):
    full = np.zeros((len(neural), 88, 6), np.float32)
    full[:, 3:79] = neural
    output = net.notes({k: full[:, :, i] for i, k in enumerate(pretrained.HEADS)})
    keys = (output[k] for k in ("onset", "offset", "pitch", "conf"))
    return [
        {"start": float(a), "end": float(b), "pitch": int(p), "odds": float(c),
         "instrument": None, "program": None}
        for a, b, p, c in zip(*keys, strict=True)
        if 24 <= p <= 99 and c >= extract.CLEAR
    ]


def notation_control(notes, grid):
    """Exactly the existing unlabelled score quantiser, with provenance for scoring."""
    if not notes:
        return []
    beats = grid["beats"]
    end = (len(beats) - 1) * extract.DIV
    extract.snap(notes, beats)
    out = []
    for j, part in enumerate(extract.arrange_parts(notes)):
        for line in part["lines"]:
            lookup = {}
            for n in line:
                k = (n["tick"], n["pitch"])
                if k not in lookup or lookup[k]["odds"] < n["odds"]:
                    lookup[k] = n
            for (at, d, p), _ in extract.notate(line, end):
                out.append({**lookup[at, p], "part": str(j), "quarter": at / extract.DIV,
                            "duration": d / extract.DIV})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "dev", "regression", "transfer"], default="dev")
    parser.add_argument("--score", action="store_true", help="also run the current unlabelled score path")
    args = parser.parse_args()
    result = []
    if args.score:
        net = pretrained.load()
        net.th = {**net.th, "on_th": 0.08, "v2_th": 0.12, "fr_th": 0.25}
    for row in records(args.split):
        ref = reference(row)
        scores = {} if args.split == "transfer" else detector_control(row, ref)
        if args.score:
            notes = baseline_notes(net, maps(row))
            out = notation_control(notes, beat_grid(row))
            scores["score"] = written_metrics(ref, out)
            scores["current"] = attack_metrics(ref, [(n["start"], n["pitch"]) for n in notes])
        result.append(measured(row, scores))
    name = "baseline" if args.score else "attacks"
    summary = summarize(result)
    save(WORK / f"{name}-{args.split}.json", {"summary": summary, "recordings": result})
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
