"""Reuse the same audio detections across notation and orchestration trials."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rescore.transcriber import score_attacks
from benchmarks.written_eval import (
    CACHE, WORK, attack_metrics, beat_grid, maps, measured, notation_control,
    records, reference, save, summarize, written_metrics,
)


def model_path(split, view="control"):
    stage = "dev" if split in ("train", "dev", "auxiliary") else "regression"
    return CACHE / "models" / f"attacks-{view}-{stage}.npz"


def read_notes(row, view="control", threshold=.28, params=None):
    if params is None:
        file = model_path(row["split"], view)
        with np.load(file,allow_pickle=False) as z:
            params=dict(z)
    digest = hashlib.sha256()
    for k in sorted(params):
        digest.update(k.encode())
        digest.update(np.ascontiguousarray(params[k]))
    digest.update(Path(score_attacks.__file__).read_bytes())
    tag = digest.hexdigest()[:16]
    path = CACHE / "events" / f"{view}-{tag}-{threshold:.3f}" / (row["audio_sha256"] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    from benchmarks.written_attacks import proposals

    r = proposals(row, view)
    probability, at = score_attacks.scores(r["t"], r["features"], params)
    events = score_attacks.to_notes(maps(row), r["t"], r["j"], probability, at, threshold=threshold)
    save(path, events)
    return events


def evaluate(split, view, threshold):
    result = []
    for row in records(split):
        events = read_notes(row, view, threshold)
        ref = reference(row)
        notes = notation_control(events, beat_grid(row))
        start = attack_metrics(ref, [(n["start"], n["pitch"]) for n in events])
        result.append(measured(row, {"attack": start, "score": written_metrics(ref, notes)}))
    summary = summarize(result)
    out = WORK / f"notes-{view}-{threshold:.2f}-{split}.json"
    save(out, {"summary": summary, "recordings": result})
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "dev", "regression"], default="dev")
    parser.add_argument("--view", choices=["control", "wide", "ensemble"], default="control")
    parser.add_argument("--threshold", type=float, default=.28)
    evaluate(**vars(parser.parse_args()))
