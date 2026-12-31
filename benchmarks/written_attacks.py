"""Fit and compare attack candidates on symphony-disjoint Beethoven recordings."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from rescore.transcriber import onset_fusion, score_attacks
from rescore.transcriber.orchestral import STEP
from benchmarks.onset_fusion import fit
from benchmarks.written_eval import (
    CACHE, WORK, attack_metrics, maps, measured, records, reference, save, summarize,
)

RESEARCH = Path.home() / ".cache/rescore"
VIEWS = ("control", "wide", "ensemble")


def acoustic(row):
    """BSED cache restricted to direct acoustics, excluding all task-trained outputs."""
    if row["split"] == "auxiliary":
        from benchmarks.written_auxiliary import paths
        with np.load(paths(row)[0], allow_pickle=False) as z:
            return z["x"]
    if row["split"] == "transfer":
        from rescore.transcriber.score_features import path_for
        with np.load(path_for(row["audio_sha256"]), allow_pickle=False) as z:
            return z["x"]
    with np.load(RESEARCH / "v7" / (row["id"] + ".npz")) as z:
        x = z["x"]
    flux = np.load(RESEARCH / "v8" / (row["id"] + ".npy"))
    return np.concatenate((x[:, :, 1:4], x[:, :, 13:24], flux), axis=2).astype(np.float32)


def publish(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez(f, **arrays)
    Path(f.name).replace(path)


def proposals(row, view):
    version = hashlib.sha256(Path(onset_fusion.__file__).read_bytes()).hexdigest()[:12]
    if view == "ensemble":
        version += hashlib.sha256(Path(score_attacks.__file__).read_bytes()).hexdigest()[:12]
    file = CACHE / "candidates" / view / version / (row["audio_sha256"] + ".npz")
    if not file.is_file():
        x = acoustic(row)
        t, p, f = score_attacks.candidates(maps(row), x, view)
        publish(file, t=t, j=p, features=f, n=np.int64(len(x)))
    with np.load(file, allow_pickle=False) as z:
        example = dict(z)
    example["n"] = int(example["n"])
    return example


def sample(row, view):
    example = proposals(row, view)
    ref = reference(row)
    example["notes"] = [(n["start"], n["end"], n["pitch"]) for n in ref]
    return example


def compare(view, split):
    train = records("train", "dev") if split == "regression" else records("train")
    rows = [sample(r, view) for r in train]
    print(f"{view} fit on {len(train)} clips, {sum(len(r['t']) for r in rows)} candidates", flush=True)
    params = fit(rows)
    del rows
    target = CACHE / "models" / f"attacks-{view}-{split}.npz"
    publish(target, **params)
    thresholds = [k / 100 for k in range(18, 55, 2)] if split == "dev" else [0.28]
    result = []
    for row in records(split):
        r = sample(row, view)
        ref = reference(row)
        out = onset_fusion.corrected(r["t"], r["j"], r["features"], params, r["n"])
        scores = {}
        for threshold in thresholds:
            t, j = np.nonzero(out >= threshold)
            starts = list(zip(t * STEP, j + 24, strict=True))
            scores[f"{threshold:.2f}"] = attack_metrics(ref, starts)
        proba, at = score_attacks.scores(r["t"], r["features"], params)
        for gap in (.0, .07, .10):
            kept = score_attacks.select(r["t"], r["j"], proba, at, .18, gap)
            for threshold in thresholds[::2]:
                ids = kept[proba[kept] >= threshold]
                starts = list(zip(at[ids], r["j"][ids] + 24, strict=True))
                scores[f"s{gap:.2f}-{threshold:.2f}"] = attack_metrics(ref, starts)
        result.append(measured(row, scores))
    summary = summarize(result)
    save(WORK / f"attacks-{view}-{split}.json", {"summary": summary, "recordings": result})
    best = max(result[0]["scores"], key=lambda k: summary["all"][k]["f1"])
    for group in ("all", "concert", "synthetic"):
        print(view, group, best, json.dumps(summary[group][best]), flush=True)
    print("fixed", view, "0.28", json.dumps(summary["all"]["0.28"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "regression"], default="dev")
    parser.add_argument("--view", choices=VIEWS, default="control")
    args = parser.parse_args()
    compare(args.view, args.split)
