"""Measure harmonic competition and temporal calibration on the BSED work split."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from rescore.transcriber.audio import decode
from rescore.transcriber.harmonics import calibrated, competition, predictors
from rescore.transcriber.networks import load_models, part_probabilities
from rescore.transcriber.orchestral import STEP
from benchmarks import bsed
from benchmarks.train import bsed_features


def prepare(root, cache):
    models = load_models()
    cache.mkdir(exist_ok=True, parents=True)
    for path in bsed.recordings(root):
        out = cache / (path.stem + ".npz")
        if out.exists():
            continue
        x, y = bsed_features(root, path)
        p = part_probabilities(models, x)[:, :, 0]
        c = competition(decode(path), p)
        np.savez(out, cnn=p, c=c, bp=x[:, :, 2], on=x[:, :, 4], y=y[:, :, 0])


def inputs(path, full):
    with np.load(path) as z:
        return (z["cnn"], z["bp"], z["on"], z["c"] if full else None), z["y"]


def fit(files, full):
    xs, ys = [], []
    for path in files:
        if bsed.is_test(path):
            continue
        args, y = inputs(path, full)
        x = predictors(*args)
        xs.append(x[::8].reshape(-1, x.shape[-1]))
        ys.append(y[::8].ravel())
    model = LogisticRegression(max_iter=200, tol=1e-5).fit(
        np.vstack(xs), np.concatenate(ys)
    )
    return np.r_[model.coef_[0], model.intercept_].astype(np.float32)


def extrema(roll):
    # Reference and predicted roles here are defined by relative pitch alone.
    active = roll.astype(bool)
    left = active.cumsum(axis=1)
    bottom = active & (left == 1)
    inner = active & (left > 1) & (left < left[:, [-1]])
    return bottom, inner


def measure(roll, truth):
    stats = bsed.scores(truth, roll, STEP)
    for name, est, ref in zip(
        ("lowest", "interior"), extrema(roll), extrema(truth), strict=True
    ):
        stats[name + "_f1"] = 2 * (est & ref).sum() / max(1, est.sum() + ref.sum())
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/BSED_1.0"))
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/rescore/v6"
    )
    args = parser.parse_args()
    prepare(args.root, args.cache)
    files = [args.cache / (p.stem + ".npz") for p in bsed.recordings(args.root)]
    weights = [fit(files, full) for full in (False, True)]
    rows = []
    for path in files:
        if not bsed.is_test(path):
            continue
        params, y = inputs(path, True)
        p, b, o, c = params
        rolls = [
            p >= 0.45,
            calibrated(p, b, o, None, weights[0]) >= 0.4,
            calibrated(p, b, o, c, weights[1]) >= 0.4,
        ]
        rows.append([measure(r, y) for r in rolls])
    for i, method in enumerate(("previous", "temporal", "temporal_and_harmonics")):
        stats = {
            k: round(100 * float(np.mean([r[i][k] for r in rows])), 2)
            for k in rows[0][i]
        }
        print(json.dumps(dict(method=method, count=len(rows), **stats)))


if __name__ == "__main__":
    main()
