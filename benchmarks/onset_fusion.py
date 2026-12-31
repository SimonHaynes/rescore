"""Calibrate a frozen transcriber with boosted trees and onset-time regression."""

import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge

from rescore.transcriber import evidence, onset_fusion, pretrained
from benchmarks import boundaries
from benchmarks.articulation import ROOT
from benchmarks.conductor import features, paths
from benchmarks.conductor_eval import frozen, report
from benchmarks.evidence import metrics, pooled

WORK = pretrained.CACHE


def sample(p):
    with np.load(WORK / "maps" / (p.stem + ".npz")) as z:
        maps = z["maps"].astype(np.float32)
    x = features(p, False)
    t, j, f = onset_fusion.proposals(maps, x)
    notes = [(a, b, k) for a, b, k in boundaries.notes(ROOT, p) if b > a >= 0]
    return {"notes": notes, "t": t, "j": j, "features": f, "n": len(x)}


def labels(r):
    t, j = r["t"], r["j"]
    error = np.full(len(t), np.inf)
    for key in np.unique(j):
        refs = np.asarray([a for a, b, k in r["notes"] if k == key + 24])
        if refs.size:
            delta = refs[:, None] - 0.02 * t[j == key]
            error[j == key] = delta[
                np.argmin(np.abs(delta), axis=0), np.arange(delta.shape[1])
            ]
    return error


def fit(rows):
    delta = np.concatenate([labels(r) for r in rows])
    x = np.concatenate([r["features"] for r in rows])
    keep = np.abs(delta) <= 0.060001
    # Standardise before fitting and fold the transform into the coefficients.
    scale = x[keep].std(0).clip(min=0.01)
    reg = Ridge(alpha=200).fit(x[keep] / scale, delta[keep] / 0.02)
    y = np.abs(delta) <= 0.050001
    model = HistGradientBoostingClassifier(
        max_iter=125,
        learning_rate=0.075,
        max_leaf_nodes=12,
        l2_regularization=4,
        early_stopping=False,
        random_state=23,
    )
    model.fit(x, y)
    trees = np.zeros((model.n_iter_, 23, 5))
    for tree, (stage,) in zip(trees, model._predictors, strict=True):
        nodes = stage.nodes
        tree[: len(nodes)] = np.column_stack(
            [
                np.where(nodes["is_leaf"], -1, nodes["feature_idx"].astype(int)),
                nodes["num_threshold"],
                nodes["left"],
                nodes["right"],
                nodes["value"],
            ]
        )
    params = {
        "trees": trees,
        "intercept": model._baseline_prediction.ravel()[0],
        "coef": reg.coef_ / scale,
        "bias": reg.intercept_,
    }
    np.testing.assert_allclose(
        model.predict_proba(x[:200])[:, 1],
        evidence.tree_scores(x[:200], params),
        atol=1e-6,
    )
    return params


def evaluate(dev, subset=False):
    def available(p):
        return not subset or (WORK / "maps" / (p.stem + ".npz")).is_file()

    train = [p for p in paths(ROOT, dev, True) if available(p)]
    valid = [p for p in paths(ROOT, dev, False) if available(p)]
    params = fit([sample(p) for p in train])
    decision = WORK / "fusion-dev.npz"
    thresholds = (
        [c / 100 for c in range(20, 66, 2)]
        if dev
        else [float(evidence.load(decision)["threshold"])]
    )
    rows = []
    for p in valid:
        r = sample(p)
        out = onset_fusion.corrected(r["t"], r["j"], r["features"], params, r["n"])
        scores = {c: metrics(r, *np.nonzero(out >= c)) for c in thresholds}
        scores["pretrained"] = frozen(p, r["notes"])
        rows.append((p, scores))
    sweep = {c: pooled([r[c] for _, r in rows]) for c in thresholds}
    best = max(s["f1"] for s in sweep.values())
    cutoff = max(
        (c for c in thresholds if sweep[c]["f1"] >= best - 0.25),
        key=lambda c: sweep[c]["repeat_recall"],
    )
    if not subset:
        details = WORK / (
            "fusion-dev-clips.jsonl" if dev else "fusion-full-clips.jsonl"
        )
        details.write_text(
            "".join(
                json.dumps(
                    {"clip": p.stem, "fusion": r[cutoff], "pretrained": r["pretrained"]}
                )
                + "\n"
                for p, r in rows
            )
        )
        np.savez(
            decision if dev else WORK / "fusion-full.npz", threshold=cutoff, **params
        )
    for group in report(rows, cutoff):
        group["fusion"] = group.pop("conductor")
        print(
            json.dumps({"train": len(train), "threshold": cutoff, **group}), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--subset", action="store_true")
    args = parser.parse_args()
    if args.subset and not args.dev:
        parser.error("Use partial caches only for development")
    evaluate(args.dev, args.subset)
