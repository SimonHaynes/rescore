"""Calibrate complementary attack specialists without using evaluation recordings."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from rescore.transcriber import articulation, evidence
from rescore.transcriber.audio import decode
from rescore.transcriber.orchestral import STEP
from rescore.transcriber.transients import transients
from benchmarks import boundaries, bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.attack_groups import breakdown

OUT = CACHE.parent / "v8"


def prepare(root):
    import torch

    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    for dev in (True, False):
        net = articulation.load(
            CACHE / "dev.safetensors" if dev else articulation.WEIGHTS
        )
        for path in bsed.recordings(root):
            if dev == bsed.is_test(path):
                continue
            out = OUT / (path.stem + ".candidates.npz")
            if out.exists():
                continue
            with np.load(CACHE / (path.stem + ".npz")) as file:
                x = file["x"].astype(np.float32)
            cached = OUT / (path.stem + ".pred.npy")
            pred = np.load(cached) if cached.exists() else articulation.predict(net, x)
            audio = OUT / (path.stem + ".npy")
            flux = (
                np.load(audio).astype(np.float32)
                if audio.exists()
                else transients(decode(path))
            )
            if not audio.exists():
                np.save(audio, flux.astype(np.float16))
                flux = flux.astype(np.float16).astype(np.float32)
            t, j, f = evidence.candidates(x, pred, flux)
            base = np.argwhere(articulation.peaks(pred, x[:, :, 0]))
            np.savez(out, t=t, j=j, f=f, base=base)


def read(path, root=ROOT):
    with np.load(OUT / (path.stem + ".candidates.npz")) as z:
        t, j, f, base = (z[k] for k in ("t", "j", "f", "base"))
    notes = [(a, b, p) for a, b, p in boundaries.notes(root, path) if b > a >= 0]
    target = np.zeros(len(t), bool)
    for pitch in np.unique(j):
        ref = np.array(sorted(a for a, b, p in notes if p == pitch + 24))
        if len(ref):
            pos = np.searchsorted(ref, t[j == pitch] * STEP)
            dist = np.minimum(
                abs(t[j == pitch] * STEP - ref[pos.clip(max=len(ref) - 1)]),
                abs(t[j == pitch] * STEP - ref[(pos - 1).clip(min=0)]),
            )
            target[j == pitch] = dist <= 0.05000001
    return {
        "t": t,
        "j": j,
        "f": f,
        "base": base,
        "notes": notes,
        "target": target,
        "name": path.stem,
    }


def fit(features, y, precision=10):
    mean = features.mean(0, dtype=float)
    scale = np.maximum(features.std(0, dtype=float), 0.01)
    x = np.clip((features - mean) / scale, -5, 5)
    regularizer = (
        {"alpha": precision}
        if "alpha" in LogisticRegression().get_params()
        else {"C": 1 / precision}
    )
    model = LogisticRegression(**regularizer, max_iter=300, tol=1e-6).fit(x, y)
    coef = np.r_[model.intercept_, model.coef_[0]]
    x = np.column_stack([np.ones(len(x)), x])
    p = expit(x @ coef)
    prior = np.diag(np.r_[0, np.full(x.shape[1] - 1, precision)])
    cov = np.linalg.inv((x.T * (p * (1 - p))) @ x + prior)
    return {"mean": mean, "scale": scale, "coef": coef, "cov": cov}


def metrics(row, t, j):
    pred = list(zip(t * STEP, j + 24, strict=True))
    notes = row["notes"]
    h, n, k = boundaries.timed_counts([(a, p) for a, b, p in notes], pred)
    return dict(
        precision=h / max(1, k),
        recall=h / max(1, n),
        f1=2 * h / max(1, n + k),
        **breakdown(notes, pred),
    )


def pooled(rows):
    return {k: round(float(np.mean([r[k] for r in rows])) * 100, 2) for k in rows[0]}


def fit_experts(rows):
    x = np.vstack([r["f"] for r in rows])
    y = np.concatenate([r["target"] for r in rows])
    result = {}
    for kind, mask in (("fresh", x[:, 5] < 0.4), ("held", x[:, 5] >= 0.4)):
        params = fit(x[mask], y[mask], precision=20)
        result.update({k + "_" + kind: v for k, v in params.items()})
    model = HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=12,
        l2_regularization=3,
        learning_rate=0.1,
        random_state=4,
        early_stopping=False,
    ).fit(x, y)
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
    result.update(intercept=model._baseline_prediction.ravel()[0], trees=trees)
    np.testing.assert_allclose(
        model.predict_proba(x[:200])[:, 1],
        evidence.tree_scores(x[:200], result),
        atol=1e-6,
    )
    return result


def run(root, dev, refit=True):
    import torch

    from rescore.transcriber import attack_window as window

    torch.set_num_threads(2)

    path = OUT / "dev.npz" if dev else evidence.WEIGHTS
    if refit:
        train = [
            read(p, root)
            for p in bsed.recordings(root)
            if not bsed.is_test(p) and not (dev and validation(p))
        ]
        np.savez(path, **fit_experts(train))
    model = window.load(OUT / "window-dev.safetensors" if dev else window.WEIGHTS)
    params = evidence.load(path)
    reports = []
    for path in bsed.recordings(root):
        if not (validation(path) if dev else bsed.is_test(path)):
            continue
        r = read(path, root)
        f, t, j = r["f"], r["t"], r["j"]
        with np.load(CACHE / (path.stem + ".npz")) as z:
            x = z["x"]
        flux = np.load(OUT / (path.stem + ".npy"), mmap_mode="r")
        local = window.score([model], x, flux, t, j)
        trees = evidence.tree_scores(f, params)
        bayes = evidence.experts(f, params)
        n = len(flux)
        row = {"v7": metrics(r, *r["base"].T)}
        for name, a, b in [
            ("window", local.max(1), local.max(1)),
            ("window_trees", trees, trees),
            ("bayes_mix", trees, bayes),
            ("v8", trees, bayes),
        ]:
            selected = evidence.select(
                t, j, f, local, a, b, n, pulse_weight=0.30 if name == "v8" else 0
            )
            row[name] = metrics(r, *np.nonzero(selected))
        reports.append((path, row))
    for label in ("all", "real", "synthetic"):
        rows = [
            r
            for p, r in reports
            if label == "all" or p.stem.endswith("_Synth") == (label == "synthetic")
        ]
        print(
            json.dumps(
                {
                    "group": label,
                    "n": len(rows),
                    "improved": sum(r["v8"]["f1"] > r["v7"]["f1"] for r in rows),
                    **{k: pooled([r[k] for r in rows]) for k in rows[0]},
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root)
    else:
        run(args.root, args.dev, not args.evaluate_only)
