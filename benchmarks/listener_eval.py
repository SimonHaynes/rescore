"""Compare dense proposals, original timing specialist, agreement and combination."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from rescore.transcriber import attack_window, evidence, listener
from rescore.transcriber.orchestral import STEP
from benchmarks import boundaries, bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT, metrics, pooled, read
from benchmarks.listener import WORK


def variants(original, raw, direct, extra, sweep=False):
    yield "precise", original
    yield "listener", listener.peaks(direct, 0.5)
    yield "agreement", original * (maximum_filter1d(direct, 5, axis=0) >= 0.35)
    yield (
        "union",
        (
            (original > 0)
            | (
                listener.peaks(direct, 0.5)
                & (maximum_filter1d(original, 7, axis=0) == 0)
            )
        ),
    )
    yield "combined", listener.fuse(raw, direct, extra)
    if sweep:
        for w in (0.25, 0.42, 0.65):
            for cut in (0.32, 0.37, 0.40, 0.43, 0.46, 0.50, 0.55):
                yield (
                    f"{w}-{cut}",
                    listener.fuse(raw, direct, extra, weight=w, cutoff=cut),
                )


def originals(x, flux, t, j, f, params, net):
    local = attack_window.score([net], x, flux, t, j)
    trees = evidence.tree_scores(f, params)
    bayes = evidence.experts(f, params)
    args = (t, j, f, local, trees, bayes, len(x))
    return (
        evidence.select(*args, pulse_weight=0),
        evidence.select(*args, pulse_weight=0, threshold=0.1, repeat_discount=0),
    )


def fixed_budget(t, j, strength, direct, additions):
    """Use the old candidate count for each clip, without seeing reference labels."""
    scores = np.where(additions, direct, -np.inf)
    nearby = maximum_filter1d(direct, 5, axis=0)
    scores[t, j] = np.maximum(strength, nearby[t, j])
    valid = np.flatnonzero(np.isfinite(scores))
    keep = valid[np.argsort(-scores.flat[valid], kind="stable")[: len(t)]]
    result = np.zeros_like(additions)
    result.flat[keep] = True
    return result


def results(row, original, raw, direct, extra, sweep):
    out = {
        name: metrics(row, *np.nonzero(y))
        for name, y in variants(original, raw, direct, extra, sweep)
    }
    t, j = row["t"], row["j"]
    base = np.zeros_like(direct, dtype=bool)
    base[t, j] = True
    add = listener.peaks(direct, 0.12) & ~maximum_filter1d(base, 5, axis=0)
    matched = fixed_budget(t, j, row["f"][:, 0], direct, add)
    for name, mask in [("original", base), ("both", base | add), ("matched", matched)]:
        a, p = np.nonzero(mask)
        refs = [(start, pitch) for start, end, pitch in row["notes"]]
        h, n, k = boundaries.timed_counts(
            refs, list(zip(a * STEP, p + 24, strict=True))
        )
        out["proposals_" + name] = {
            "coverage": h / max(1, n),
            "per_100_references": k / max(1, n),
        }
    return out


def run(root, dev, weights=None):
    model = listener.load(
        weights or (WORK / "dev.safetensors" if dev else listener.WEIGHTS)
    )
    net = attack_window.load(
        OUT / "window-dev.safetensors" if dev else attack_window.WEIGHTS
    )
    params = evidence.load(OUT / "dev.npz" if dev else evidence.WEIGHTS)
    reports = []
    for p in bsed.recordings(root):
        if not (validation(p) if dev else bsed.is_test(p)):
            continue
        row = read(p, root)
        with np.load(CACHE / (p.stem + ".npz")) as z:
            x = z["x"]
        flux = np.load(OUT / (p.stem + ".npy"))
        original, raw = originals(x, flux, row["t"], row["j"], row["f"], params, net)
        direct, extra = listener.readings(model, net, x, flux)
        reports.append((p, results(row, original, raw, direct, extra, dev)))
    for key in ["all", "concert", *sorted({p.stem[5:7] for p, _ in reports})]:
        rows = [
            r
            for p, r in reports
            if key == "all"
            or (key == "concert" and not p.stem.endswith("_Synth"))
            or key == p.stem[5:7]
        ]
        print(
            json.dumps(
                dict(
                    group=key,
                    n=len(rows),
                    **{
                        k: pooled([r[k] for r in rows])
                        for k in rows[0]
                        if key == "all" or "-" not in k
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.dev, args.weights)
