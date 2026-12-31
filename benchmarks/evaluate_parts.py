"""Evaluate simultaneous-part models on the held-out BSED performances."""

import argparse
import json
from pathlib import Path

import numpy as np

from rescore.transcriber.networks import load_models, part_probabilities
from rescore.transcriber.orchestral import STEP
from benchmarks import bsed
from benchmarks.train import bsed_features


def evaluate(root, weights, cache):
    models = load_models(weights)
    results = []
    for path in bsed.recordings(root):
        if not bsed.is_test(path):
            continue
        x, truth = bsed_features(root, path, cache)
        prob = part_probabilities(models, x.astype(np.float32))
        model_pred = prob >= 0.45
        basic_pred = x[:, :, 2] >= 0.20
        entry = {
            "file": path.name,
            "synthetic": path.stem.endswith("_Synth"),
            "frames": len(truth),
            "model": bsed.scores(truth, model_pred.astype(np.uint8), STEP),
            "basic_pitch": bsed.scores(
                truth[:, :, 0], basic_pred.astype(np.uint8), STEP
            ),
        }
        results.append(entry)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/BSED_1.0"))
    parser.add_argument(
        "--weights", type=Path, default=Path("data/orchestral.safetensors")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("~/.cache/rescore/bf").expanduser()
    )
    args = parser.parse_args()
    rows = evaluate(args.root, args.weights, args.cache)
    for group in ("all", "real", "synthetic"):
        items = [
            r
            for r in rows
            if group == "all" or r["synthetic"] == (group == "synthetic")
        ]
        summary = {"group": group, "count": len(items)}
        for method in ("model", "basic_pitch"):
            summary[method] = {
                k: round(float(np.mean([r[method][k] for r in items])) * 100, 2)
                for k in items[0][method]
            }
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
