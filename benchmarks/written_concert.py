"""Fit written-score models with the disjoint concert-minute auxiliary set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from benchmarks import written_instruments, written_timbre, written_values
from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE, records
from benchmarks.written_instruments import classify, data, dataset
from benchmarks.written_learn import fit


def fit_values(rows, stage, resume):
    cache = CACHE / "concert-features" / "values" / stage
    cache.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, row in enumerate(rows, 1):
        path = cache / f"{row['id']}.npz"
        if not path.exists():
            x, y = written_values.sample(row, "joint")
            publish(path, x=x.astype(np.float32), y=y)
        with np.load(path, allow_pickle=False) as z:
            blocks.append((z["x"], z["y"]))
        print(f"values features {i}/{len(rows)} {row['id']}", flush=True)
    x, y = [np.concatenate(part) for part in zip(*blocks, strict=True)]
    print("values training rows", len(rows), "candidates", x.shape, "positive", int(y.sum()), flush=True)
    for name, features in (("release", x[:, :23]), ("context", x)):
        dest = written_values.model_path(stage, name, "joint")
        if resume and dest.exists():
            print("resume values", name, dest, flush=True)
            continue
        params = fit(features, y)
        publish(dest, **params)
        print("trained values", name, dest, flush=True)
    del blocks, x, y


def fit_spatial(rows, stage, resume):
    dest = written_timbre.model_path("spatial", stage)
    if resume and dest.exists():
        print("resume spatial trees", dest, flush=True)
        return
    params = written_timbre.train(rows, "spatial")
    publish(dest, **params)
    print("trained spatial trees", dest, flush=True)


def fit_instrument(rows, stage, resume):
    dest = CACHE / "models" / f"instrument-concert-{stage}-local-8.npz"
    if resume and dest.exists():
        print("resume local instrument MLP", dest, flush=True)
        return
    examples = []
    feature_cache = CACHE / "concert-features" / "instruments" / stage
    feature_cache.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        path = feature_cache / f"{row['id']}.npz"
        if not path.exists():
            item = data(row)
            publish(path, **item)
        with np.load(path, allow_pickle=False) as z:
            examples.append({k: z[k] for k in z.files})
        print(f"instrument features {i}/{len(rows)} {row['id']}", flush=True)
    x, y = dataset(examples, context=False)
    for epoch, params in classify(x, y, context=False, seed=19, epochs=(8,)):
        if epoch != 8:
            raise AssertionError(f"Unexpected instrument checkpoint epoch {epoch}")
        publish(dest, **params)
        print("trained local instrument MLP", dest, "shape", x.shape, flush=True)


def run(stage, resume):
    if stage == "dev":
        fit_rows = records("train")
    else:
        fit_rows = records("train", "dev")
    concert_rows = list(available(True))
    if len(concert_rows) != 112:
        raise AssertionError(f"Expected all 112 disjoint concert windows, found {len(concert_rows)}")
    rows = fit_rows + concert_rows
    print(f"stage {stage}: {len(fit_rows)} corpus recordings + {len(concert_rows)} concert windows = {len(rows)} fit rows", flush=True)
    fit_values(rows, f"concert-{stage}", resume)
    fit_spatial(rows, f"concert-{stage}", resume)
    fit_instrument(rows, f"concert-{stage}", resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "refit"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.stage, args.resume)


if __name__ == "__main__":
    main()
