"""Fit the phrase duration predictor using cached training recordings only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.written_attacks import publish
from benchmarks.written_auxiliary import available
from benchmarks.written_eval import CACHE, records
from benchmarks.written_learn import fit
from benchmarks.written_values import sample


def train(dest):
    """Use the same concert windows, attacks and training clock as the first fit."""
    rows = records("train") + list(available(full=True))
    if not rows or any(r["split"] not in ("train", "auxiliary") for r in rows):
        raise ValueError("Expected only training and auxiliary recordings")
    pairs = []
    for i, row in enumerate(rows, 1):
        pairs.append(sample(row, "joint", phrase=True))
        print(f"{i}/{len(rows)} {row['id']}", flush=True)
    x, y = (np.concatenate(a) for a in zip(*pairs, strict=True))
    del pairs
    print(f"{len(rows)} recordings, {y.sum()} labels, {len(x)} candidates", flush=True)
    params = fit(x, y, iterations=105, leaves=15)
    publish(dest, **params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE / "models/phrase-dev.npz")
    train(parser.parse_args().output)
