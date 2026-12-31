"""Development-only comparison of mono and mid/side attack evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from rescore.transcriber import attack_window as window
from rescore.transcriber import evidence
from rescore.transcriber.audio import RATE
from rescore.transcriber.transients import transients
from benchmarks import bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.evidence import OUT, fit_experts, metrics, pooled, read


def side_features(path, t, j):
    # Match the mid-channel transient features at the same candidate timings.
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if x.shape[1] != 2:
        raise ValueError(f"Expected stereo BSED recording at {path}")
    side = soxr.resample((x[:, 0] - x[:, 1]) / 2, rate, RATE)
    flux = transients(side).astype(np.float16)
    return np.hstack([flux[(t + d).clip(0, len(flux) - 1), j] for d in (-2, 0, 2)])


def run(root):
    torch.set_num_threads(2)
    train, dev = [], []
    for path in bsed.recordings(root):
        if bsed.is_test(path):
            continue
        row = read(path, root)
        row["stereo"] = np.column_stack(
            [row["f"], side_features(path, row["t"], row["j"])]
        )
        (dev if validation(path) else train).append(row)
    # Hold the proposal and window networks fixed. Refit the trees and logistic
    # models from the same 50 tracks with and without the 42 extra features.
    models = {
        key: fit_experts([{"f": r[key], "target": r["target"]} for r in train])
        for key in ("f", "stereo")
    }
    net = window.load(OUT / "window-dev.safetensors")
    reports = []
    for row in dev:
        name, t, j = row["name"], row["t"], row["j"]
        with np.load(CACHE / (name + ".npz")) as z:
            x = z["x"]
        flux = np.load(OUT / (name + ".npy"), mmap_mode="r")
        local = window.score([net], x, flux, t, j)
        report = {}
        for key, params in models.items():
            f = row[key]
            trees = evidence.tree_scores(f, params)
            bayes = evidence.experts(f, params)
            for suffix, pulse in [("precise", 0), ("rhythm", 0.30)]:
                accepted = evidence.select(
                    t, j, f, local, trees, bayes, len(flux), pulse_weight=pulse
                )
                label = ("mono" if key == "f" else "stereo") + "_" + suffix
                report[label] = metrics(row, *np.nonzero(accepted))
        reports.append((name, report))
    for group in ("all", "real", "synthetic", "03", "04", "15", "16"):
        rows = [
            r
            for name, r in reports
            if group == "all"
            or name.startswith("BSED-" + group + "_")
            or (
                group in ("real", "synthetic")
                and name.endswith("_Synth") == (group == "synthetic")
            )
        ]
        print(
            json.dumps(
                {
                    "group": group,
                    "n": len(rows),
                    **{k: pooled([r[k] for r in rows]) for k in rows[0]},
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    run(parser.parse_args().root)
