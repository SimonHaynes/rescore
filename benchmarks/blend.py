"""Evaluate the recovery blend before beat quantisation and single-line decoding."""

import json
from pathlib import Path

import numpy as np
import torch

from rescore.transcriber.networks import context_features, voice_probabilities
from rescore.transcriber.recover import blend_pitches, blend_roles, load_voice_model
from benchmarks import bsed, harmonics


def main():
    torch.set_num_threads(3)
    net = load_voice_model()
    cache = Path.home() / ".cache/rescore/v6"
    rows = []
    for rec in bsed.recordings("data/BSED_1.0"):
        if not bsed.is_test(rec):
            continue
        args, truth = harmonics.inputs(cache / (rec.stem + ".npz"), True)
        pred = voice_probabilities(net, context_features(*args))
        pooled, low, inner = blend_roles(blend_pitches(args[0], pred))
        stats = harmonics.measure(pooled >= 0.45, truth)
        lowest = (np.arange(low.shape[1]) == low.argmax(1)[:, None]) & (
            low.max(1, keepdims=True) > 0.25
        )
        for label, ref, estimate in zip(
            ("lowest_head", "interior_head"),
            harmonics.extrema(truth),
            (lowest, inner >= 0.5),
            strict=True,
        ):
            stats[label] = (
                2 * (ref & estimate).sum() / max(1, ref.sum() + estimate.sum())
            )
        rows.append(stats)
    print(
        json.dumps(
            dict(
                method="recovery_blend",
                count=len(rows),
                **{
                    k: round(100 * float(np.mean([r[k] for r in rows])), 2)
                    for k in rows[0]
                },
            )
        )
    )


if __name__ == "__main__":
    main()
