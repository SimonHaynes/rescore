"""Compare attack detectors using the same BSED recordings and pitch-onset matching."""

import argparse
import json
from pathlib import Path

import mido
import numpy as np
import torch

from rescore.transcriber import articulation as art
from rescore.transcriber.networks import context_features, voice_probabilities
from rescore.transcriber.orchestral import STEP
from rescore.transcriber.recover import blend_pitches, blend_roles, load_voice_model
from benchmarks import boundaries, bsed, harmonics
from benchmarks.articulation import CACHE, ROOT, sample, validation


def mn_attacks(path, root):
    midi = Path(root) / "04_Extra/transcriptions_MN-Transcriber" / (path.stem + ".mid")
    result = []
    clock = 0
    for msg in mido.MidiFile(midi):
        clock += msg.time
        if msg.type == "note_on" and msg.velocity and 24 <= msg.note <= 99:
            result.append((clock, msg.note))
    return result


def metrics(truth, detected, native, times=None):
    if times is None:
        times = [(f * STEP, p + 24) for f, p in zip(*np.nonzero(detected), strict=True)]
    else:
        detected = np.zeros_like(truth)
        for clock, p in times:
            frame = round(clock / STEP)
            if 0 <= frame < len(truth):
                detected[frame, p - 24] = True
    h, r, s = boundaries.attack_counts(truth, detected, STEP)
    hits, n, k = boundaries.timed_counts(native, times)
    return {
        "grid_f1": 2 * h / max(1, r + s),
        "precision": hits / max(1, k),
        "recall": hits / max(1, n),
        "f1": 2 * hits / max(1, n + k),
    }


def frame_f1(ref, est):
    return 2 * (ref & est).sum() / max(1, ref.sum() + est.sum())


def estimate(root, dev):
    torch.set_num_threads(3)
    model = art.load(CACHE / "dev.safetensors" if dev else art.WEIGHTS)
    v6 = load_voice_model()
    rows = []
    for path in bsed.recordings(root):
        if not (validation(path) if dev else bsed.is_test(path)):
            continue
        x, y, starts = sample(path, root)
        x = x.astype(np.float32)
        pred = art.predict(model, x)
        args, _ = harmonics.inputs(CACHE.parent / "v6" / (path.stem + ".npz"), True)
        v6_pred = blend_pitches(
            args[0], voice_probabilities(v6, context_features(*args))
        )
        old = v6_pred[:, :, 0]
        # Use the v6 threshold, preserving its original frame-rise convention.
        prev = np.diff((old >= 0.45).astype(np.int8), axis=0, prepend=0) > 0
        native = [
            (at, p) for at, end, p in boundaries.notes(root, path) if end > at >= 0
        ]
        data = {
            "v6": metrics(starts, prev, native),
            "v7": metrics(starts, art.peaks(pred, x[:, :, 0]), native),
            "mn_midi": metrics(starts, None, native, mn_attacks(path, root)),
        }
        for key, values in [("v6", v6_pred), ("v7", art.combine(v6_pred, pred))]:
            active, bass, inner = blend_roles(values)
            bottom = (np.arange(76) == bass.argmax(1)[:, None]) & (
                bass.max(1, keepdims=True) > 0.25
            )
            data[key].update(
                pitch=frame_f1(y[:, :, 0], active >= 0.45),
                lowest=frame_f1(y[:, :, 1], bottom),
                inner=frame_f1(y[:, :, 2], inner >= 0.5),
            )
        rows.append((path, data))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    rows = estimate(ROOT, args.dev)
    for group in ("all", "real", "synthetic"):
        scores = [
            d
            for p, d in rows
            if group == "all" or p.stem.endswith("_Synth") == (group == "synthetic")
        ]
        averages = {
            m: {
                k: round(100 * float(np.mean([d[m][k] for d in scores])), 2)
                for k in scores[0][m]
            }
            for m in scores[0]
        }
        print(
            json.dumps(
                dict(
                    group=group,
                    n=len(scores),
                    improved=sum(r["v7"]["f1"] > r["v6"]["f1"] for r in scores),
                    **averages,
                )
            )
        )


if __name__ == "__main__":
    main()
