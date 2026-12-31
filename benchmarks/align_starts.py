"""Known MIDI alignment, including a deliberate mismatch for every performance."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rescore.transcriber import articulation, attack_window, evidence
from rescore.transcriber.audio import decode
from rescore.transcriber.score_guide import align, apply_alignment, midi_notes
from benchmarks import bsed
from benchmarks.articulation import CACHE, ROOT, validation
from benchmarks.boundaries import notes, timed_counts
from benchmarks.evidence import OUT, metrics


def main(root=ROOT, rhythm=False):
    torch.set_num_threads(1)
    files = {
        int(p.stem[5:7]): p for p in (root / "01_ScoreData/MIDI").glob("BSED-*.mid")
    }
    for dev in [True, False]:
        ids = [3, 4, 15, 16] if dev else [9, 10, 13, 14, 17, 18]
        net = articulation.load(
            CACHE / "dev.safetensors" if dev else articulation.WEIGHTS
        )
        if rhythm:
            params = evidence.load(OUT / "dev.npz" if dev else evidence.WEIGHTS)
            window = attack_window.load(
                OUT / "window-dev.safetensors" if dev else attack_window.WEIGHTS
            )
        for p in bsed.recordings(root):
            if not (validation(p) if dev else bsed.is_test(p)):
                continue
            excerpt = int(p.stem[5:7])
            with np.load(CACHE / (p.stem + ".npz")) as z:
                x = z["x"].astype(np.float32)
            pred = articulation.predict(net, x)
            base = (
                evidence.detect(x, pred, decode(p), params, window)
                if rhythm
                else articulation.peaks(pred, x[:, :, 0])
            )
            row = {"notes": [(a, b, j) for a, b, j in notes(root, p) if b > a >= 0]}
            ref = [(a, j) for a, b, j in row["notes"]]
            baseline = metrics(row, *np.nonzero(base))
            for other in [excerpt, ids[(ids.index(excerpt) + 1) % len(ids)]]:
                score = midi_notes(files[other])
                estimates, confidence = align(
                    score, pred[:, :, 0], np.maximum(pred[:, :, 3], pred[:, :, 4])
                )
                guided, report = apply_alignment(
                    estimates, confidence, pred[:, :, 0], base
                )
                t, j = np.nonzero(guided)
                scores = metrics(row, t, j)
                h, n, k = timed_counts(ref, estimates)
                print(
                    json.dumps(
                        {
                            "split": "dev" if dev else "regression",
                            "name": p.stem,
                            "correct": excerpt == other,
                            "score": other,
                            "f1": round(200 * h / (n + k), 2),
                            "guided_f1": round(100 * scores["f1"], 2),
                            **report,
                            **(
                                {
                                    "baseline_f1": round(100 * baseline["f1"], 2),
                                    "baseline_repeat": round(
                                        100 * baseline["repeat_recall"], 2
                                    ),
                                    "guided_repeat": round(
                                        100 * scores["repeat_recall"], 2
                                    ),
                                }
                                if rhythm
                                else {}
                            ),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=ROOT, type=Path)
    parser.add_argument(
        "--rhythm",
        action="store_true",
        help="Evaluate the version 8 rhythm-aware detector.",
    )
    args = parser.parse_args()
    main(args.root, args.rhythm)
