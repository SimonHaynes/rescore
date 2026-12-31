"""Optimistic coverage before filtering, using the cached version 8 proposals."""

import json

import numpy as np

from rescore.transcriber.orchestral import STEP
from benchmarks import boundaries, bsed
from benchmarks.articulation import ROOT
from benchmarks.attack_groups import breakdown
from benchmarks.evidence import OUT, pooled


def coverage(notes, predictions, frames):
    # Relax timing by the allowed movement, ignoring conflicts after movement
    # and clipping at the recording boundaries. Each proposal can match once.
    tolerance = 0.05 + frames * STEP
    refs = {(a, p) for a, b, p in notes}
    hits = boundaries.matched_attacks(refs, predictions, tolerance)
    return dict(
        recall=len(hits) / max(1, len(refs)),
        **breakdown(notes, predictions, tolerance),
    )


def main():
    scores = {0: [], 3: []}
    for path in bsed.recordings(ROOT):
        if not bsed.is_test(path):
            continue
        notes = [(a, b, p) for a, b, p in boundaries.notes(ROOT, path) if b > a >= 0]
        with np.load(OUT / (path.stem + ".candidates.npz")) as z:
            proposals = list(zip(z["t"] * STEP, z["j"] + 24, strict=True))
        for frames, rows in scores.items():
            rows.append(coverage(notes, proposals, frames))
    for frames, rows in scores.items():
        print(json.dumps(dict(movement_frames=frames, n=len(rows), **pooled(rows))))


if __name__ == "__main__":
    main()
