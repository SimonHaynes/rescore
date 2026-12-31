"""Measure metrical level and timing separately from the attack detector."""

import argparse
import json

import numpy as np

from rescore.transcriber import score_clock as clock
from benchmarks.written_eval import (
    WORK, beat_grid, measured, notation_control, records, reference, save, summarize,
    written_metrics,
)
from benchmarks.written_notes import read_notes


def reference_scale(ref, beats):
    """Diagnostic oracle only. This uses target annotations, never the predictor."""
    t = np.array([n["start"] for n in ref])
    q = np.array([n["quarter"] for n in ref])
    rate = np.ptp(q) / max(.01, np.ptp(clock.beat_position(t, beats)))
    return float(clock.SCALES[np.argmin(np.abs(np.log(clock.SCALES / max(.01, rate))))])


def run(split):
    result = []
    scales = []
    for row in records(split):
        grid, ref, notes = beat_grid(row), reference(row), read_notes(row)
        beats = np.asarray(grid["beats"])
        scale = clock.pulse_scale(notes, beats, grid["meter"])
        true = reference_scale(ref, beats)
        scales.append([row["id"], scale, true])
        _, t, mass = clock.clusters(notes)
        scores = {}
        for name, factor in (("tracked", 1), ("inferred", scale), ("oracle", true)):
            edges = clock.retime(beats, factor)
            for which, b in (("", edges), ("_refined", clock.refine(edges, t, mass))):
                out = notation_control([n.copy() for n in notes], {"beats": b})
                scores[name+which] = written_metrics(ref, out)
        result.append(measured(row, scores))
    summary = summarize(result)
    save(WORK / f"clock-{split}.json", {"summary": summary, "recordings": result, "scales": scales})
    print(f"scale correct {sum(a==b for _,a,b in scales)}/{len(scales)}")
    for key in result[0]["scores"]:
        print(key, json.dumps({k: v for k,v in summary["all"][key].items()
                              if k in ("joint_f1","duration_accuracy","spacing_f1","onset_f1")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train","dev","regression"], default="dev")
    run(**vars(parser.parse_args()))
