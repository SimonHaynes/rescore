"""Compare onset quantisation before fitting or assigning the note values."""

import argparse

import numpy as np

from rescore.transcriber import score_clock as clock, extract
from benchmarks.written_eval import WORK, beat_grid, measured, records, reference, save, summarize
from benchmarks.written_metrics import written_metrics
from benchmarks.written_notes import read_notes


def inferred(notes, grid):
    beats = grid["beats"]
    scale = clock.pulse_scale(notes, beats, grid["meter"])
    _, times, mass = clock.clusters(notes)
    return clock.refine(clock.retime(beats, scale), times, mass), scale


def trial(row):
    notes = read_notes(row)
    ref = reference(row)
    grid = beat_grid(row)
    b, scale = inferred(notes, grid)
    q = clock.beat_position([n["start"] for n in notes], b)
    t, step, ends = clock.quantize(notes, b)
    scores = {}
    extract.snap(notes, b)
    old = np.array([n["tick"] / extract.DIV * clock.DIV for n in notes])
    for name, pos in (("individual",old), ("binary",np.rint(q*4)*12), ("joint",t)):
        duration = np.maximum(3, np.rint((ends-pos)/3)*3)
        items = [{**n,"quarter":a/clock.DIV,"duration":d/clock.DIV} for n,a,d in zip(notes,pos,duration,strict=True)]
        scores[name] = written_metrics(ref,items)
    return measured(row, scores)


def run(split):
    results = [trial(row) for row in records(split)]
    summary = summarize(results)
    save(WORK / f"quantize-{split}.json",{"summary":summary,"recordings":results})
    for key in results[0]["scores"]:
        print(key, {k:v[key]["spacing_f1"] for k,v in summary.items()})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=["dev","train","regression"])
    run(**vars(parser.parse_args()))
