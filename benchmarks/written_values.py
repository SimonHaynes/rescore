"""Learn note values only on the fit works and evaluate independent predictions."""

import argparse
from pathlib import Path

import numpy as np

from rescore.transcriber import score_clock as clock, score_values as values
from benchmarks.written_attacks import publish
from benchmarks.written_clock import reference_scale
from benchmarks.written_eval import (
    CACHE, WORK, beat_grid, maps, measured, records, reference, save, summarize,
)
from benchmarks.written_learn import fit
from benchmarks.written_metrics import match_events, written_metrics
from benchmarks.written_notes import read_notes
from benchmarks.written_quantize import inferred


def prepare(row, training, method):
    grid, notes, ref = beat_grid(row), read_notes(row), reference(row)
    if training:
        # Align score values with the acoustic pulse during fitting only.
        raw = grid["beats"]
        scale = reference_scale(ref, raw)
        _, times, mass = clock.clusters(notes)
        beats = clock.refine(clock.retime(raw, scale), times, mass)
    else:
        beats, scale = inferred(notes, grid)
    ticks = values.positions(notes, beats, method)
    return ref, notes, beats, ticks


def sample(row, method, *, phrase=False):
    ref, notes, beats, ticks = prepare(row, True, method)
    pairs = match_events(ref, notes)
    ids = np.array([j for _, j in pairs], dtype=int)
    target = np.array([ref[i]["duration"] for i, _ in pairs]) * clock.DIV
    distance = np.abs(target[:,None] - values.VALUES)
    keep = distance.min(1) < 1.5
    if phrase:
        from rescore.transcriber.score_duration import PhraseValues

        evidence = PhraseValues(notes, beats, ticks, maps(row))
    else:
        evidence = values.ValueEvidence(notes, beats, ticks)
    features = evidence.features(ids[keep])
    y = np.argmin(distance[keep], axis=1)[:,None] == np.arange(len(values.VALUES))
    return features, y.ravel()


def estimate(notes, ticks, durations):
    return [{**note, "quarter": t/clock.DIV, "duration": d/clock.DIV}
            for note, t, d in zip(notes, ticks, durations, strict=True)]


def model_path(stage, name, method):
    return CACHE / "models" / f"values-{name}-{method}-{stage}.npz"


def run(split, method):
    train = records("train", "dev") if split == "regression" else records("train")
    rows = [sample(r, method) for r in train]
    x, y = [np.concatenate(a) for a in zip(*rows, strict=True)]
    del rows
    print(len(train), "training clips, candidates", x.shape, "labels", y.sum(), flush=True)
    models = {}
    for name, features in (("release", x[:, :23]), ("context", x)):
        params = fit(features, y)
        publish(model_path(split, name, method), **params)
        models[name] = params
        print("trained", name, flush=True)
    del x, y
    results = []
    for row in records(split):
        ref, notes, beats, ticks = prepare(row, False, method)
        # Same onset hypotheses across conditions. No part clipping here.
        starts = np.array([n["start"] for n in notes])
        ends = np.array([n["end"] for n in notes])
        raw = (clock.beat_position(ends, beats) - clock.beat_position(starts, beats)) * clock.DIV
        length = values.VALUES[np.abs(values.VALUES - raw[:,None]).argmin(1)]
        scores = {"nearest": written_metrics(ref, estimate(notes, ticks, length))}
        for name, params in models.items():
            posterior = values.probabilities(notes, beats, ticks, params, context=name=="context")
            chosen = values.choose(ticks, posterior, (len(beats)-1)*clock.DIV)
            scores[name] = written_metrics(ref, estimate(notes, ticks, chosen))
        results.append(measured(row, scores))
    summary = summarize(results)
    save(WORK / f"values-{method}-{split}.json", {"summary": summary, "recordings": results})
    for key in results[0]["scores"]:
        print(key, {k: (v[key]["joint_f1"], v[key]["duration_accuracy"]) for k,v in summary.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev","regression"], default="dev")
    parser.add_argument("--method", choices=["joint","individual"], default="joint")
    run(**vars(parser.parse_args()))
