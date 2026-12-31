"""Compare the shipped transcription paths on the 43 reserved Orchset clips."""

import argparse
import json
from pathlib import Path

import numpy as np

from rescore.transcriber.networks import DEFAULT_WEIGHTS, load_models
from rescore.transcriber.orchestral import infer
from rescore.transcriber.lead_sheet import reduce_frames
from benchmarks.orchset import (
    DEVELOPMENT,
    contour_accuracy,
    event_scores,
    melody_at,
    midi_notes,
    note_scores,
)
from benchmarks.train import orchset_frames


def sampled_track(events, times):
    pitch = np.zeros(len(times), dtype=int)
    for a, b, p, _ in events:
        start, end = np.searchsorted(times, [a, b])
        pitch[start:end] = p
    return pitch


def metrics(pred, hz, notes):
    voiced = hz > 0
    return {
        **dict(
            zip(("pitch", "chroma", "overall"), contour_accuracy(pred, hz), strict=True)
        ),
        "onset_f1": notes[0],
        "note_f1": notes[1],
        "voice_recall": np.mean(pred[voiced] > 0),
        "voice_false_alarm": np.mean(pred[~voiced] > 0) if (~voiced).any() else np.nan,
    }


def measure(path, models):
    audio, n, o, h = orchset_frames(path)
    args = {"audio": audio, "harmonics": h}
    baseline = reduce_frames(path.stem, n, o, structured=True, **args)
    estimate = infer(models, audio, n, o, h)
    sheet = reduce_frames(path.stem, n, o, orchestra=estimate, **args)
    root = path.parents[2]
    times, hz = np.loadtxt(root / "GT" / (path.stem + ".mel")).T
    ref = midi_notes(root / "midi" / (path.stem + ".mid"))
    track = sheet["detected_parts"]["contour"]
    return {
        "structured": metrics(
            melody_at(baseline, times), hz, note_scores(baseline, ref)
        ),
        "contour": metrics(
            sampled_track(track, times), hz, event_scores([n[:3] for n in track], ref)
        ),
        "orchestral": metrics(melody_at(sheet, times), hz, note_scores(sheet, ref)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/Orchset"))
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()
    models = load_models(args.weights)
    paths = [
        p
        for p in sorted((args.root / "audio/mono").glob("*.wav"))
        if not p.name.startswith(DEVELOPMENT)
    ]
    if len(paths) != 43:
        parser.error("Expected 43 held-out Orchset files")
    results = [measure(path, models) for path in paths]
    summary = {"subset": "held_out", "count": len(paths)}
    for name in results[0]:
        summary[name] = {
            k: round(100 * float(np.nanmean([r[name][k] for r in results])), 2)
            for k in results[0][name]
        }
    summary["clips_with_rests"] = sum(
        int(np.isfinite(r["structured"]["voice_false_alarm"])) for r in results
    )
    summary["improved_pitch"] = sum(
        int(r["orchestral"]["pitch"] > r["structured"]["pitch"]) for r in results
    )
    summary["improved_note_f1"] = sum(
        int(r["orchestral"]["note_f1"] > r["structured"]["note_f1"]) for r in results
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
