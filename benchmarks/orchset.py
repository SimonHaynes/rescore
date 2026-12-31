"""Compare quantised lead lines against the unmodified Orchset melody annotations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from rescore.transcriber.audio import decode, predict
from rescore.transcriber.salience import harmonic_salience
from rescore.transcriber.lead_sheet import DIV, reduce_frames

DEVELOPMENT = ("Beethoven", "Brahms", "Dvorak")


def melody_at(sheet, times):
    beats = sheet["beats"]
    ticks = (len(beats) - 1) * DIV
    line = np.zeros(ticks + 1, dtype=int)
    for i, bar in enumerate(sheet["bars"]):
        for t, d, p in bar["melody"]:
            start = i * sheet["meter"] * DIV + t
            line[start : start + d] = p
    index = np.interp(times, beats, np.arange(len(beats)) * DIV, left=ticks)
    return line[index.astype(int)]


def accuracy(sheet, times, freq):
    pred = melody_at(sheet, times)
    return contour_accuracy(pred, freq)


def contour_accuracy(pred, freq):
    voiced = freq > 0
    pitch = 69 + 12 * np.log2(freq[voiced] / 440)
    diff = pred[voiced] - pitch
    exact = abs(diff) < 0.5
    chroma = (abs((diff + 6) % 12 - 6) < 0.5) & (pred[voiced] > 0)
    overall = (exact.sum() + np.sum(pred[~voiced] == 0)) / len(freq)
    return np.array([exact.mean(), chroma.mean(), overall])


def midi_notes(path):
    import mido

    time = 0
    active = {}
    notes = []
    for message in mido.MidiFile(path):
        time += message.time
        if message.type == "note_on" and message.velocity:
            active[message.note] = time
        elif message.type in ("note_on", "note_off"):
            notes.append([active.pop(message.note), time, message.note])
    return np.array(notes)


def note_scores(sheet, reference):
    """One-to-one F1 for attacks, and for notes with both boundaries correct."""
    notes = []
    ticks = np.arange(len(sheet["beats"])) * DIV
    for i, bar in enumerate(sheet["bars"]):
        for t, d, pitch in bar["melody"]:
            a = i * DIV * sheet["meter"] + t
            start, stop = np.interp([a, a + d], ticks, sheet["beats"])
            notes.append([start, stop, pitch])
    return event_scores(notes, reference)


def event_scores(notes, reference):
    if not len(notes):
        return [0, 0]
    start, end, pitch = reference.T
    on, off, predicted = np.array(notes).T
    onset = (abs(start[:, None] - on) <= 0.05) & (pitch[:, None] == predicted)
    release = abs(end[:, None] - off) <= np.maximum(0.05, 0.2 * (end - start))[:, None]
    return [
        2
        * matches[linear_sum_assignment(~matches)].sum()
        / (len(notes) + len(reference))
        for matches in (onset, onset & release)
    ]


def measure(source, notes=False):
    audio = decode(source)
    n, o = predict(audio)
    baseline = reduce_frames(source.stem, n, o, audio=audio)
    peaks = harmonic_salience(audio, len(n))
    proposed = reduce_frames(source.stem, n, o, audio=audio, harmonics=peaks)
    structured = reduce_frames(
        source.stem, n, o, audio=audio, harmonics=peaks, structured=True
    )
    times, hz = np.loadtxt(source.parents[2] / "GT" / (source.stem + ".mel")).T
    sheets = (baseline, proposed, structured)
    stats = np.array([accuracy(s, times, hz) for s in sheets])
    if notes:
        reference = midi_notes(source.parents[2] / "midi" / (source.stem + ".mid"))
        stats = np.column_stack((stats, [note_scores(s, reference) for s in sheets]))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orchset", type=Path)
    parser.add_argument(
        "--notes", action="store_true", help="Compare against MIDI too (requires mido)"
    )
    args = parser.parse_args()
    results = {"development": [], "held_out": []}
    sources = sorted((args.orchset / "audio/mono").glob("*.wav"))
    if len(sources) != 64:
        parser.error("Point to the Orchset directory with 64 mono WAV files")
    for source in sources:
        subset = "development" if source.name.startswith(DEVELOPMENT) else "held_out"
        results[subset].append(measure(source, args.notes))
    for subset, items in results.items():
        stats = np.mean(items, axis=0) * 100
        print(
            json.dumps(
                {
                    "subset": subset,
                    "count": len(items),
                    "metrics": ["pitch", "chroma", "overall"]
                    + (["onset_f1", "note_f1"] if args.notes else []),
                    "basic": stats[0].round(2).tolist(),
                    "hybrid": stats[1].round(2).tolist(),
                    "structured": stats[2].round(2).tolist(),
                    "structured_over_hybrid": int(
                        sum(c[0] > b[0] for _, b, c in items)
                    ),
                    "improved_pitch": int(sum(b[0] > a[0] for a, b, _ in items)),
                }
            )
        )


if __name__ == "__main__":
    main()
