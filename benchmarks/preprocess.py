"""Small, reproducible preprocessing oracle benchmark.

The detector and peak rule are deliberately fixed; this is an experiment, not a
parameter search.  The synthetic fixture is the same FluidSynth exercise used
by :mod:`benchmarks.separation`.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, istft, stft

from rescore.transcriber.audio import HOP, RATE, predict
from benchmarks.separation import ROLES, synthesize

PEAK_DISTANCE = 2
PEAK_PROMINENCE = 0.15


def _truth(sheet):
    return [
        (round((i * 16 + t) * RATE / 8), p)
        for i, b in enumerate(sheet["bars"])
        for role in ROLES
        for t, d, p in b[role]
    ]


def _events(audio):
    note, onset = predict(np.asarray(audio, dtype=np.float32))
    result = []
    for pitch in range(onset.shape[1]):
        peaks = find_peaks(
            onset[:, pitch], distance=PEAK_DISTANCE, prominence=PEAK_PROMINENCE
        )[0]
        result.extend(
            (int(i * HOP), pitch)
            for i in peaks
            if note[max(0, i - 1) : i + 2, pitch].max() >= 0.3
        )
    return result


def hpss(audio):
    _, _, z = stft(audio, fs=RATE, nperseg=1024, noverlap=768)
    magnitude = np.abs(z)
    harmonic = median_filter(magnitude, size=(1, 17))
    percussive = median_filter(magnitude, size=(17, 1))
    hm = harmonic**2 / (harmonic**2 + percussive**2 + 1e-12)
    pm = 1 - hm
    _, harmonic_audio = istft(z * hm, fs=RATE, nperseg=1024, noverlap=768)
    _, percussive_audio = istft(z * pm, fs=RATE, nperseg=1024, noverlap=768)
    n = len(audio)
    return harmonic_audio[:n], percussive_audio[:n]


def score(events, truth, tolerance=None):
    tolerance = round(0.05 * RATE) if tolerance is None else tolerance
    remaining = list(truth)
    hit = 0
    for sample, pitch in sorted(events):
        candidates = [
            (abs(sample - s), j)
            for j, (s, p) in enumerate(remaining)
            if p == pitch and abs(sample - s) <= tolerance
        ]
        if candidates:
            _, j = min(candidates)
            remaining.pop(j)
            hit += 1
    precision = hit / len(events) if events else 0.0
    recall = hit / len(truth) if truth else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "events": len(events),
        "truth": len(truth),
    }


def _fixture():
    bars = []
    for bass, middle, high in [
        (48, 64, 72),
        (45, 64, 76),
        (41, 60, 69),
        (43, 59, 71),
    ] * 2:
        bars.append(
            {
                "melody": [
                    [0, 4, high],
                    [4, 2, high + 2],
                    [6, 2, high],
                    [8, 8, high - 2],
                ],
                "response": [[2, 6, middle], [10, 6, middle - 2]],
                "bass": [[0, 16, bass]],
            }
        )
    return {"meter": 4, "beats": [i / 2 for i in range(33)], "bars": bars}


def _mp3(audio, bitrate, directory):
    source = directory / "source.wav"
    encoded = directory / f"audio-{bitrate}.mp3"
    decoded = directory / f"audio-{bitrate}.wav"
    sf.write(source, audio, RATE)
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-ar",
            "44100",
            "-b:a",
            f"{bitrate}k",
            str(encoded),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(encoded), str(decoded)],
        check=True,
    )
    x, rate = sf.read(decoded, dtype="float32")
    x = soxr.resample(x, rate, RATE)
    # Verify and compensate the codec's small encoder delay on a bounded window.
    window = min(len(x), len(audio), RATE * 2)
    correlation = np.correlate(x[:window], audio[:window], mode="full")
    lag = int(np.argmax(correlation) - window + 1)
    if lag > 0:
        x = x[lag:]
    elif lag < 0:
        x = np.pad(x, (-lag, 0))
    return np.pad(x[: len(audio)], (0, max(0, len(audio) - len(x))))


def run():
    sheet = _fixture()
    truth = _truth(sheet)
    with tempfile.TemporaryDirectory() as d:
        stems = [
            synthesize(sheet, role, key, Path(d))
            for role, key in zip(ROLES, ("fl", "cl", "bn"), strict=True)
        ]
        mix = np.sum(stems, axis=0)
        rows = [{"variant": "mono_mix", **score(_events(mix), truth)}]
        merged = []
        for stem in stems:
            merged.extend(_events(stem))
        rows.append({"variant": "true_stems_merged", **score(merged, truth)})
        harmonic, percussive = hpss(mix)
        assert np.max(np.abs(harmonic + percussive - mix)) < 1e-4
        rows.append({"variant": "median_harmonic", **score(_events(harmonic), truth)})
        rows.append({"variant": "percussive_only", **score(_events(percussive), truth)})
        for bitrate in (64, 128, 256):
            compressed = _mp3(mix, bitrate, Path(d))
            rows.append(
                {
                    "variant": f"mp3_{bitrate}",
                    **score(_events(compressed), truth),
                    "samples": len(compressed),
                }
            )
        return rows


def main():
    for row in run():
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
