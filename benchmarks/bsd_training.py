"""Train the spectral listener on a separate subset of BSD concert performances."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from safetensors.torch import save_file
from scipy.fft import rfft

from rescore.transcriber import listener
from rescore.transcriber.audio import RATE
from benchmarks import boundaries, bsed
from benchmarks.articulation import validation
from benchmarks.bsd_subset import ROOT, SOURCES
from benchmarks.evidence import metrics, pooled
from benchmarks.listener import WORK, sample, train
from benchmarks.transfer import cache, spectrum

DEST = WORK / "concert"


def detuning(x):
    """Circular mean of octave-independent tuning on strong spectral peaks."""
    size = 4096
    if len(x) < size:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::size]
    mag = abs(rfft(frames * np.hanning(size).astype(np.float32)))
    mid = mag[:, 1:-1]
    i, j = np.where(
        (mid > mag[:, :-2])
        & (mid >= mag[:, 2:])
        & (mid > mag.max(1, keepdims=True) * 0.07)
    )
    j += 1
    if not len(j):
        return 0.0
    a, b, c = [np.log(mag[i, j + k] + 1e-9) for k in (-1, 0, 1)]
    freq = (j + 0.5 * (a - c) / np.minimum(-1e-6, a - 2 * b + c)) * RATE / size
    keep = (freq > 140) & (freq < 3500)
    if not keep.any():
        return 0.0
    phase = 12 * np.log2(freq[keep] / 440)
    center = np.average(
        np.exp(2j * np.pi * phase), weights=np.sqrt(mag[i[keep], j[keep]])
    )
    return float(np.angle(center) / (2 * np.pi)) if abs(center) > 0.2 else 0.0


def prepare(path):
    dest = DEST / path.stem
    dest.mkdir(exist_ok=True, parents=True)
    refs = list(boundaries.notes(ROOT, path))
    duration = sf.info(path).duration
    rows = []
    with sf.SoundFile(path) as f:
        for start in range(0, int(duration), 30):
            if duration - start < 5:
                break
            out = dest / f"{start}.npy"
            info = out.with_suffix(".json")
            if not out.exists() or not info.exists():
                f.seek(start * f.samplerate)
                x = f.read(f.samplerate * 30, dtype="float32", always_2d=True).mean(1)
                x = soxr.resample(x, f.samplerate, RATE)
                shift = detuning(x)
                factor = 2 ** (shift / 12)
                tuned = soxr.resample(x, RATE, RATE * factor)
                np.save(out, spectrum(tuned))
                info.write_text(json.dumps({"seconds": len(x) / RATE, "shift": shift}))
            item = json.loads(info.read_text())
            factor = 2 ** (item["shift"] / 12)
            labels = [
                ((a - start) * factor, (b - start) * factor, p)
                for a, b, p in refs
                if start <= a < start + 30 and b > a
            ]
            if labels:
                rows.append((out, labels, item))
    return rows


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--bsed-root", type=Path, default=Path("data/BSED_1.0"))
    parser.add_argument("--steps", type=int, default=480)
    args = parser.parse_args()
    torch.set_num_threads(1)
    clips = []
    for item in SOURCES:
        path = ROOT / "02_Audio/wav_44100" / ("Beethoven_Op" + item + ".wav")
        if not path.exists():
            if args.prepare:
                continue
            raise FileNotFoundError(path)
        clips.extend(prepare(path))
    if args.prepare:
        print("Prepared", len(clips), "clips")
        return
    data = [sample(np.load(p, mmap_mode="r"), notes) for p, notes, _ in clips]
    data = [r for r in data if len(r[2])]
    root = args.bsed_root
    paths = [p for p in bsed.recordings(root) if not bsed.is_test(p)]
    dev = [p for p in paths if validation(p)]
    base = [
        sample(cache(p), boundaries.notes(root, p)) for p in paths if not validation(p)
    ]
    for name, training, pre in [("bsd", data, None), ("bsd_then_clips", base, data)]:
        model = train(training, steps=args.steps, pretrain=pre)
        save_file(model.state_dict(), str(WORK / (name + ".safetensors")))
        rows = []
        for p in dev:
            notes = [(a, b, j) for a, b, j in boundaries.notes(root, p) if b > a >= 0]
            score = listener.strength(listener.predict(model, cache(p)))
            rows.append(
                metrics({"notes": notes}, *np.nonzero(listener.peaks(score, 0.5)))
            )
        print(
            json.dumps(
                dict(
                    training=name,
                    steps=args.steps,
                    seconds=round(sum(r[2]["seconds"] for r in clips)),
                    dev=len(rows),
                    **pooled(rows),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
