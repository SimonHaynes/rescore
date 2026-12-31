"""Equal-update small-network comparison of synthetic, concert and mixed training."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from rescore.transcriber import listener
from rescore.transcriber.audio import HOP, RATE, decode
from rescore.transcriber.orchestral import PART_PITCHES
from benchmarks import boundaries, bsed
from benchmarks.articulation import ROOT, validation
from benchmarks.evidence import metrics, pooled
from benchmarks.listener import WORK, sample, train

CACHE = WORK / "transfer"


def spectrum(audio):
    """Independent spectral input with no learned features or external models."""
    size = 2048
    padded = np.pad(audio, size // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[:: 2 * HOP]
    freq = 440 * 2 ** ((PART_PITCHES - 69) / 12)
    bins = np.rint(freq[:, None] * np.arange(1, 8) * size / RATE).astype(int)
    out = []
    taper = np.hanning(size).astype(np.float32)
    for start in range(0, len(frames), 256):
        spec = rfft(frames[start : start + 256] * taper)
        mag = abs(spec)
        valid = bins < size // 2
        ids = bins.clip(max=size // 2)
        energy = maximum_filter1d(mag, 3, axis=1)[:, ids] * valid
        peak = mag.max(1, keepdims=True)[:, :, None] + 1e-6
        floor = uniform_filter1d(mag, 31, axis=1)[:, ids]
        level = np.log1p(80 * energy / peak)
        ratio = np.log1p(energy / (floor + 0.01 * peak))
        out.append(np.concatenate([level, ratio], axis=2))
    x = np.concatenate(out)
    return np.concatenate([x, np.diff(x, axis=0, prepend=x[:1])], axis=2).astype(
        np.float16
    )


def cache(path):
    CACHE.mkdir(exist_ok=True, parents=True)
    out = CACHE / (path.stem + ".npy")
    if not out.is_file():
        x = spectrum(decode(path))
        temp = out.with_suffix(".part.npy")
        np.save(temp, x)
        temp.replace(out)
    return np.load(out, mmap_mode="r")


def prepare(root):
    for path in bsed.recordings(root):
        if not bsed.is_test(path):
            cache(path)
    print("BSED development inputs ready", flush=True)
    for i, path in enumerate(sorted((WORK / "synthetic").glob("clip_*.wav"))):
        if path.with_suffix(".npy").exists():
            cache(path)
        if i % 10 == 9:
            print("synthetic", i + 1, flush=True)


def run(root, steps):
    paths = [p for p in bsed.recordings(root) if not bsed.is_test(p)]
    dev = [p for p in paths if validation(p)]
    real = [
        sample(cache(p), boundaries.notes(root, p)) for p in paths if not validation(p)
    ]
    fake = []
    duration = 0
    # Names in the release lack reliable composer metadata. Exclude all
    # ambiguous symphony numbers 1 to 9, including possible reserved works.
    manifest = (WORK / "synthetic" / "manifest.jsonl").read_text().splitlines()
    for line in manifest:
        entry = json.loads(line)
        if re.search(r"symphony_0?[1-9]_", entry["source"]):
            continue
        p = WORK / "synthetic" / entry["file"]
        labels = np.load(p.with_suffix(".npy"))
        item = sample(cache(p), labels[:, :3])
        if len(item[2]):
            fake.append(item)
            duration += sf.info(p).duration
    if not fake:
        raise ValueError("No synthetic training files")
    for name, data, pre in [
        ("real", real, None),
        ("synthetic", fake, None),
        ("transfer", real, fake),
    ]:
        model = train(data, steps=steps, pretrain=pre)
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
                    steps=steps,
                    n_real=len(real) if name != "synthetic" else 0,
                    synthetic_seconds=round(duration) if name != "real" else 0,
                    dev=len(rows),
                    **pooled(rows),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--steps", type=int, default=480)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args.root)
    else:
        run(args.root, args.steps)
