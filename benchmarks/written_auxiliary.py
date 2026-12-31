"""Prepare independent one-minute training windows from the older local BSD subset.

Only symphonies 1, 3 and 5 are allowed here. This script does not download audio.
It caches a window after its acoustic and beat models succeed, so previously
completed windows need no inference after a restart.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from rescore.transcriber import pretrained, score_attacks
from rescore.transcriber.audio import RATE, predict
from rescore.transcriber.pulse import grid
from benchmarks.written_eval import CACHE, WORK, save

ROOT = Path.home() / ".cache/rescore/bsd"
FOLDER = CACHE / "auxiliary"
POSITIONS = (.35, .72)
SYMPHONIES = {"Op021": 1, "Op055": 3, "Op067": 5}


def windows(full=False):
    sources = sorted((ROOT / "02_Audio/wav_44100").glob("Beethoven_*.wav"))
    durations = {p:sf.info(p).duration for p in sources}
    # In the extended fit, replace the initial two windows with disjoint
    # minutes. Visit every movement before starting another pass.
    positions = range(int(max(durations.values(), default=0) // 60)) if full else POSITIONS
    for fraction in positions:
        for p in sources:
            opus = p.stem.split("_")[1].split("-")[0]
            if opus not in SYMPHONIES:
                continue
            duration = durations[p]
            if duration < 65 or (full and duration < (fraction+1)*60):
                continue
            start = fraction * 60 if full else int(fraction * (duration - 60))
            ref = ROOT / "03_NoteAnnotations/Note-Level-Alignment" / (p.stem + ".csv")
            if not ref.is_file():
                raise FileNotFoundError(ref)
            yield {"id": f"{p.stem}_{start}", "audio": str(p), "reference": str(ref),
                   "start": start, "seconds": 60, "symphony": SYMPHONIES[opus],
                   "split": "auxiliary", "dataset": "bsd", "synthetic": False}


def paths(row):
    name = row["id"]
    return FOLDER / (name + ".npz"), WORK / "auxiliary" / (name + ".json")


def available(full=False):
    for row in windows(full):
        data, report = paths(row)
        if data.exists() and report.exists():
            info = json.loads(report.read_text())
            yield {**row, "audio_sha256": info["audio_sha256"]}


def prepare(threads,full=False):
    import torch
    from beat_this.inference import Audio2Beats

    from benchmarks.written_attacks import publish

    torch.set_num_threads(threads)
    if not pretrained.ready():
        raise ValueError("Missing cached Dettato model")
    tracker = Audio2Beats()
    sources = list(windows(full))
    for i, row in enumerate(sources, 1):
        data, report = paths(row)
        audio, sr = sf.read(row["audio"], start=row["start"] * 44100, frames=60 * 44100,
                            dtype="float32", always_2d=True)
        if sr != 44100 or len(audio) != 60 * sr:
            raise ValueError(f"Unexpected sample rate or length for {row['id']}")
        signal = soxr.resample(audio.mean(1), sr, RATE)
        weights = pretrained.assets()
        fingerprint = pretrained.map_path(signal, weights).stem
        key = hashlib.sha256(signal).hexdigest()
        if report.exists() and data.exists():
            cache = json.loads(report.read_text())
            if cache["input"] == fingerprint and cache["audio_sha256"] == key:
                print(i, "resume", row["id"], flush=True)
                continue
        print(f"{i}/{len(sources)} start {row['id']}", flush=True)
        neural = pretrained.cached_maps(signal)
        raw, down = tracker(signal, RATE)
        n, a = predict(signal)
        b, m = grid(n, a, detected=(list(raw), list(down)), audio=signal)
        x = score_attacks.acoustics(signal, n, a)
        publish(data, x=x)
        save(report, {**row, "input": fingerprint, "audio_sha256": key,
                      "cache": str(pretrained.map_path(signal, weights)),
                      "frames": len(neural), "beats": b.tolist(), "meter": int(m),
                      "raw_beats": np.asarray(raw).tolist(), "raw_downbeats": np.asarray(down).tolist()})
        print(f"{i}/{len(sources)} saved {row['id']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--full", action="store_true", help="Use all available whole, non-overlapping minutes")
    args = parser.parse_args()
    if args.status:
        print(f"{len(list(available(args.full)))}/{len(list(windows(args.full)))} windows cached")
    else:
        prepare(args.threads,args.full)
