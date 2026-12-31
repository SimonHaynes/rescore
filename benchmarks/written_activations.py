"""Cache unthresholded Beat This frame evidence for the written corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from rescore.transcriber.audio import RATE, decode
from benchmarks.written_auxiliary import available

CORPUS = Path("output/written/corpus.json")
CACHE = Path.home() / ".cache/rescore/written/activations"
MODEL = Path.home() / ".cache/torch/hub/checkpoints/beat_this-final0.ckpt"
SPLIT_ORDER = {"dev": 0, "train": 1, "auxiliary": 2, "regression": 3, "transfer": 4}


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_for(row: dict, root: Path = CACHE) -> Path:
    """Return the deterministic activation file for a manifest/window row."""
    return Path(root) / f"{row['audio_sha256']}.npz"


def _model_hash() -> str:
    if not MODEL.is_file():
        raise FileNotFoundError(f"Beat This checkpoint is not cached: {MODEL}")
    return hash_file(MODEL)


def _valid(path: Path, row: dict, model_sha256: str) -> bool:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"beat", "downbeat", "audio_sha256", "model_sha256"}:
                return False
            beat = archive["beat"]
            downbeat = archive["downbeat"]
            audio_hash = str(archive["audio_sha256"].item())
            model_hash = str(archive["model_sha256"].item())
        return (
            audio_hash == row["audio_sha256"]
            and model_hash == model_sha256
            and beat.dtype == np.float32
            and downbeat.dtype == np.float32
            and beat.ndim == downbeat.ndim == 1
            and len(beat) > 0
            and len(beat) == len(downbeat)
            and np.isfinite(beat).all()
            and np.isfinite(downbeat).all()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _atomic_save(path: Path, row: dict, model_sha256: str, beat, downbeat) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(
                stream,
                beat=np.asarray(beat, dtype=np.float32),
                downbeat=np.asarray(downbeat, dtype=np.float32),
                audio_sha256=np.asarray(row["audio_sha256"]),
                model_sha256=np.asarray(model_sha256),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _auxiliary_signal(row: dict) -> np.ndarray:
    import soundfile as sf
    import soxr

    audio, sr = sf.read(
        row["audio"],
        start=int(row["start"]) * 44100,
        frames=60 * 44100,
        dtype="float32",
        always_2d=True,
    )
    if sr != 44100 or len(audio) != 60 * sr:
        raise ValueError(f"Unexpected sample rate or length for {row['id']}")
    signal = soxr.resample(audio.mean(axis=1), sr, RATE)
    digest = hashlib.sha256(signal).hexdigest()
    if digest != row["audio_sha256"]:
        raise ValueError(f"Auxiliary audio hash changed: {row['id']}")
    return signal


def _signal(row: dict) -> np.ndarray:
    if row["split"] == "auxiliary":
        return _auxiliary_signal(row)
    return decode(Path(row["audio"]))


def _ordered(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["seconds"] if row["split"] == "transfer" else row["id"],
        ),
    )


def _frame_arrays(model, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beat, downbeat = model(signal, RATE)
    beat = np.asarray(beat.detach().cpu().numpy(), dtype=np.float32).squeeze()
    downbeat = np.asarray(downbeat.detach().cpu().numpy(), dtype=np.float32).squeeze()
    if beat.ndim != 1 or downbeat.ndim != 1 or len(beat) != len(downbeat):
        raise ValueError(f"Expected equal 1D Beat This tracks, got {beat.shape}/{downbeat.shape}")
    if not len(beat) or not np.isfinite(beat).all() or not np.isfinite(downbeat).all():
        raise ValueError("Beat This returned empty or non-finite logits")
    return beat, downbeat


def get(corpus: Path = CORPUS, root: Path = CACHE) -> dict:
    """Prepare or reuse valid activation archives in split order."""
    import torch
    from beat_this.inference import Audio2Frames

    torch.set_num_threads(1)
    model_sha256 = _model_hash()
    model = Audio2Frames()
    payload = json.loads(Path(corpus).read_text(encoding="utf-8"))
    rows = list(payload["recordings"]) + list(available())
    rows = _ordered(rows)
    written = skipped = 0
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        output = path_for(row, root)
        if row["split"] != "auxiliary":
            path = Path(row["audio"])
            if hash_file(path) != row["audio_sha256"]:
                raise ValueError(f"Corpus audio hash changed: {path}")
        if _valid(output, row, model_sha256):
            skipped += 1
            print(f"[{index}/{len(rows)}] resume {row['split']} {row['id']}", flush=True)
            continue
        print(f"[{index}/{len(rows)}] start {row['split']} {row['id']}", flush=True)
        signal = _signal(row)
        beat, downbeat = _frame_arrays(model, signal)
        _atomic_save(output, row, model_sha256, beat, downbeat)
        written += 1
        print(
            f"[{index}/{len(rows)}] done {row['split']} {row['id']} "
            f"frames={len(beat)} elapsed={time.monotonic()-started:.1f}s cache={output}",
            flush=True,
        )
    return {"total": len(rows), "written": written, "resumed": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--root", type=Path, default=CACHE)
    args = parser.parse_args()
    print(json.dumps(get(args.corpus, args.root), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
