"""Cache Beat This timing and rescore beat grids for the written corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from importlib.metadata import version as package_version
from pathlib import Path

import numpy as np

from rescore.transcriber.audio import RATE, decode, predict
from rescore.transcriber.pulse import grid

CORPUS = Path("output/written/corpus.json")
DEST = Path("output/written/beats")
MODEL = Path.home() / ".cache/torch/hub/checkpoints/beat_this-final0.ckpt"
SPLIT_ORDER = {"dev": 0, "train": 1, "regression": 2, "transfer": 3}


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _version() -> dict:
    if not MODEL.is_file():
        raise FileNotFoundError(f"Beat This checkpoint is not cached: {MODEL}")
    return {
        "beat_this": package_version("beat-this"),
        "model_sha256": _hash(MODEL),
        "audio_code_sha256": _hash(Path("rescore/transcriber/audio.py")),
        "pulse_code_sha256": _hash(Path("rescore/transcriber/pulse.py")),
        "written_beats_code_sha256": _hash(Path(__file__)),
    }


def _ordered(rows: list[dict]) -> list[dict]:
    return sorted(
        rows,
        key=lambda row: (
            SPLIT_ORDER[row["split"]],
            row["seconds"] if row["split"] == "transfer" else row["id"],
        ),
    )


def _valid_cache(path: Path, row: dict, audio_hash: str, version: dict) -> bool:
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        beats = cached["beats"]
        raw = cached["raw_beats"]
        downs = cached["raw_downbeats"]
        return (
            cached["id"] == row["id"]
            and cached["audio_sha256"] == audio_hash
            and cached["version"] == version
            and cached["tracker"] == "model"
            and isinstance(cached["meter"], int)
            and cached["meter"] in (3, 4)
            and isinstance(cached["bpm"], int)
            and all(isinstance(items, list) for items in (beats, raw, downs))
            and len(beats) >= 2
            and all(np.isfinite(value) for items in (beats, raw, downs) for value in items)
            and all(a < b for a, b in zip(beats, beats[1:]))
            and all(a < b for a, b in zip(raw, raw[1:]))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, separators=(",", ":"), sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def get(corpus: Path = CORPUS, dest: Path = DEST, *, resume: bool = False) -> dict:
    """Create timing caches, skipping only fully validated matching entries."""
    from beat_this.inference import Audio2Beats
    import torch

    torch.set_num_threads(1)
    model = Audio2Beats()
    version = _version()
    payload = json.loads(Path(corpus).read_text(encoding="utf-8"))
    rows = _ordered(payload["recordings"])
    complete = skipped = 0
    started = time.monotonic()
    for index, row in enumerate(rows, 1):
        audio_path = Path(row["audio"])
        audio_hash = _hash(audio_path)
        if audio_hash != row["audio_sha256"]:
            raise ValueError(f"Corpus audio hash changed: {audio_path}")
        out = Path(dest) / f"{row['id']}.json"
        if resume and _valid_cache(out, row, audio_hash, version):
            skipped += 1
            print(f"[{index}/{len(rows)}] resume {row['id']}", flush=True)
            continue
        print(f"[{index}/{len(rows)}] start {row['split']} {row['id']}", flush=True)
        audio = decode(audio_path)
        detected_beats, detected_downbeats = model(audio, RATE)
        raw_beats = [float(value) for value in np.asarray(detected_beats).reshape(-1)]
        raw_downbeats = [float(value) for value in np.asarray(detected_downbeats).reshape(-1)]
        notes, onsets = predict(audio)
        edges, meter = grid(notes, onsets, detected=(raw_beats, raw_downbeats), audio=audio)
        periods = np.diff(np.asarray(raw_beats, dtype=float))
        periods = periods[np.isfinite(periods) & (periods > 0)]
        bpm = int(round(60 / float(np.median(periods)))) if len(periods) else 0
        item = {
            "id": row["id"],
            "audio_sha256": audio_hash,
            "beats": [float(value) for value in edges],
            "meter": int(meter),
            "raw_beats": raw_beats,
            "raw_downbeats": raw_downbeats,
            "bpm": bpm,
            "tracker": "model",
            "version": version,
        }
        _atomic_json(out, item)
        complete += 1
        print(
            f"[{index}/{len(rows)}] done {row['id']} meter={meter} bpm={bpm} "
            f"raw={len(raw_beats)} grid={len(edges)} elapsed={time.monotonic()-started:.1f}s",
            flush=True,
        )
    return {"total": len(rows), "written": complete, "resumed": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("get", help="build recording-clock timing caches")
    command.add_argument("--corpus", type=Path, default=CORPUS)
    command.add_argument("--dest", type=Path, default=DEST)
    command.add_argument("--resume", action="store_true", help="reuse only validated matching caches")
    args = parser.parse_args()
    result = get(args.corpus, args.dest, resume=args.resume)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
