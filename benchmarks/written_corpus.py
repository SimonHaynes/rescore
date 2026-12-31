"""Immutable manifest for the written Beethoven audio/reference corpus.

Generate with ``python -m benchmarks.written_corpus`` and verify the recorded
input hashes with ``python -m benchmarks.written_corpus --check``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
import wave
from collections import Counter
from pathlib import Path

VERSION = 1
OUTPUT = Path("output/written/corpus.json")
BSED_AUDIO = Path("BSED_1.0/02_Audio/wav_44100_440Hz")
BSED_REFERENCE = Path("BSED_1.0/03_NoteAnnotations/Note-Level-Alignment")
BSD_ROOT = Path("BSD_public_domain")
BSED_SYMPHONY = {
    1: 1, 2: 1,
    3: 2, 4: 2, 5: 2,
    6: 3, 7: 3, 8: 3,
    9: 4, 10: 4,
    11: 5, 12: 5,
    13: 6, 14: 6,
    15: 7, 16: 7,
    17: 8, 18: 8,
    19: 9, 20: 9,
}
SPLITS = {1: "train", 3: "train", 5: "train", 9: "train",
          2: "dev", 7: "dev", 4: "regression", 6: "regression", 8: "regression"}
BSED_OPUS_SYMPHONY = {"Op021": 1, "Op036": 2, "Op055": 3, "Op060": 4,
                      "Op067": 5, "Op068": 6, "Op092": 7, "Op093": 8, "Op125": 9}
BSED_ARCHIVE = "https://zenodo.org/records/20344500"
BSD_ARCHIVE = "https://zenodo.org/records/20344500"
BSD_DOWNLOAD = "https://zenodo.org/api/records/20344500/files/BSD.zip/content"


def _repo_path(path: Path) -> str:
    """Return a slash-separated path relative to the current repository."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return Path(os.path.relpath(path, Path.cwd())).as_posix()


def _seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as stream:
        return stream.getnframes() / stream.getframerate()


def _bsed_rows(root: Path) -> list[dict]:
    rows = []
    for audio in sorted((root / BSED_AUDIO).glob("BSED-*.wav")):
        excerpt = int(audio.stem[5:7])
        symphony = BSED_SYMPHONY[excerpt]
        reference = root / BSED_REFERENCE / f"{audio.stem}.csv"
        if not reference.is_file():
            raise FileNotFoundError(reference)
        rows.append({
            "id": audio.stem,
            "dataset": "bsed",
            "split": SPLITS[symphony],
            "symphony": symphony,
            "passage": f"BSED-{excerpt:02d}",
            "audio": _repo_path(audio),
            "reference": _repo_path(reference),
            "seconds": _seconds(audio),
            "synthetic": "_Synth" in audio.stem,
        })
    return rows


def _bsd_rows(root: Path) -> list[dict]:
    manifest = root / BSD_ROOT / "manifest.csv"
    rows = []
    with manifest.open(encoding="utf-8", newline="") as stream:
        for source in csv.DictReader(stream):
            audio = root / BSD_ROOT / source["audio"]
            reference = root / BSD_ROOT / source["notes_csv"]
            if not audio.is_file() or not reference.is_file():
                raise FileNotFoundError(audio if not audio.is_file() else reference)
            movement = int(source["movement"])
            symphony = int(source["symphony"])
            rows.append({
                "id": audio.stem,
                "dataset": "bsd",
                "split": "transfer",
                "symphony": symphony,
                "passage": f"Op{21 if symphony == 1 else 55:03d}-{movement:02d}",
                "audio": _repo_path(audio),
                "reference": _repo_path(reference),
                "seconds": float(source["duration_seconds"]),
                "synthetic": False,
            })
    return rows


def recordings(root: Path = Path("data")) -> list[dict]:
    """Yield deterministic recording rows for tuned BSED and eight BSD WAVs."""
    root = Path(root)
    rows = _bsed_rows(root) + _bsd_rows(root)
    return sorted(rows, key=lambda row: row["id"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(root: Path = Path("data")) -> dict:
    rows = []
    for row in recordings(root):
        item = dict(row)
        item["audio_sha256"] = _sha256(Path(item["audio"]))
        item["reference_sha256"] = _sha256(Path(item["reference"]))
        rows.append(item)
    counts = {
        "total": len(rows),
        "dataset": dict(sorted(Counter(row["dataset"] for row in rows).items())),
        "split": dict(sorted(Counter(row["split"] for row in rows).items())),
        "synthetic": sum(row["synthetic"] for row in rows),
    }
    return {
        "version": VERSION,
        "archive_sources": {"bsed": BSED_ARCHIVE, "bsd": BSD_ARCHIVE, "bsd_download": BSD_DOWNLOAD},
        "counts": counts,
        "notes": [
            "BSED split is by symphony/work: train 1,3,5,9; dev 2,7; regression 4,6,8.",
            "BSD transfer contains new recordings of Symphony 1 and Symphony 3, so its works overlap BSED train; the held-out BSED dev/regression works do not.",
            "BSD Op021-02 Nowlin2019 is the same performance as BSED-02_3_Nowlin2019, and BSD Op055-02 CzechNational2012 is the same performance as BSED-07_3_CzechNational2012. Other BSD transfer entries overlap BSED train by work, with no known identical performance.",
            "The cached 13-source BSD subset (benchmarks/bsd_subset.py) includes Symphony 1 and 3 movements, overlapping BSED train by work; its listed recordings are different performances from the BSED entries.",
            "BSED performances within each excerpt share the same underlying score/work; synthetic renders are flagged separately.",
        ],
        "recordings": rows,
    }


def write_manifest(path: Path = OUTPUT, root: Path = Path("data")) -> dict:
    payload = build_manifest(root)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return payload


def check_manifest(path: Path = OUTPUT, root: Path = Path("data")) -> None:
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    current = build_manifest(root)
    if saved != current:
        raise ValueError(f"Manifest differs from current files: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"), help="data directory")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="manifest JSON path")
    parser.add_argument("--check", action="store_true", help="recompute and verify recorded hashes")
    args = parser.parse_args()
    if args.check:
        check_manifest(args.output, args.root)
        print(f"verified {args.output}")
    else:
        payload = write_manifest(args.output, args.root)
        print(f"wrote {args.output}: {payload['counts']}")


if __name__ == "__main__":
    main()
