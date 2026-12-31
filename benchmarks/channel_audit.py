"""Audit stereo information in the example MP3s and BSED WAV audio.

The audio is decoded in blocks, so even the longest BSED recording does not
need to be loaded into memory.  For files with more than two channels, the
first two channels are used for the stereo statistics.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

EXAMPLES = (
    "Sailing By.mp3",
    "Brideshead Revisited.mp3",
    "We Built This City Snip.mp3",
    "WIlde.mp3",
)
BLOCK_FRAMES = 262_144


def _blocks(path: Path) -> tuple[int, int, Iterator[np.ndarray]]:
    info = sf.info(path)

    def blocks() -> Iterator[np.ndarray]:
        with sf.SoundFile(path) as audio:
            while True:
                block = audio.read(BLOCK_FRAMES, dtype="float32", always_2d=True)
                if not len(block):
                    break
                yield block

    return info.samplerate, info.channels, blocks()


def audit(path: Path) -> dict[str, object]:
    rate, channels, blocks = _blocks(path)
    n = 0
    sums = np.zeros(5, dtype=np.float64)  # L, R, L², R², LR
    for block in blocks:
        if not len(block):
            continue
        n += len(block)
        if channels >= 2:
            left, right = block[:, 0].astype(np.float64), block[:, 1].astype(np.float64)
            sums += (
                left.sum(),
                right.sum(),
                np.square(left).sum(),
                np.square(right).sum(),
                np.multiply(left, right).sum(),
            )

    result: dict[str, object] = {
        "file": str(path),
        "sample_rate": rate,
        "channels": channels,
        "frames": n,
    }
    if channels < 2 or not n:
        result.update(side_mid_rms_db=None, lr_correlation=None)
        return result
    mean_l, mean_r = sums[0] / n, sums[1] / n
    var_l = sums[2] / n - mean_l * mean_l
    var_r = sums[3] / n - mean_r * mean_r
    covariance = sums[4] / n - mean_l * mean_r
    mid_sq = (sums[2] + sums[3] + 2 * sums[4]) / (4 * n)
    side_sq = (sums[2] + sums[3] - 2 * sums[4]) / (4 * n)
    result["side_mid_rms_db"] = (
        10 * math.log10(side_sq / mid_sq) if mid_sq > 0 and side_sq > 0 else None
    )
    result["lr_correlation"] = (
        covariance / math.sqrt(var_l * var_r) if var_l > 0 and var_r > 0 else None
    )
    return result


def _mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def _display(value):
    return "n/a" if value is None else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--bsed-dir", type=Path)
    parser.add_argument(
        "--json", action="store_true", help="emit machine-readable JSON"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    originals = [root / "examples" / name for name in EXAMPLES]
    bsed_dir = args.bsed_dir or root / "data/BSED_1.0/02_Audio/wav_44100_440Hz"
    bsed_files = sorted(bsed_dir.glob("*.wav"))
    rows = [audit(path) for path in originals]
    bsed_rows = [audit(path) for path in bsed_files]
    stereo = [row for row in bsed_rows if row["channels"] >= 2]
    summary = {
        "files": len(bsed_rows),
        "stereo_files": len(stereo),
        "sample_rates": sorted({row["sample_rate"] for row in bsed_rows}),
        "channels": sorted({row["channels"] for row in bsed_rows}),
        "side_mid_rms_db_mean": _mean(stereo, "side_mid_rms_db"),
        "lr_correlation_mean": _mean(stereo, "lr_correlation"),
    }
    output = {"originals": rows, "bsed_summary": summary}
    if args.json:
        print(json.dumps(output, indent=2, allow_nan=False))
    else:
        for row in rows:
            print(
                f"{Path(str(row['file'])).name}: {row['sample_rate']} Hz, "
                f"{row['channels']} ch, side/mid {_display(row['side_mid_rms_db'])} dB, "
                f"corr {_display(row['lr_correlation'])}"
            )
        print(
            f"BSED: {summary['files']} files, {summary['stereo_files']} stereo, "
            f"rates={summary['sample_rates']}, channels={summary['channels']}, "
            f"mean side/mid={_display(summary['side_mid_rms_db_mean'])} dB, "
            f"mean corr={_display(summary['lr_correlation_mean'])}"
        )


if __name__ == "__main__":
    main()
