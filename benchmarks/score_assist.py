"""Small, reproducible score-to-audio assistance benchmark on BSED.

The score is deliberately read from ``01_ScoreData/MIDI``.  The MN-Transcriber
files are aligned transcriptions and are therefore not valid score assistance
inputs.  This module keeps the representation modest: ten chroma frames per
second and one DTW row at a time are sufficient for the four development
excerpts used by :func:`benchmark`.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from rescore.transcriber.score_guide import midi_notes

DEFAULT_ROOT = Path.home() / ".cache/rescore/BSED_1.0"
EXCERPTS = (3, 4, 15, 16)
STEP = 0.1


def _score_chroma(notes, step=STEP):
    length = max((end for _, end, _ in notes), default=step)
    chroma = np.zeros((max(1, int(np.ceil(length / step))), 12), dtype=np.float32)
    for start, end, pitch in notes:
        lo, hi = max(0, int(start / step)), min(len(chroma), int(np.ceil(end / step)))
        if hi > lo and 0 <= pitch:
            chroma[lo:hi, pitch % 12] += 1.0
    return _normalise(chroma)


def _normalise(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norm, 1e-8)


def audio_chroma(path, step=STEP):
    """Compute normalized 12-bin chroma without retaining a second audio copy."""
    info = sf.info(path)
    hop = max(1, round(info.samplerate * step))
    size = 1 << int(np.ceil(np.log2(max(2048, hop * 2))))
    result = np.zeros((max(1, int(np.ceil(info.frames / hop))), 12), dtype=np.float32)
    window = np.hanning(size).astype(np.float32)
    # Reading one window at a time bounds peak memory even for long excerpts.
    with sf.SoundFile(path) as stream:
        for frame in range(len(result)):
            stream.seek(frame * hop)
            samples = stream.read(size, dtype="float32", always_2d=True)
            if not len(samples):
                break
            x = samples.mean(axis=1)
            spectrum = np.abs(
                np.fft.rfft(np.pad(x, (0, max(0, size - len(x)))) * window)
            )
            bins = np.rint(
                69
                + 12
                * np.log2(
                    np.maximum(np.fft.rfftfreq(size, 1 / info.samplerate), 1e-6) / 440
                )
            ).astype(int)
            valid = (bins >= 24) & (bins <= 108)
            np.add.at(result[frame], bins[valid] % 12, spectrum[valid])
    return _normalise(result)


def dtw_map(score, audio, reject=0.85):
    """Map score-frame indices to audio-frame indices using chroma DTW.

    ``reject`` is a local rejection threshold: expensive local matches are
    represented by an insertion/deletion step rather than forcing a bad match.
    The returned map contains ``-1`` for rejected score frames.
    """
    score, audio = (
        np.asarray(score, dtype=np.float32),
        np.asarray(audio, dtype=np.float32),
    )
    if (
        score.ndim != 2
        or audio.ndim != 2
        or score.shape[1] != 12
        or audio.shape[1] != 12
    ):
        raise ValueError("score and audio must be [frames, 12] chroma arrays")
    n, m = len(score), len(audio)
    cost = 1.0 - np.clip(score @ audio.T, -1, 1)
    gap = float(reject)
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    move = np.zeros((n + 1, m + 1), dtype=np.int8)
    dp[0, :] = np.arange(m + 1, dtype=np.float32) * gap
    dp[:, 0] = np.arange(n + 1, dtype=np.float32) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = (
                dp[i - 1, j - 1] + min(cost[i - 1, j - 1], reject),
                dp[i - 1, j] + gap,
                dp[i, j - 1] + gap,
            )
            move[i, j] = int(np.argmin(choices))
            dp[i, j] = choices[move[i, j]]
    mapping = np.full(n, -1, dtype=int)
    i, j = n, m
    while i and j:
        step_move = move[i, j]
        if step_move == 0:
            if cost[i - 1, j - 1] <= reject:
                mapping[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif step_move == 1:
            i -= 1
        else:
            j -= 1
    return mapping, float(dp[n, m] / max(1, n + m))


def native_notes(root, audio_path):
    path = (
        Path(root)
        / "03_NoteAnnotations/Note-Level-Alignment"
        / (Path(audio_path).stem + ".csv")
    )
    with path.open(encoding="utf-8-sig") as stream:
        return [
            (float(row["start_sec"]), int(row["pitch"]))
            for row in csv.DictReader(stream, delimiter=";")
            if row["instrument"] != "Timpani"
        ]


def attack_metrics(mapped, notes, native, step=STEP, tolerance=0.05):
    """One-to-one exact-pitch attack precision/recall after score mapping."""
    predicted = [
        (mapped[round(start / step)] * step, pitch)
        for start, _, pitch in notes
        if 0 <= round(start / step) < len(mapped) and mapped[round(start / step)] >= 0
    ]
    used, hits = set(), 0
    for time, pitch in predicted:
        candidates = [
            (abs(time - at), i)
            for i, (at, native_pitch) in enumerate(native)
            if i not in used and native_pitch == pitch and abs(time - at) <= tolerance
        ]
        if candidates:
            _, i = min(candidates)
            used.add(i)
            hits += 1
    return {
        "predicted": len(predicted),
        "native": len(native),
        "hits": hits,
        "precision": hits / max(1, len(predicted)),
        "recall": hits / max(1, len(native)),
        "f1": 2 * hits / max(1, len(predicted) + len(native)),
    }


def benchmark(root=DEFAULT_ROOT, output=None):
    root = Path(root)
    audio_dir = root / "02_Audio/wav_44100_440Hz"
    midi_dir = root / "01_ScoreData/MIDI"
    scores = sorted(midi_dir.glob("BSED-*.mid"))
    by_excerpt = {int(p.stem[5:7]): p for p in scores}
    rows = []
    for excerpt in EXCERPTS:
        audio = min(audio_dir.glob(f"BSED-{excerpt:02d}_*.wav"))
        score_notes = midi_notes(by_excerpt[excerpt])
        mapping, dtw_cost = dtw_map(_score_chroma(score_notes), audio_chroma(audio))
        correct = attack_metrics(mapping, score_notes, native_notes(root, audio))
        # A score from another excerpt is a genuine negative control (rather
        # than a pitch-shifted copy whose chroma would be unchanged).
        wrong_excerpt = EXCERPTS[(EXCERPTS.index(excerpt) + 1) % len(EXCERPTS)]
        wrong_notes = midi_notes(by_excerpt[wrong_excerpt])
        wrong_mapping, _ = dtw_map(_score_chroma(wrong_notes), audio_chroma(audio))
        negative = attack_metrics(wrong_mapping, wrong_notes, native_notes(root, audio))
        rows.append(
            {
                "excerpt": excerpt,
                "concert": audio.stem.split("_")[1],
                "wrong_excerpt": wrong_excerpt,
                "dtw_cost": dtw_cost,
                "correct": correct,
                "wrong_score": negative,
            }
        )
    if output:
        with Path(output).open("w", encoding="utf-8") as stream:
            stream.writelines(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/score_assist.jsonl")
    )
    args = parser.parse_args()
    for row in benchmark(args.root, args.output):
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
