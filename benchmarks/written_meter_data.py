"""Build aggregate written-meter training examples from cached PDMX shards."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict

import numpy as np

from benchmarks.pdmx import ROOT, read_shards
from benchmarks.written_attacks import publish
from benchmarks.written_eval import CACHE
from benchmarks.written_style import CLASSICAL

OUTPUT = CACHE / "meter-training.npz"
SIGNATURES = {(2, 4), (3, 4), (4, 4), (3, 8), (6, 8), (2, 2)}
MIN_BARS, MAX_BARS, MAX_SPANS, MIN_NOTES = 8, 20, 3, 30


def _meter_at(meters, tick):
    current = None
    for at, beats, beat_type in meters:
        if at > tick:
            break
        current = (int(beats), int(beat_type))
    return current


def _parts_notes(record):
    pitched = []
    for part in record.get("parts", []):
        notes = [
            (int(t), int(d), int(p))
            for line in part.get("lines", [])
            for t, d, p in line
            if int(d) > 0 and 0 <= int(p) <= 127
        ]
        if notes:
            pitched.append(notes)
    return pitched


def _runs(record):
    ticks = int(record["ticks"])
    bars = sorted(set(map(int, record.get("bars", []))))
    meters = record.get("meters", [])
    length = int(record.get("length", 0))
    for i, start in enumerate(bars):
        signature = _meter_at(meters, start)
        if signature not in SIGNATURES:
            continue
        beats, denominator = signature
        bar_ticks = beats * 4 * ticks // denominator
        if bar_ticks <= 0:
            continue
        # The barline table itself is the evidence that these are regular,
        # complete bars. This naturally drops an irregular pickup.
        run = 1
        while i + run < len(bars) and bars[i + run] == start + run * bar_ticks:
            boundary = bars[i + run]
            if _meter_at(meters, boundary) != signature:
                break
            run += 1
        for count in range(MIN_BARS, min(MAX_BARS, run) + 1):
            end = start + count * bar_ticks
            if end > length:
                continue
            # A following barline (or exact score end) confirms the last bar.
            if end != length and end not in bars:
                continue
            yield start, end, signature


def _features(notes, start, end, ticks):
    attacks = defaultdict(list)
    for onset, duration, pitch in notes:
        if start <= onset < end:
            attacks[onset].append((pitch, duration))
    if sum(map(len, attacks.values())) < MIN_NOTES:
        return None
    rows = []
    previous = set()
    for onset in sorted(attacks):
        at = attacks[onset]
        pitches = {pitch for pitch, _ in at}
        durations = np.asarray(
            [duration / ticks for _, duration in at], dtype=np.float32
        )
        rows.append(
            (
                (onset - start) / ticks,
                len(pitches),
                sum(pitch < 55 for pitch in pitches),
                sum(pitch in previous for pitch, _ in at),
                float(np.median(durations)),
                float(np.max(durations)),
            )
        )
        previous = pitches
    return np.asarray(rows, dtype=np.float32)


def _score_examples(record):
    composer = str(record.get("composer") or "")
    title = str(record.get("title") or "")
    if (
        not CLASSICAL.search(composer)
        or "beethoven" in (composer + " " + title).casefold()
    ):
        return []
    parts = _parts_notes(record)
    if len(parts) < 3:
        return []
    notes = [note for part in parts for note in part]
    candidates = list(_runs(record))
    if not candidates:
        return []
    seed = int.from_bytes(
        hashlib.sha256(str(record.get("id", "")).encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(candidates)
    chosen, occupied = [], []
    for start, end, signature in candidates:
        if any(start < right and end > left for left, right in occupied):
            continue
        events = _features(notes, start, end, int(record["ticks"]))
        if events is None:
            continue
        chosen.append((start, end, signature, events))
        occupied.append((start, end))
        if len(chosen) == MAX_SPANS:
            break
    return chosen


def prepare(paths=None, output=OUTPUT):
    paths = (
        sorted((ROOT / "events").glob("train-*.jsonl.gz")) if paths is None else paths
    )
    event_chunks, index, signatures, quarters, tempos = [], [0], [], [], []
    records_seen = eligible = spans = 0
    signature_counts = Counter()
    for path in paths:
        for record in read_shards([path]):
            records_seen += 1
            examples = _score_examples(record)
            if not examples:
                continue
            eligible += 1
            ticks = int(record["ticks"])
            tempo_events = record.get("tempos", [])
            for start, end, signature, events in examples:
                event_chunks.append(events)
                index.append(index[-1] + len(events))
                signatures.append(signature)
                quarters.append((end - start) / ticks)
                tempo = 0.0
                for at, bpm in tempo_events:
                    if int(at) <= start:
                        tempo = float(bpm)
                    else:
                        break
                tempos.append(tempo)
                signature_counts[signature] += 1
                spans += 1
    if not event_chunks:
        raise ValueError("No qualifying meter passages found in cached PDMX shards")
    events = np.concatenate(event_chunks).astype(np.float32, copy=False)
    arrays = {
        "events": events,
        "index": np.asarray(index, dtype=np.int64),
        "signature": np.asarray(signatures, dtype=np.int64),
        "quarters": np.asarray(quarters, dtype=np.float32),
        "tempo": np.asarray(tempos, dtype=np.float32),
    }
    publish(output, **arrays)
    _check(arrays)
    print(
        f"records={records_seen} qualifying_scores={eligible} passages={spans} attacks={len(events)}"
    )
    print(
        "signatures="
        + ", ".join(
            f"{n}/{d}:{count}" for (n, d), count in sorted(signature_counts.items())
        )
    )
    print(f"saved={output}")
    return arrays


def _check(arrays):
    events, index = arrays["events"], arrays["index"]
    count = len(arrays["signature"])
    assert events.ndim == 2 and events.shape[1] == 6 and np.isfinite(events).all()
    assert index.shape == (count + 1,) and index[0] == 0 and index[-1] == len(events)
    assert np.all(np.diff(index) > 0)
    assert arrays["signature"].shape == (count, 2)
    assert arrays["quarters"].shape == arrays["tempo"].shape == (count,)
    assert np.isfinite(arrays["quarters"]).all() and np.isfinite(arrays["tempo"]).all()
    assert np.all(arrays["quarters"] > 0) and np.all(arrays["tempo"] >= 0)


if __name__ == "__main__":
    prepare()
