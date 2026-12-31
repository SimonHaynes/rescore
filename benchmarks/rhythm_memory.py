"""Does a noisy first pass help C predict rhythm in a different four-bar block?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rescore.transcriber import chords, nextnote
from benchmarks import abcd
from benchmarks import train_music as tm

ROOT = Path("output/abcd/rhythm")
HEADS = ("step", "leap", "length")


def subset(line, keep):
    fields = ("onset", "length", "pitch", "place", "bar", "tones")
    return nextnote.Line(*(getattr(line, k)[keep] for k in fields), line.program)


def passages(piece):
    # Cut every part on the same barlines before encoding anything in memory.
    # This also prevents later hidden states from containing the target passage.
    edges = np.asarray(piece["bars"][:32:4])
    end = piece["bars"][32] if len(piece["bars"]) > 32 else piece["length"]
    for line in tm.lines(piece, 5):
        block = np.searchsorted(edges, line.onset, "right") - 1
        for b in range(len(edges)):
            take = (block == b) & (line.onset < end)
            if take.sum() >= 2:
                yield b, subset(line, take)


def damage(line, rng):
    # The first pass misses starts, mishears pitches and shortens/extends notes.
    rough = subset(line, rng.random(len(line.pitch)) >= 0.15)
    n = len(rough.pitch)
    rough.pitch += (rng.random(n) < 0.10) * rng.integers(-4, 5, n)
    factor = rng.choice([0.5, 1.0, 2.0], n, p=[0.1, 0.8, 0.1])
    rough.length = np.maximum(1, np.rint(factor * rough.length).astype(int))
    rough.tones[:] = 0
    return rough


def outside(block, examples):
    # Eligible blocks are already disjoint. No need to inspect the target onset
    # when predicting the distance to it.
    bank = nextnote.Memory(apart=0)
    for b, line, states in examples:
        if b != block:
            bank.add(states, line, np.ones(len(line.onset)))
    return bank.freeze()


def measure(model, piece):
    rng = np.random.default_rng(int(abcd.digest(piece["id"].encode())[:16], 16))
    examples, queries = [], defaultdict(list)
    for block, line in passages(piece):
        queries[block].append(line)
        rough = damage(line, rng)
        if len(rough.pitch) > 1:
            examples.append((block, rough, nextnote.score(model, rough)["states"]))
    if len(queries) < 2:
        return {"skip": True}
    scores = defaultdict(list)
    for block, lines in queries.items():
        memory = outside(block, examples)
        for line in lines:
            c = nextnote.score(model, line)
            before = c["distributions"]
            after = memory.adapt(before, c["states"], line.onset)
            targets = nextnote.encode(line)
            for k in HEADS:
                y = targets[k][1:]
                for name, dist in (("C", before), ("CD", after)):
                    p = dist[k][1:]
                    scores[k, name, "bits"].extend(-p[np.arange(len(y)), y] / np.log(2))
                    scores[k, name, "top1"].extend(p.argmax(1) == y)
    return {
        "id": piece["id"],
        "n": len(scores["step", "C", "bits"]),
        "scores": {"/".join(k): float(np.mean(v)) for k, v in scores.items()},
    }


def summary(records):
    rng = np.random.default_rng(13)
    draws = rng.integers(len(records), size=(4000, len(records)))
    result = {"works": len(records), "predictions": sum(r["n"] for r in records)}
    for k in HEADS:
        row = {}
        for metric, scale in (("bits", 1), ("top1", 100)):
            a, b = [
                scale * np.array([r["scores"][f"{k}/{name}/{metric}"] for r in records])
                for name in ("C", "CD")
            ]
            diff = a - b if metric == "bits" else b - a
            row[metric] = {
                "C": round(float(a.mean()), 5),
                "CD": round(float(b.mean()), 5),
                "gain_95": np.percentile(diff[draws].mean(1), [2.5, 97.5])
                .round(5)
                .tolist(),
            }
        result[k] = row
    return result


def run(root, works, status):
    import torch

    torch.set_num_threads(2)
    version = abcd.digest(
        b"".join(
            p.read_bytes()
            for p in (
                Path(__file__),
                Path(nextnote.__file__),
                Path(tm.__file__),
                Path(chords.__file__),
                nextnote.WEIGHTS,
            )
        )
        + torch.__version__.encode()
        + np.__version__.encode()
    )
    files = sorted(tm.EVENTS.glob("dev-*.jsonl.gz"))
    if not files:
        raise FileNotFoundError(f"Missing PDMX development scores in {tm.EVENTS}")
    model = None
    records, groups = [], set()
    for path in files:
        for piece in tm.read(path):
            group = piece["group"] or piece["id"]
            if len(piece["bars"]) < 16 or group in groups:
                continue
            groups.add(group)
            key = abcd.digest(json.dumps(piece, sort_keys=True).encode())
            dest = root / version / (key + ".json")
            row = abcd.checkpoint(dest, key)
            if row is None:
                if status:
                    print(
                        f"{len(records)}/{works} works verified. Resume at {piece['id']}."
                    )
                    return
                if model is None:
                    model = nextnote.load()
                row = abcd.checkpoint(
                    dest, key, lambda model=model, piece=piece: measure(model, piece)
                )
                print(f"Saved {piece['id']}", flush=True)
            if not row.get("skip"):
                records.append(row)
            if len(records) == works:
                report = {"version": version, "split": "dev", **summary(records)}
                print(json.dumps(report, indent=2))
                if not status:
                    abcd.atomic(root / version / f"summary-{works}.json", report)
                return
    raise ValueError(f"Only {len(records)} eligible works found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--works", type=int, default=40)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--status", action="store_true")
    action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(args.root, args.works, args.status)
