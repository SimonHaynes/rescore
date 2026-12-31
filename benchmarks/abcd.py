"""Resume the notated-music pilot for C. Every score is a separate checkpoint."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

HERE = Path(__file__)
ROOT = Path("output/abcd")
SCORES = Path("data/BSED_1.0/01_ScoreData/MusicXML_sounding_pitch")
DEV = (3, 4, 15, 16)
TICKS = 24
SIZES = {"interval": 51, "duration": 97}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as fp:
        json.dump(obj, fp, sort_keys=True)
        fp.flush()
        os.fsync(fp.fileno())
    Path(fp.name).replace(path)


def checkpoint(dest, key, build=None):
    if dest.exists():
        try:
            record = json.loads(dest.read_text())
            content = record["result"]
            if record["key"] == key and record["checksum"] == digest(
                json.dumps(content, sort_keys=True).encode()
            ):
                return content
        except (ValueError, KeyError, TypeError):
            pass
    if build is None:
        return None
    value = build()
    atomic(
        dest,
        {
            "key": key,
            "checksum": digest(json.dumps(value, sort_keys=True).encode()),
            "result": value,
        },
    )
    return value


def cases(line):
    # At each onset only earlier notes and the current metrical position are known.
    for prev, last, note in zip(line, line[1:], line[2:]):
        a, d, p = note
        dt = min(96, max(1, round(last[1] * TICKS)))
        delta = max(-25, min(25, last[2] - prev[2]))
        phase = round(a * TICKS) % TICKS
        gap = int(a - last[0] - last[1] > 0.02)
        contexts = ["*", f"{phase}", f"{phase}/{dt}", f"{phase}/{dt}/{delta}/{gap}"]
        yield (
            contexts,
            {
                "interval": min(50, max(0, p - last[2] + 25)),
                "duration": min(96, max(1, round(d * TICKS))),
            },
        )


def train(lines):
    tables = {name: defaultdict(Counter) for name in SIZES}
    for line in lines:
        for keys, answers in cases(line):
            for name, v in answers.items():
                for k in keys:
                    tables[name][k][str(v)] += 1
    return {
        name: {k: dict(c) for k, c in counts.items()} for name, counts in tables.items()
    }


def distribution(table, size, contexts):
    result = np.full(size, 1 / size)
    for key in contexts:
        counts = table.get(key)
        if counts:
            result = result * (1 if key == "*" else 24)
            for v, n in counts.items():
                result[int(v)] += n
            result /= result.sum()
    return result


def evaluate(tables, lines):
    scores = defaultdict(list)
    persistence = defaultdict(list)
    for line in lines:
        for i, (keys, targets) in enumerate(cases(line), start=2):
            last_duration = min(96, max(1, round(line[i - 1][1] * TICKS)))
            persistence["interval_repeat"].append(targets["interval"] == 25)
            persistence["duration_repeat"].append(targets["duration"] == last_duration)
            for target, size in SIZES.items():
                for name, context in (("unigram", ["*"]), ("context", keys)):
                    probs = distribution(tables[target], size, context)
                    v = targets[target]
                    scores[target + "_" + name].append(
                        (np.argmax(probs) == v, -np.log2(probs[v]))
                    )
    result = {
        k: {
            "n": len(v),
            "top1": round(float(100 * np.mean([r[0] for r in v])), 2),
            "bits": round(float(np.mean([r[1] for r in v])), 3),
        }
        for k, v in scores.items()
    }
    for k, correct in persistence.items():
        result[k] = {"n": len(correct), "top1": round(100 * float(np.mean(correct)), 2)}
    return result


def run(root, status, limit=None):
    from benchmarks import chorale_events

    sources = chorale_events.sources()
    if not sources:
        raise FileNotFoundError("No local Bach MusicXML scores found")
    parser = digest(Path(chorale_events.__file__).read_bytes()) + version("music21")
    keys = []
    lines = []
    cached = 0
    count = 0
    for path in sources:
        key = digest(path.read_bytes()) + parser
        if key in keys:
            continue
        keys.append(key)
        out = root / "scores" / (path.stem + ".json")
        data = checkpoint(out, key)
        if data is None and not status and (limit is None or count < limit):
            data = checkpoint(out, key, lambda path=path: chorale_events.lines(path))
            count += 1
            if count % 25 == 0:
                print("Parsed", count, "new scores", flush=True)
        if data is not None:
            cached += 1
            lines.extend(data)
    print(
        f"Verified {cached}/{len(keys)} notation files, {len(lines)} monophonic lines",
        flush=True,
    )
    if cached != len(keys):
        print("Run python -m benchmarks.abcd --resume to continue extracting scores.")
        return
    design = digest(HERE.read_bytes() + json.dumps(keys).encode())
    model = checkpoint(
        root / "C.json", design, None if status else lambda: train(lines)
    )
    if model is None:
        print("Training C is next.")
        return
    tests = [next(SCORES.glob(f"BSED-{i:02d}_*.musicxml")) for i in DEV]
    eval_key = digest(design.encode() + b"".join(p.read_bytes() for p in tests))

    def measure():
        dev = {p.stem[:7]: chorale_events.lines(p) for p in tests}
        return {
            "scores": len(keys),
            "lines": len(lines),
            "training_examples": sum(model["duration"]["*"].values()),
            "validation_lines": sum(map(len, dev.values())),
            "all": evaluate(model, [line for seq in dev.values() for line in seq]),
            "passages": {k: evaluate(model, v) for k, v in dev.items()},
        }

    result = checkpoint(
        root / "symbolic-dev.json", eval_key, None if status else measure
    )
    if result is None:
        print("Evaluate C on written development parts next.")
        return
    print(json.dumps(result["all"]))
    print("The C pilot is complete. Follow ABCD_PLAN.md for the audio experiments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--status", action="store_true")
    commands.add_argument("--resume", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--limit", type=int, help="Limit the number of new scores parsed this run"
    )
    args = parser.parse_args()
    run(args.root, args.status, args.limit)
