"""Learn chord progressions from scores and test them with and without audio-like evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

from rescore.transcriber import chords, progression
from benchmarks import train_music

OUT = Path("benchmarks/progression.jsonl")


def sequences(split, limit=None):
    """(noisy features, chords, downbeats, tonic per beat, group) for each piece."""
    for path in train_music.shards(split)[:limit]:
        source = train_music.EVENTS / (path.stem + ".jsonl.gz")
        with np.load(path) as f:
            noisy, answer, downs, beats = (
                f[k] for k in ("noisy", "answer", "downs", "beats")
            )
        at, index = 0, 0
        for piece in train_music.read(source):
            edges, _ = train_music.beat_grid(piece)
            if len(edges) <= 16:
                continue
            n = beats[index]
            keys = sorted(piece["keys"]) or [[0, 0, None]]
            which = np.searchsorted([k[0] for k in keys], edges[:n], "right") - 1
            tonics = np.array(
                [progression.tonic(keys[max(0, i)][1]) for i in which], int
            )
            part = slice(at, at + n)
            yield noisy[part].astype(np.float32), answer[part].astype(int), downs[
                part
            ], tonics, piece["group"]
            at, index = at + n, index + 1
        if index != len(beats):
            raise ValueError(f"{path.name} does not match its score file")


def language(model, data):
    """How well the next written chord is predicted, against simple guesses."""
    rows = {k: [] for k in ("progression", "frequency", "change_progression")}
    rows["change_frequency"] = []
    top = []
    order = np.argsort(-model.move, 1)[:, :3]
    for _, answer, downs, tonics, _ in data:
        if len(set(tonics)) > 1:
            continue
        rel = progression.transpose(answer, -tonics[0])
        p = progression.next_chord(model, answer, downs, tonics[0])
        rows["progression"].extend(-np.log2(p))
        rows["frequency"].extend(-np.log2(model.start[rel[1:]]))
        moved = rel[1:] != rel[:-1]
        a, b = rel[:-1][moved], rel[1:][moved]
        rows["change_progression"].extend(-np.log2(model.move[a, b]))
        share = model.start[b] / (1 - model.start[a])
        rows["change_frequency"].extend(-np.log2(share))
        top.extend((order[a] == b[:, None]).any(1))
    result = {k + "_bits": round(float(np.mean(v)), 3) for k, v in rows.items()}
    return {**result, "change_top3": round(100 * float(np.mean(top)), 1)}


def measure(probs, answers):
    """Accuracy, log loss and calibration of per-beat chord distributions."""
    p, y = np.concatenate(probs), np.concatenate(answers)
    best, sure = p.argmax(1), p.max(1)
    right = best == y
    root = np.where(y < chords.N, best % 12 == y % 12, right) & (
        (best < chords.N) == (y < chords.N)
    )
    bins = np.minimum((sure * 10).astype(int), 9)
    gap = sum(
        abs(right[bins == b].mean() - sure[bins == b].mean()) * (bins == b).mean()
        for b in np.unique(bins)
    )
    chosen = np.maximum(p[np.arange(len(y)), y], 1e-9)
    return {
        "chord": round(100 * float(right.mean()), 2),
        "root": round(100 * float(root.mean()), 2),
        "bits": round(float(-np.log2(chosen).mean()), 3),
        "calibration_error": round(100 * float(gap), 2),
    }


def compare(split, model, settings, limit):
    """Template, reader, progressions on their own, and the learned blend."""
    reader = chords.load(train_music.ROOT / "chords.safetensors")
    data = list(sequences(split))
    pick = np.random.default_rng(0).permutation(len(data))[:limit]
    data = [data[i] for i in pick]
    answers = [d[1] for d in data]
    read = [chords.posterior(reader, d[0], d[2]) for d in data]
    template = np.concatenate([chords.label(d[0]) for d in data])
    result = {
        "template": {
            "chord": round(
                100 * float((template == np.concatenate(answers)).mean()), 2
            )
        },
        "reader": measure(read, answers),
    }
    truth = np.concatenate([d[3] for d in data])
    opinions, tried = {}, {}
    for weight, trust, share in settings:
        if (weight, trust) not in opinions:
            opinions[weight, trust] = [
                progression.second_opinion(
                    model, d[0], d[2], weight=weight, trust=trust
                )
                for d in data
            ]
        out = opinions[weight, trust]
        row = measure(
            [progression.blend(r, o[0], share) for r, o in zip(read, out, strict=True)],
            answers,
        )
        guess = np.concatenate([o[1] for o in out]).argmax(1)
        row["signature"] = round(100 * float((guess == truth).mean()), 2)
        tried[weight, trust, share] = row
    return result, tried


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--pieces", type=int, default=120)
    args = parser.parse_args()
    path = train_music.ROOT / "progression.npz"
    if args.fit:
        model = progression.fit(d[1:4] for d in sequences("train"))
        model.save(path)
        print(json.dumps(language(model, sequences("dev"))))
    if args.evaluate:
        model = progression.load(path)
        shares = (0.0, 0.1, 0.2, 0.3, 0.45, 1.0)
        grid = [
            (w, t, s) for w in (0.4, 0.7, 1.0) for t in (0.5, 1.0) for s in shares
        ]
        dev, tried = compare("dev", model, grid, args.pieces)
        for key, row in sorted(tried.items(), key=lambda x: x[1]["bits"])[:8]:
            print(key, row, flush=True)
        best = min(tried, key=lambda k: tried[k]["bits"])
        model.weight, model.trust, model.share = best
        model.save(path)
        alone = (*best[:2], 1.0)
        test, final = compare("test", model, [best, alone], args.pieces)
        dev["progression"], test["progression"] = tried[alone], final[alone]
        rows = [
            {"split": "dev", **dev, "combined": tried[best], "setting": best},
            {"split": "test", **test, "combined": final[best], "setting": best},
            {"split": "test", "language": language(model, sequences("test"))},
        ]
        OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(*map(json.dumps, rows), sep="\n")


if __name__ == "__main__":
    main()
