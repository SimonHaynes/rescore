"""Compare next-note predictions with simple guesses on unseen scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from rescore.transcriber import nextnote
from benchmarks import train_music as tm

OUT = Path("benchmarks/nextnote.jsonl")
LN2 = np.log(2)


def heads(model, windows, chords=True):
    """Accuracy and bits per head, beside repeating and overall frequency."""
    import torch

    data = windows.copy()
    if not chords:
        data[:, :, 8] = 0
    rows = {k: {"top1": [], "top3": [], "bits": []} for k in ("step", "leap", "length")}
    with torch.inference_mode():
        for a in range(0, len(data), 200):
            x, goal, valid = tm.tensors(data[a : a + 200])
            mask = valid[:, 1:].numpy()
            for k, logits in model(x).items():
                p = torch.log_softmax(logits, -1).numpy()[mask]
                y = goal[k][:, 1:].numpy()[mask]
                order = np.argsort(-p, 1)[:, :3]
                rows[k]["top1"].append(order[:, 0] == y)
                rows[k]["top3"].append((order == y[:, None]).any(1))
                rows[k]["bits"].append(-p[np.arange(len(y)), y] / LN2)
    return {
        k: {m: round(float(np.concatenate(v).mean()) * (100 if m != "bits" else 1), 2)
            for m, v in r.items()}
        for k, r in rows.items()
    }  # fmt: skip


def simple(windows, train):
    result = {}
    for i, k in enumerate(("step", "leap", "length")):
        valid = windows[:, 1:, 0] != 999
        y = windows[:, 1:, i][valid].astype(int)
        before = windows[:, :-1, i][valid].astype(int)
        seen = train[:, 1:, i][train[:, 1:, 0] != 999].astype(int)
        share = np.bincount(seen, minlength=60) + 0.5
        share = share / share.sum()
        repeat = nextnote.SPAN + 1 if k == "leap" else before
        result[k] = {
            "repeat_top1": round(100 * float((y == repeat).mean()), 2),
            "frequency_top1": round(100 * float((y == share.argmax()).mean()), 2),
            "frequency_bits": round(float(-np.log2(share[y]).mean()), 2),
        }
    return result


def memory(model, pieces, split="test"):
    """Does the rest of a piece help to predict each line's pitches?

    The memory holds slightly damaged lines, as after a real first pass.
    """
    rng = np.random.default_rng(0)
    plain, helped, gains = [], [], []
    taken = 0
    for path in tm.shards(split):
        for piece in tm.read(tm.EVENTS / (path.stem + ".jsonl.gz")):
            if taken == pieces:
                break
            if rng.random() > 0.08 or piece["length"] < 48 * 96:
                continue
            lines = list(tm.lines(piece, 5))
            if not lines:
                continue
            taken += 1
            bank = nextnote.Memory()
            clean = []
            for line in lines:
                clean.append(nextnote.score(model, line))
                keep = rng.random(len(line.onset)) > 0.15
                pitch = line.pitch + np.where(
                    rng.random(len(line.pitch)) < 0.1, rng.integers(-4, 5), 0
                )
                parts = {
                    k: getattr(line, k)[keep]
                    for k in ("onset", "length", "place", "bar", "tones")
                }
                rough = nextnote.Line(pitch=pitch[keep], program=line.program, **parts)
                if keep.sum() > 2:
                    states = nextnote.score(model, rough)["states"]
                    bank.add(states, rough, np.ones(int(keep.sum())))
            bank.freeze()
            a = np.concatenate([c["leap"][1:] for c in clean])
            b = np.concatenate(
                [nextnote.score(model, x, bank)["leap"][1:] for x in lines]
            )
            plain.append(-a.mean() / LN2)
            helped.append(-b.mean() / LN2)
            gains.append(plain[-1] - helped[-1])
    draws = rng.choice(gains, (4000, len(gains))).mean(1)
    return {
        "pieces": len(gains),
        "without_memory_bits": round(float(np.mean(plain)), 3),
        "with_memory_bits": round(float(np.mean(helped)), 3),
        "gain_95": [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])],
        "pieces_helped": round(100 * float((np.array(gains) > 0).mean()), 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=2000)
    parser.add_argument("--pieces", type=int, default=40)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    model = nextnote.load()
    test = tm.note_windows("test")
    test = test[np.random.default_rng(2).permutation(len(test))[: args.windows]]
    rows = [
        {"system": "simple guesses", **simple(test, tm.note_windows("train", 2))},
        {"system": "next-note model", **heads(model, test)},
        {"system": "next-note model, chords hidden", **heads(model, test, False)},
        {"system": "song memory", **memory(model, args.pieces)},
    ]
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(*map(json.dumps, rows), sep="\n")


if __name__ == "__main__":
    main()
