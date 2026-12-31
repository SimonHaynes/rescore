"""Choose operating points on separate works, then evaluate the frozen policy."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from rescore.transcriber import conductor, listener, pretrained
from benchmarks import boundaries
from benchmarks.articulation import ROOT
from benchmarks.attack_groups import breakdown
from benchmarks.conductor import WORK, features, paths
from benchmarks.evidence import metrics, pooled


def native(notes, starts):
    ref = [(a, p) for a, b, p in notes]
    h, n, k = boundaries.timed_counts(ref, starts)
    return {
        "precision": h / max(k, 1),
        "recall": h / max(n, 1),
        "f1": 2 * h / max(n + k, 1),
        **breakdown(notes, starts),
    }


def frozen(path, notes):
    with np.load(pretrained.CACHE / "maps" / (path.stem + ".npz")) as z:
        events = [
            (a, p) for a, p in zip(z["onset"], z["pitch"], strict=True) if 24 <= p <= 99
        ]
    return native(notes, events)


def evaluate(net, recordings, maps, thresholds):
    predictions = []
    for p in recordings:
        notes = [(a, b, j) for a, b, j in boundaries.notes(ROOT, p) if b > a >= 0]
        x = features(p, maps)
        y = conductor.predict(net, x)
        score = conductor.strength(y)
        peak = listener.peaks(score, 0.05)
        t, j = np.nonzero(peak)
        conf = score[t, j]
        variants = {}
        for cutoff in thresholds:
            keep = conf >= cutoff
            variants[cutoff] = metrics({"notes": notes}, t[keep], j[keep])
        if maps:
            variants["pretrained"] = frozen(p, notes)
        predictions.append((p, variants))
    return predictions


def report(rows, cutoff):
    output = []
    for group in ["all", "concert", *sorted({p.stem[5:7] for p, _ in rows})]:
        entries = [
            r
            for p, r in rows
            if group == "all"
            or (group == "concert" and not p.stem.endswith("_Synth"))
            or p.stem[5:7] == group
        ]
        record = {
            "group": group,
            "n": len(entries),
            "conductor": pooled([r[cutoff] for r in entries]),
        }
        if "pretrained" in entries[0]:
            record["pretrained"] = pooled([r["pretrained"] for r in entries])
        output.append(record)
    return output


def package(nets, threshold, dest):
    state = {
        "count": torch.tensor(len(nets)),
        "threshold": torch.tensor(threshold, dtype=torch.float64),
    }
    for i, net in enumerate(nets):
        state.update({f"{i}." + k: v for k, v in conductor.save_state(net).items()})
    temp = dest.with_suffix(".tmp")
    save_file(state, str(temp))
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--maps", action="store_true")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 67, 107])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    mode = "maps" if args.maps else "raw"
    split = "dev" if args.dev else "full"
    key = f"{mode}-{'-'.join(map(str, args.seeds))}-{args.steps}"
    policy = WORK / (key + ".json")
    nets = [
        conductor.load_net(
            load_file(str(WORK / f"{split}-{mode}-{seed}-{args.steps}.safetensors"))
        )
        for seed in args.seeds
    ]
    if args.dev:
        thresholds = [c / 100 for c in range(20, 100)]
    else:
        thresholds = [json.loads(policy.read_text())["threshold"]]
    rows = evaluate(nets, paths(ROOT, args.dev, False), args.maps, thresholds)
    if args.dev:
        sweep = {c: pooled([r[c] for _, r in rows]) for c in thresholds}
        # Prefer recall of repeated notes within a small F1 margin.
        best = max(s["f1"] for s in sweep.values())
        cutoff = max(
            (c for c in thresholds if sweep[c]["f1"] >= best - 0.25),
            key=lambda c: sweep[c]["repeat_recall"],
        )
        policy.write_text(json.dumps({"threshold": cutoff, "dev": sweep}, indent=2))
    else:
        cutoff = thresholds[0]
    if args.output:
        package(nets, cutoff, args.output)
    for item in report(rows, cutoff):
        print(
            json.dumps({"split": split, "model": key, "threshold": cutoff, **item}),
            flush=True,
        )
    details = WORK / f"{split}-{key}.jsonl"
    details.write_text(
        "".join(
            json.dumps(
                {
                    "clip": p.stem,
                    "conductor": r[cutoff],
                    "pretrained": r.get("pretrained"),
                }
            )
            + "\n"
            for p, r in rows
        )
    )


if __name__ == "__main__":
    main()
