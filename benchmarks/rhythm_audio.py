"""Check written duration predictions against matched starts in real recordings.

No reference notes enter estimation. Freeze all starts and groupings. Compare
nearest duration to the heard length, C, and C with cross-passage memory.
"""

import json
from collections import defaultdict

import numpy as np

from rescore.transcriber import chords, extract, judge, labelled, nextnote
from rescore.transcriber.audio import decode
from benchmarks import train_judge
from benchmarks.part_metrics import _matches, _pool


def estimates(path, allowed, models):
    notes = extract.fuse(
        extract.pooled(decode(path), eager=True),
        labelled.listen(path, "medium", allowed),
    )
    for n in notes:
        n["odds"] = extract.believe(n)
    extract.adopt(notes)
    notes = [n for n in notes if n["odds"] >= extract.LIKELY]
    extract.prune(notes)
    sheet = train_judge.timing(path)
    beats, meter = np.asarray(sheet["beats"]), sheet["meter"]
    extract.snap(notes, beats)
    odds = np.array([n["odds"] for n in notes])
    tones = chords.tone_probability(
        judge.harmony(notes, odds, beats, meter, models["chords"])
    )
    owner = judge.group(notes, odds, extract.players, level=extract.LIKELY)
    blocks = defaultdict(list)
    for k, n in enumerate(notes):
        if owner[k] >= 0:
            blocks[n["tick"] // (4 * meter * extract.DIV), owner[k]].append((k, n))
    passages = defaultdict(list)
    for (block, _), members in blocks.items():
        if len(members) < 2:
            continue
        ids, line = judge.as_line(members, tones, meter)
        if len(ids) < 2:
            continue
        result = nextnote.score(models["nextnote"], line)
        passages[block].append((ids, line, result))
    for block, targets in passages.items():
        memory = nextnote.Memory(apart=0)
        for other, sources in passages.items():
            if other == block:
                continue
            for ids, line, c in sources:
                trust = np.where(odds[ids] >= 0.8, odds[ids], 0)
                memory.add(c["states"], line, trust)
        memory.freeze()
        for ids, line, c in targets:
            prior = c["distributions"]["length"]
            adapted = memory.blend(prior, c["states"], line.onset, "length")
            for j, i in enumerate(ids[1:], 1):
                n = notes[i]
                n["lengths"] = (prior[j], adapted[j])
    return notes, beats


def measure(notes, beats, truth):
    observed = [(n["start"], n["end"], n["pitch"]) for n in notes]
    pairs = _matches(truth, observed, 0.05)
    hits = defaultdict(list)
    bits = defaultdict(list)
    for i, j in pairs:
        start, end, _ = truth[i]
        n = notes[j]
        if "lengths" not in n or end is None or end <= start:
            continue

        # Both durations use one estimated beat clock, anchored to the detected
        # attack. This isolates duration from the small onset error.
        def ticks(seconds, t=n["start"]):
            edges = np.interp([t, t + seconds], beats, np.arange(len(beats)))
            return max(1, 24 * (edges[1] - edges[0]))

        goal = nextnote.time_class(ticks(end - start))
        heard = ticks(n["end"] - n["start"])
        hits["heard"].append(nextnote.time_class(heard) == goal)
        # Keep the same broad acoustic uncertainty in both combined models.
        likelihood = -0.5 * (np.log(nextnote.TIMES / heard) / 0.45) ** 2
        for name, logp in zip(("C", "CD"), n["lengths"], strict=True):
            hits[name].append(logp.argmax() == goal)
            hits["heard+" + name].append((likelihood + logp).argmax() == goal)
            bits[name].append(-logp[goal] / np.log(2))
    return {
        "matched": len(pairs),
        "scored": len(hits["heard"]),
        "top1": {k: 100 * float(np.mean(v)) for k, v in hits.items()},
        "bits": {k: float(np.mean(v)) for k, v in bits.items()},
    }


def main():
    import torch

    torch.set_num_threads(2)
    models = judge.load_models()
    rows = {}
    for name, path, reference, allowed in train_judge.material("phenicx"):
        notes, beats = estimates(path, allowed, models)
        rows[name] = measure(notes, beats, _pool(reference["parts"]))
    rows["macro"] = {
        metric: {
            k: float(np.mean([v[metric][k] for v in rows.values()]))
            for k in next(iter(rows.values()))[metric]
        }
        for metric in ("top1", "bits")
    }
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
