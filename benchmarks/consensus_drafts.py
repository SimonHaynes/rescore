"""Combine saved sequential and paired readings without repeating audio inference."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from rescore.transcriber.phrases import consensus
from rescore.transcriber.recover import _grid, attack_grid
from rescore.score.sheet import DIV


def line(sheet, label, width):
    return [
        (i * width + t, d, p)
        for i, b in enumerate(sheet["bars"])
        for t, d, p in b[label]
    ]


def combine(old, new):
    if not old.get("audio_sha256") or any(
        old[k] != new[k] for k in ("audio_sha256", "meter", "beats")
    ):
        raise ValueError("Need the same recording and beat grid")
    for a, b in zip(old["bars"], new["bars"], strict=True):
        if a["melody"] != b["melody"] or a["chords"] != b["chords"]:
            raise ValueError("Different lead or harmony")
    out = deepcopy(old)
    width = old["meter"] * DIV
    out["phrase_tracking"] = {
        **new["phrase_tracking"],
        "mode": "consensus",
        "input": "saved attacks",
    }
    # Saved sheets contain the accepted attacks, not the underlying weak frames.
    attacks = attack_grid(old["detected_parts"]["attacks"], _grid(old))
    attacks[attacks > 0] = 0.64 + 0.36 * attacks[attacks > 0]
    for label in ("bass", "response"):
        first = line(old, label, width)
        second = line(new, label, width)
        selected = consensus(first, second, attacks, width)
        support = np.zeros(len(attacks))
        for (t, d, p), conf in zip(
            first,
            [c for bar in old["bars"] for c in bar[label + "_support"]],
            strict=True,
        ):
            support[t : t + d] = conf
        for b in out["bars"]:
            b[label] = []
            b[label + "_support"] = []
        for t, d, p in selected:
            bar = out["bars"][t // width]
            bar[label].append([t % width, d, p])
            bar[label + "_support"].append(round(float(support[t : t + d].mean()), 3))
    return out


def main():
    for folder in sorted(Path("output").glob("*/recovered-v9.json")):
        old = json.loads(folder.with_name("recovered-v8.json").read_text())
        new = json.loads(folder.read_text())
        out = combine(old, new)
        path = folder.with_name("recovered-v10.json")
        with path.open("x") as file:
            json.dump(out, file, indent=2)
        print(path, flush=True)


if __name__ == "__main__":
    main()
